/* Ordering and visibility tests for render passes, from tla/gpu/LITMUS.md, run without Mesa.
 *
 * usage: litmus_render <test> <seconds> [size] [seed] [bytes per pixel: 4 or 16]
 *   R1  A stores a value into every pixel, slowest in a few tiles; B samples A's target and stores what it read.
 *       B's waits differ by case. Also the fragment part of R3.
 *   R1chain  the same with five more renders behind A, each copying the one before.
 *   R1tile  the same with a B of one tile, which reads the tile A finishes last, and up to three renders in front of both.
 *   R2  B draws so many triangles that its tiler memory runs out and it stores its tiles early (a partial render). Does that early part obey B's
 *       waits, for a render and for compute? And is a wait for an A that ran out itself a wait for all of A?
 *   R2probe  how many triangles that takes. [bytes per pixel] is the largest number of draws, 32768 triangles each.
 *   R3  the same between vertex shaders: A's writes a buffer, B's reads it.
 *   R4  compute reads the target after the render, with different barrier words in front.
 *   R5  a render reads what an earlier one stored, after the caches were filled with the old contents.
 *   R6  a render reads what compute wrote: as a texture, as vertex data, as draw arguments.
 *   R6image  the same with compute that stores through an image, read as a texture.
 *   R6halves  a render reads what compute wrote, and only its tiling half waits, or only its fragment half: do fragments wait for their own tiling half? At most 128 pixels.
 *       Needs the kernel's events, and ends with 3 at the first round in which they did not.
 *   R6more  the readers that R6 lacks (index buffer, uniforms on the M1, buffer in a fragment shader, tile load), stores by address and through an image; the reader always waits.
 *       At least 128 pixels. R6morebuffer, R6moreimage and R6moreindex run a part of it.
 *   R7  a vertex shader or an indirect draw reads what an earlier fragment stage stored.
 *   R8  how far the end of a render publishes: tile stores, vertex shader writes and compute writes, read by four kinds of reader through the
 *       same and through a second address, with every wait and no barrier word.
 *   R8other  the same with the reader on a second queue, which waits for the writer's sync object.
 *   R8cure  what makes the writes of A's vertex shaders visible to compute that reads through a second address: words, packets, renders and
 *       time in between, the CPU waiting with the GPU idle or at work.
 *   R8curestores  the same for what A's fragment shaders stored, with compute and a fragment shader as readers, and with the reader on another queue.
 *   R8curekit  the part of it that is safe on Macs that nobody here can restart.
 *   R8curetime  does it get visible by itself if compute runs for 30 us to 3 ms between the render and the reader, or if the reader is sent that much later?
 *   R8curewho  the same for old words that a fragment shader finds: does it matter who fetched them, does a memory word after 300 us of compute remove them, and does it do to send the reader
 *       in a kick of its own, at once or 3 ms later, without waiting?
 *   R8overwrite  a render's fragments store, compute waits for the render and overwrites the same words through a second address: which value stays?
 *   R8second  the same for more pairs of writers: compute, fragment shaders' stores and colour targets, each before the other; which word is enough and where, in one packet, in two, on two queues.
 *   R8swap  R8second with the addresses exchanged: the older store goes through the second address, the later one through the first. Compute or fragment stores, then compute; compute, then a colour target.
 *   R8more  the two pairs that showed nothing on the M5 Max in R8second, compute before fragment stores and compute before compute on another queue, with [size] squared words and a slow first writer. At most 2048.
 *   R8queues  compute or fragment stores, then compute on another queue, either queue first: with the flag that lets the firmware wait for compute (HAL300) and without.
 *   R8rare  the same pair with first writers of different length: which rounds lose the store, and did the kernel hold the second packet back on the CPU? Needs the trace on descriptor 3.
 *   R8names  compute, then compute that stores or reads on another queue, and on the M1 a render that reads there: the second packet names a render of its own queue or not, which decides on the M4 whether the kernel holds it back. Needs the trace on descriptor 3.
 *   R8sizes  M1 only: at which size, and for which parts of the buffer, does the later store of compute on another queue stop getting lost, and which lines are lost? Needs the trace on descriptor 3.
 *   R8latestore  R8late with a store in place of the read: old copies come in while the memory word passes, then compute stores there through the second address. Is that store lost, or the one before it? Not for the M5.
 *   R8args  behind the CPU's wait a packet fetches the counts of its launches from the cache lines of x through the second address, then reads x there. Does the fetch bring the old lines back?
 *   R8argsmet  the write changes the counts, too, while another queue fetches them, so a pass that launched some old and some new counts was cut by the write. Does a reader find old lines then?
 *   R8line  what else a store that lands late takes along: words beside it in the same cache line, if two writers store different words of a line through two addresses; and what a GPU reader finds, through
 *       either address, at once and later, where a store was lost.
 *   R8late  queue 1 keeps reading the same lines through a second address while queue 2 renders (or, as a control, computes) into them: do old
 *       pixels come back behind the render, with no word, one memory word or two? At most 1024 pixels.
 *   R8readers  the same for renders as readers (tile load, texture, buffer in a vertex or a fragment shader), when queue 1 has to read to do harm, and
 *       whether waiting for queue 1 is enough.
 *   R8word  render readers with and without the word at the start of their stream that empties the shader cores' caches, and with a fragment or a tiling wait.
 *   R8held  the witness for R8late where nothing fails: queue 1 reads every line between the write's start and its landing, and again after it,
 *       in one packet. In which lines did it get the old word, and does the reader find old words in just those?
 *   R8sparse, R8stores  the same program with what a driver sends for one memory with two addresses: compute (R8sparse) or fragment shaders (R8stores) write, compute or fragment
 *       shaders read, with a memory word in every place it can have, and with queue 1 reading or idle. Not for the M5.
 *   R8early  R8held where queue 1 reads before the render starts, with renders as readers, whose control fails on the M1, too; the same with a writer that lacks the word
 *       that empties the shader cores' caches; and a compute reader sent later, or beside a queue 1 of only 64 threads. Not for the M5.
 *   R8small  compute writes, one memory word, a render reads through the second address and only its fragments wait: how late may the write be before old words come back?
 *       And fragment stores behind two cache words. Not for the M5.
 *   R8between  a render reads another's tiles through a second address and lacks the word that empties the shader cores' caches; its tiling waits on the GPU, for a compute packet that ends after the tiles landed. For the M1.
 *   R1last  is a wait for the last render of a queue also one for those before it? A is slow in its fragments or in its vertex shaders, B is tiny and waits for nothing.
 *       The CPU, or compute on another queue, waits for B only and reads what A wrote; B's own fragments read what A's vertex shaders wrote.
 *   R4tiling  compute reads a buffer of A's vertex shaders when A's tiling half is over and its fragments still run. No kernel offers that wait, so
 *       the CPU sends compute at a random moment, and only rounds count in which the time stamps say that it ran in between.
 *   C4texture, C2texture  a compute shader reads through a texture what the launch before it wrote, in the same packet or
 *       the one before; like C4 and C2 of litmus.c.
 *   C7render  C7 of litmus.c with renders running beside it: is the CPU's view right while the GPU is still busy?
 *   C7renderflush  the same and a packet with only a barrier at the end, as a driver may flush. Not for Macs of other people: such a packet hung an M3 and an M4.
 *   R9  compute reads what a render stored, on the render's queue and on another one that waits for its sync object. A kernel may turn either wait
 *       into a wait for a stamp that the firmware writes before the last stores have reached memory.
 *   R10  vertex work, fragments and compute read a buffer that fragment shaders stored to.
 * With "busy" as the last argument one thread per CPU copies memory all the time.
 * size is the target's side in pixels, a power of two. File descriptor 3, if open, is a trace_pipe with the kernel's
 * aurora_publish events. They tell which firmware queue every render went to: on a chip with two render pairs only
 * renders on the same pair test the pair's own order.
 *
 * Every word B writes must be the round's value. The cases alternate, kick by kick, in one process. A clean case counts
 * only if the group's controls went wrong. Times are taken in every second cycle, so that the others run without them. */
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <linux/sync_file.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/utsname.h>
#include <unistd.h>
#include "raw_litmus.h"
#include "render_pass.h"

#define N(a) (sizeof(a) / sizeof((a)[0]))
#ifndef ON_PAPER
#define ON_PAPER 0 /* 1: raw_dry/kernel.c is the GPU, so readback stays zero */
#endif
#define DIE(...) do { fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); exit(1); } while (0)
enum { VALUES = 16, FACTOR = 1664525, KICKS = 8 };
static struct raw r, r2; /* r2: a second address space in the same process */ static struct raw_queue q, q2, q3; /* q3 is in r2 */ static struct raw_mem ts, cs; static uint32_t cs_used; static char kernel[65];
static uint64_t seed = 1; static uint32_t rnd(uint32_t n) { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return (seed >> 20) % n; }
static void spin(double us) { const double t = raw_now() + us * 1e-6; while (raw_now() < t); }

/* The GPU did what no known chip does. That is a result: the row counts it, and the run goes on. */
#define SURPRISE(...) do { fprintf(stderr, "surprise: "); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); } while (0)
static bool busy; static size_t hammer_half; static void *hammer(void *mine) { const size_t n = hammer_half; char *m = mine; memset(m, 1, 2 * n); for (;; m[rand() % n]++) { memcpy(m + n, m, n); memcpy(m, m + n, n); } return NULL; }

/* ---- kicks: one sync object each, so that a round can wait for all of them ---- */
static uint32_t sync_[KICKS], kicks; static const char *doing = "setup";
static int io(unsigned long req, void *arg) { int e; do e = ioctl(r.fd, req, arg); while (e && (errno == EINTR || errno == EAGAIN)); return e; }
static void
check(int e)
{
   if (!e && raw_ok(&r) && raw_ok(&r2)) return;
   printf("{\"driver\":\"none\",\"kernel\":\"%s\",\"gpu\":\"G%u%c\",\"test\":\"gpu lost\",\"error\":%d,\"vm_status\":%u,\"vm_error\":%d}\n", kernel, r.info.gpu_generation, r.info.gpu_variant, e, r.status->status, r.status->error);
   fflush(stdout); DIE("GPU work failed: %d, status %u error %d", e, r.status->status, r.status->error);
}
static void
kick(struct raw_queue *to)
{
   if (kicks == KICKS) DIE("too many kicks");
   struct drm_aurora_sync s = {.sync_type = DRM_AURORA_SYNC_SYNCOBJ, .handle = sync_[kicks++]}; __atomic_thread_fence(__ATOMIC_SEQ_CST);
   struct drm_aurora_kick k = {.queue_id = to->id, .prod_bytes = to->prod, .out_sync_count = 1, .syncs_ptr = (uintptr_t)&s};
   if (io(DRM_IOCTL_AURORA_KICK, &k)) { const int e = -errno; fprintf(stderr, "kick refused in %s\n", doing); check(e); }
}
static void
kick_after(struct raw_queue *to, uint32_t i) /* the GPU work waits for kick i of this round */
{
   if (kicks == KICKS) DIE("too many kicks");
   struct drm_aurora_sync s[2] = {{.sync_type = DRM_AURORA_SYNC_SYNCOBJ, .handle = sync_[i]}, {.sync_type = DRM_AURORA_SYNC_SYNCOBJ, .handle = sync_[kicks++]}}; __atomic_thread_fence(__ATOMIC_SEQ_CST);
   struct drm_aurora_kick k = {.queue_id = to->id, .prod_bytes = to->prod, .in_sync_count = 1, .out_sync_count = 1, .syncs_ptr = (uintptr_t)s};
   if (io(DRM_IOCTL_AURORA_KICK, &k)) { const int e = -errno; fprintf(stderr, "kick refused in %s\n", doing); check(e); }
}
static void
finish(void)
{
   struct drm_syncobj_wait w = {.handles = (uintptr_t)sync_, .count_handles = kicks, .flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, .timeout_nsec = (int64_t)((raw_now() + 10) * 1e9)};
   check(io(DRM_IOCTL_SYNCOBJ_WAIT, &w) ? -errno : 0);
   for (uint32_t i = 0; i < kicks; i++) check(raw_fence(&r, sync_[i]));
   struct drm_syncobj_array a = {.handles = (uintptr_t)sync_, .count_handles = kicks}; io(DRM_IOCTL_SYNCOBJ_RESET, &a); kicks = 0; cs_used = 0; __atomic_thread_fence(__ATOMIC_SEQ_CST);
}

static bool finished(uint32_t i) { struct drm_syncobj_wait w = {.handles = (uintptr_t)&sync_[i], .count_handles = 1}; return !io(DRM_IOCTL_SYNCOBJ_WAIT, &w); }
static void /* for one kick only; finish() must still follow, and tells how it ended */
wait_for(uint32_t i)
{
   struct drm_syncobj_wait w = {.handles = (uintptr_t)&sync_[i], .count_handles = 1, .timeout_nsec = (int64_t)((raw_now() + 10) * 1e9)}; check(io(DRM_IOCTL_SYNCOBJ_WAIT, &w) ? -errno : 0);
}

/* Memory that both address spaces see at the same address. */
static struct raw_mem
shared(uint64_t size)
{
   size = (size + RAW_PAGE - 1) & ~(RAW_PAGE - 1); struct drm_aurora_gem_create g = {.size = size}; if (io(DRM_IOCTL_AURORA_GEM_CREATE, &g)) DIE("GEM_CREATE: %s", strerror(errno));
   struct raw_mem m = {.va = r.data_next, .size = size, .handle = g.handle}; r.data_next += size + RAW_PAGE;
   for (int i = 0; i < 2; i++) {
      struct drm_aurora_vm_bind_op op = {.op = DRM_AURORA_VM_BIND_OP_MAP, .prot = DRM_AURORA_VM_PROT_READ | DRM_AURORA_VM_PROT_WRITE, .handle = m.handle, .va = m.va, .size = size};
      struct drm_aurora_vm_bind b = {.vm_id = i ? r2.vm : r.vm, .num_ops = 1, .op_stride = sizeof(op), .ops_ptr = (uintptr_t)&op}; if (io(DRM_IOCTL_AURORA_VM_BIND, &b)) DIE("VM_BIND: %s", strerror(errno));
   }
   return m;
}
static void
second_space(void)
{
   r2 = r; struct drm_aurora_vm_create v = {0}; if (io(DRM_IOCTL_AURORA_VM_CREATE, &v)) DIE("VM_CREATE: %s", strerror(errno));
   r2.vm = v.vm_id; r2.status = mmap(NULL, RAW_PAGE, PROT_READ, MAP_SHARED, r.fd, v.status_mmap_offset); if (r2.status == MAP_FAILED) DIE("map status page");
   r2.data_next += 1ull << 36; /* keeps clear of what shared() hands out */ raw_queue_open(&r2, &q3);
}

/* ---- which firmware queue each render went to ---- */
static bool traced; static uint32_t qids[64], qid_n; static uint64_t handed[64]; /* the counter's value when the kernel gave that render to the firmware */ static uint64_t ctx[512]; static uint32_t ctx_n;
static char seen[16][256]; static uint32_t seen_n; /* with RL_TRACE: the trace lines since the last settling render */
static bool swapped; /* the kernel published B before A. Not seen for two queues of one address space on the M4: they share one ring and one qid there, and two kernel threads race to fill it, so now and then B is simply first */
static struct handed_over { bool compute; double us; uint32_t ta, frag; } gave[16]; static uint32_t gave_n; /* what the kernel handed over since the last look, and the waits that the program had asked for: 1 render, 2 compute */
static void
trace_note(const char *line, const char *me)
{
   static uint64_t known[512]; static uint32_t known_n; const char *const at = strstr(line, ": aurora_publish: engine="); unsigned engine, ta, frag; unsigned long long c;
   if (!at || sscanf(at, ": aurora_publish: engine=%u qid=%*u stamp=%*u fence=%llu:%*u prior_render=%*u prior_compute=%*u ta_prior=%u frag_prior=%u", &engine, &c, &ta, &frag) != 4) return;
   uint32_t i = 0; while (i < known_n && known[i] != c) i++;
   if (i == known_n) { if (!strstr(line, me) || known_n == N(known)) return; known[known_n++] = c; } /* a worker of the kernel may hand over ours, but not the first one */
   const char *t = at; while (t > line && t[-1] != ' ') t--;
   if (gave_n < N(gave)) gave[gave_n++] = (struct handed_over){engine == 1, atof(t) * 1e6, ta, frag};
}
static void
trace_read(void) /* fills qids with this round's renders, in the order the kernel published them */
{
   static char buf[1 << 16]; static size_t have; char me[32]; snprintf(me, sizeof(me), "-%d ", getpid()); qid_n = gave_n = 0; swapped = false; static uint32_t q_of_a = ~0u;
   if (!traced) return;
   for (;;) {
      const ssize_t n = read(3, buf + have, sizeof(buf) - 1 - have); if (n <= 0) break;
      have += n; buf[have] = 0; char *line = buf, *end;
      for (; (end = strchr(line, '\n')); line = end + 1) {
         *end = 0; trace_note(line, me); const char *at = strstr(line, "aurora_publish: engine=0 qid="); if (!at) continue;
         if (getenv("RL_TRACE")) { if (seen_n < N(seen)) snprintf(seen[seen_n++], sizeof(seen[0]), "%s", line); }
         uint32_t id; unsigned long long c; if (sscanf(at, "aurora_publish: engine=0 qid=%u stamp=%*u fence=%llu:", &id, &c) != 2) continue;
         uint32_t i = 0; while (i < ctx_n && ctx[i] != c) i++;
         if (i == ctx_n) { if (!strstr(line, me) || ctx_n == N(ctx)) continue; ctx[ctx_n++] = c; if (!i) q_of_a = id; } /* the kernel's worker may publish ours, but not the first one */
         if (!qid_n) swapped = id != q_of_a;
         const char *const at_ = strstr(at, " counter="); if (qid_n < N(qids)) handed[qid_n] = at_ ? strtoull(at_ + 9, NULL, 10) : 0, qids[qid_n++] = i; /* not id: both pairs of a queue share it, but each has its own fence context */
      }
      have = buf + have - line; memmove(buf, line, have);
   }
}

/* ---- counting and reporting ---- */
enum role { VARIANT, CONTROL, REFERENCE };
enum { SAME, OTHER, UNKNOWN }; /* firmware queue of B against A's */
struct count { uint64_t rounds[3], bad[3], bad_timed, stale, strange, tiles, swapped, wrong_swapped, timed, armed, tiling_early, frag_early, end_early, middle_early, overflowed, partial_old; double gap; };
static void
look(struct count *c, int where, const uint32_t *got, uint32_t words, uint32_t base, uint32_t value, uint32_t *tiles, uint32_t w, uint32_t across) /* w words per line, across per tile */
{
   uint32_t bad = 0; for (uint32_t i = 0; i < words; i++) bad += got[i] != base + value;
   if (swapped) { c->swapped++; c->wrong_swapped += bad != 0; return; } /* not the schedule that was asked for */
   c->rounds[where]++; if (!bad) return;
   c->bad[where]++; static uint8_t hit[512 * 512]; memset(hit, 0, sizeof(hit)); *tiles = 0;
   for (uint32_t i = 0; i < words; i++) if (got[i] != base + value) {
      if (got[i] - base - 1 < VALUES) c->stale++; else c->strange++;
      if (w) { uint8_t *h = &hit[(i / w / 32) * 512 + i % w / across]; *tiles += !*h; *h = 1; }
   }
   c->tiles += *tiles;
}
struct times { uint64_t t[4]; }; /* tiling start and end, fragment start and end */
static double us(uint64_t a, uint64_t b) { return (double)(int64_t)(b - a) * r.ns_per_tick * 1e-3; }
static void
timed(struct count *c, const struct times *a, const struct times *b)
{
   if (swapped) return;
   if (!c->timed++) c->gap = 1e9;
   c->tiling_early += b->t[0] < a->t[3]; c->armed += b->t[1] < a->t[3]; c->frag_early += b->t[2] < a->t[3]; c->end_early += b->t[3] < a->t[3]; const double g = us(a->t[3], b->t[3]); if (g < c->gap) c->gap = g;
}
static char (*per_case)[640]; /* more fields for each case's row */
static void
report(const char *test, const char *setup, const char *const *names, const enum role *roles, const struct count *c, uint32_t n)
{
   static const char *const role[] = {"variant", "control", "reference"}; bool all = true, any = false; for (uint32_t i = 0; i < n; i++) if (roles[i] == CONTROL) { const bool b = c[i].bad[0] + c[i].bad[1] + c[i].bad[2]; all &= b; any |= b; }
   for (uint32_t i = 0; i < n; i++) {
      const struct count *k = &c[i]; const bool wrong = k->bad[0] + k->bad[1] + k->bad[2];
      const bool none = !(k->rounds[0] + k->rounds[1] + k->rounds[2]); if (none && !per_case) continue;
      printf("{\"driver\":\"none\",\"kernel\":\"%s\",\"gpu\":\"G%u%c\",\"test\":\"%s\",%s,\"case\":\"%s\",%s\"role\":\"%s\",\"controls_failed\":\"%s\","
             "\"cpu\":\"%s\",\"cpu_mb_each\":%llu,\"rounds_same_queue\":%llu,\"wrong_same_queue\":%llu,\"rounds_other_queue\":%llu,\"wrong_other_queue\":%llu,\"rounds_queue_unknown\":%llu,\"wrong_queue_unknown\":%llu,\"rounds_b_published_first\":%llu,\"wrong_b_published_first\":%llu,\"stale_words\":%llu,\"strange_words\":%llu,\"wrong_tiles\":%llu,"
             "\"timed_rounds\":%llu,\"wrong_timed_rounds\":%llu,\"b_started_tiling_before_a_ended\":%llu,\"b_tiled_before_a_ended\":%llu,\"b_fragment_stamped_before_a_ended\":%llu,\"b_ended_before_a\":%llu,\"middle_ended_before_a\":%llu,\"smallest_end_gap_us\":%.3f,\"rounds_overflowed\":%llu,\"rounds_partial_read_old\":%llu,\"result\":\"%s\"}\n",
             kernel, r.info.gpu_generation, r.info.gpu_variant, test, setup, names[i], per_case ? per_case[i] : "", role[roles[i]], all ? "all" : any ? "some" : "none", busy ? "busy" : "idle", (unsigned long long)hammer_half >> 19,
#define L(x) (unsigned long long)(x)
             L(k->rounds[0]), L(k->bad[0]), L(k->rounds[1]), L(k->bad[1]), L(k->rounds[2]), L(k->bad[2]), L(k->swapped), L(k->wrong_swapped), L(k->stale), L(k->strange), L(k->tiles), L(k->timed), L(k->bad_timed), L(k->tiling_early), L(k->armed), L(k->frag_early), L(k->end_early), L(k->middle_early), k->timed ? k->gap : 0, L(k->overflowed), L(k->partial_old),
             none ? "no round counted" : roles[i] == CONTROL ? (wrong ? "control failed" : "control never failed") : wrong ? "fails" : any ? "passes" : "no result");
   }
   fflush(stdout);
}
static void
failure(const char *test, const char *name, uint32_t size, uint64_t round, int where, uint32_t tiles, const uint32_t *got, uint32_t words, uint32_t want) /* the first few unexpected ones in detail */
{
   static uint32_t shown; if (shown++ >= 20) return;
   uint32_t i = 0; while (i < words && got[i] == want) i++;
   printf("{\"driver\":\"none\",\"kernel\":\"%s\",\"gpu\":\"G%u%c\",\"test\":\"%s failure\",\"case\":\"%s\",\"size\":%u,\"cycle\":%llu,\"queue\":\"%s\",\"wrong_tiles\":%u,\"first_x\":%u,\"first_y\":%u,\"got\":%u,\"want\":%u}\n",
          kernel, r.info.gpu_generation, r.info.gpu_variant, test, name, size, L(round), where == SAME ? "same" : where == OTHER ? "other" : "unknown", tiles, i % size, i / size, i < words ? got[i] : 0, want);
   fflush(stdout);
}

/* ---- render passes ---- */
static struct pass
pass(uint32_t size, uint64_t va, uint32_t bytes) { return (struct pass){.target = {.va = va, .w = size, .h = size, .bytes = bytes, .pitch = size * bytes}, .tiles = {32, 32, 1, bytes}, .clear = {0xdead, 0xdead, 0xdead, 0xdead}}; }
static const struct grid whole = {1, 0, 0, 0, 0, 0, 1e5f, 1e5f};
static struct raw_mem ts2; /* B in the other address space stores its times there, in slot 3 */
static void
push(struct raw_queue *to, const struct built *b, uint32_t ta, uint32_t frag, int stamp) /* stamp: slot, -1 none */
{
   struct raw_render p = b->packet; p.pkt.ta_prior_render = ta; p.pkt.frag_prior_render = frag;
   if (stamp >= 0) { const uint64_t t = to == &q3 ? ts2.va + 96 : ts.va + stamp * 32; p.times = (struct drm_aurora_sub_timestamps){.ta_start_va = t, .ta_end_va = t + 8, .frag_start_va = t + 16, .frag_end_va = t + 24}; }
   raw_push_render(to, &p);
}
static struct times stamp(int slot) { struct times t; memcpy(&t, (char *)(slot == 3 ? ts2 : ts).cpu + slot * 32, 32); return t; }
/* A: value everywhere. kind 0: a slow triangle in the corner of the last tile; 1: a slow triangle anywhere; 2: nothing slow;
 * 3: many layers over the last quarter, all shaded. The slow shader only knows 4 bytes per pixel. geometry: also draws of
 * 32768 small visible triangles, in the same colour. */
static struct grid mesh(uint32_t size) { return (struct grid){32768, 8, 0, 0, size / 256.f, size / 128.f, size / 256.f, size / 128.f}; }
static struct built *
writer(uint32_t size, uint32_t bytes, uint64_t va, uint32_t value, uint32_t kind, uint32_t geometry)
{
   struct built *b = calloc(1, sizeof(*b)); struct pass p = pass(size, va, bytes); const uint32_t side = 32 << rnd(size >= 256 ? 3 : 2), room = size - side;
   const float x = kind ? rnd(room + 1) : room, y = kind ? rnd(room + 1) : room;
   p.layers[p.layer_count++] = (struct layer){.grid = whole, .color = {value, value, value, value}};
   if (geometry) p.layers[p.layer_count++] = (struct layer){.grid = mesh(size), .color = {value, value, value, value}, .repeat = geometry};
   if (kind < 2) p.layers[p.layer_count++] = (struct layer){.grid = {1, 0, x, y, 0, 0, side, side}, .fragment = "rl_slow", .color = {value, 100 + rnd(3000)}};
   if (kind == 3) p.layers[p.layer_count++] = (struct layer){.grid = {1, 0, size / 2, size / 2, 0, 0, 1e5f, 1e5f}, .color = {value, value, value, value}, .repeat = 8 << rnd(4), .pass_type = 1};
   build_pass(&r, &p, b); return b;
}
static struct raw *space = &r; /* where the B passes are built */
static struct built *
loader(uint32_t size, uint64_t va, const struct target *from, uint32_t draws) /* B: only the tile load and the store; draws: 32768 triangles each, off screen, so that tiling takes longer */
{
   struct built *b = calloc(1, sizeof(*b)); struct pass p = pass(size, va, from->bytes); p.load = true; p.load_from = from;
   if (draws) p.layers[p.layer_count++] = (struct layer){.grid = {32768, 8, -1e5f, -1e5f, 1, 1, 1, 1}, .repeat = draws};
   build_pass(space, &p, b); return b;
}
static struct built *
reader(uint32_t size, uint64_t va, const struct target *from, uint32_t base, uint32_t flip, uint32_t geometry) /* B: what it samples plus base */
{
   struct built *b = calloc(1, sizeof(*b)); struct pass p = pass(size, va, 4); p.layers[p.layer_count++] = (struct layer){.grid = whole, .fragment = "rl_tex", .color = {base, flip, flip}, .texture = from};
   if (geometry) p.layers[p.layer_count++] = (struct layer){.grid = mesh(size), .fragment = "rl_tex", .color = {base, flip, flip}, .texture = from, .repeat = geometry};
   build_pass(space, &p, b); return b;
}

/* A tiny render on its own at the end of a round: the kernel uses a second render pair once a queue looked busy for a while,
 * and this makes it look idle again. */
static double alone(const struct built *x) { double best = 1; for (int n = 0; n < 4; n++) { const double t0 = raw_now(); push(&q, x, 1, 1, -1); kick(&q); finish(); const double t = raw_now() - t0; if (t < best) best = t; } return best; } /* the first ones also wake the GPU up */
static void settle(const struct built *x) { push(&q, x, 1, 1, -1); kick(&q); finish(); trace_read(); }

/* ---- R1 (and the fragment part of R3) ---- */
static void
r1(double seconds, uint32_t size, uint32_t bytes)
{
   enum { SEP = 1, ONE = 2 }; /* A and B in kicks of their own, or in one */
   static const struct { const char *name; enum role role; uint32_t how, ta, frag, weight; bool x, q2, vm2; } v[] = {
      {"A|B no wait", CONTROL, SEP, 0, 0, 6}, {"A|B fragment waits", VARIANT, SEP, 0, 1, 4}, {"AB in one kick, fragment waits", VARIANT, ONE, 0, 1, 4}, {"A|B tiling waits", REFERENCE, SEP, 1, 1, 1},
      {"A|X|B no wait", CONTROL, SEP, 0, 0, 1, true}, {"A|X|B fragment waits for 2 back", VARIANT, SEP, 0, 2, 5, true}, {"A|X|B tiling waits for X", VARIANT, SEP, 1, 1, 1, true}, {"A|X|B tiling waits for 2 back", REFERENCE, SEP, 2, 2, 1, true},
      {"A|B on another queue, no wait", CONTROL, SEP, 0, 0, 1, false, true},
      {"A|B in another address space, no wait", CONTROL, SEP, 0, 0, 1, false, false, true}};
   const uint32_t words = size * size * (bytes / 4), wide = size * (bytes / 4); struct raw_mem a = shared(words * 4), b = raw_alloc(&r, words * 4, RAW_READBACK), b2 = raw_alloc(&r2, words * 4, RAW_READBACK), xm = raw_alloc(&r, 4096, RAW_DATA);
   struct built *A[VALUES], *B[8], *B2[8], X = {0}; uint64_t by[4][3] = {0}; const struct target from = pass(size, a.va, bytes).target; struct count c[N(v)] = {0}; uint32_t base[8]; double lasts[VALUES] = {0};
   for (uint32_t i = 0; i < VALUES; i++) A[i] = writer(size, bytes, a.va, 1 + i, bytes == 4 ? i & 3 : 2 + (i & 1), i & 4 ? 1 << rnd(4) : 0);
   for (uint32_t other = 0; other < 2; other++) for (uint32_t i = 0; i < 8; i++) { const uint64_t to = other ? b2.va : b.va; space = other ? &r2 : &r; base[i] = bytes == 4 && i < 6 ? (i & 3) << 8 : 0; (other ? B2 : B)[i] =  bytes == 4 && i < 6 ? reader(size, to, &from, base[i], i & 1 ? size - 1 : 0, i >= 4 ? i - 3 : 0) : loader(size, to, &from, i & 1 ? 1 + i : 0); }
   space = &r;
   struct pass xp = pass(32, xm.va, 4); build_pass(&r, &xp, &X);
   settle(&X); uint32_t last = 0; uint64_t cycle = 0; const double stop = raw_now() + seconds;
   /* once with everything in order, to know that the programs are right */
   for (uint32_t i = 0; i < VALUES + 8; i++) {
      const uint32_t k = i % VALUES, m = i % 8; push(&q, A[k], 1, 1, 0); push(&q, B[m], 1, 1, -1); kick(&q); finish(); trace_read(); const struct times t = stamp(0); lasts[k] = us(t.t[0], t.t[3]);
      if (!ON_PAPER) for (uint32_t j = 0; j < words; j++) if (((uint32_t *)b.cpu)[j] != 1 + k + base[m]) DIE("the programs are wrong: pixel %u is %x, expected %x", j, ((uint32_t *)b.cpu)[j], 1 + k + base[m]);
      last = k;
   }
   for (; raw_now() < stop; cycle++) for (uint32_t i = 0; i < N(v); i++) for (uint32_t w = 0; w < v[i].weight; w++) {
      doing = v[i].name; if ((v[i].ta > 1 || v[i].frag > 1) && !(r.info.feat_compat & DRM_AURORA_FEAT_EXACT_RENDER_PRIOR)) continue; /* the kernel would refuse it */
      uint32_t k = rnd(VALUES - 1); k += k >= last; last = k; const uint32_t m = rnd(8), t = cycle & 1; struct raw_queue *second = v[i].q2 ? &q2 : v[i].vm2 ? &q3 : &q; const uint32_t *got = v[i].vm2 ? b2.cpu : b.cpu;
      push(&q, A[k], 0, 0, t ? 0 : -1); if (v[i].how == SEP) kick(&q);
      /* B comes at once, a little later, or (most often) somewhere around the end of A */
      if (v[i].how == SEP) { const uint32_t way = rnd(4); if (way == 1) spin(rnd(60)); if (way > 1) spin((lasts[k] > 80 ? lasts[k] - 80 : 0) + rnd(100)); }
      if (v[i].x) { push(&q, &X, 0, 0, t ? 1 : -1); kick(&q); }
      push(second, (v[i].vm2 ? B2 : B)[m], v[i].ta, v[i].frag, t ? 2 : -1); kick(second); finish(); trace_read();
      const uint32_t want = 2 + v[i].x; const int where = qid_n != want ? UNKNOWN : qids[0] == qids[want - 1] ? SAME : OTHER; const uint64_t before = c[i].bad[where]; uint32_t tiles = 0;
      look(&c[i], where, got, words, base[m], 1 + k, &tiles, wide, 8 * bytes); const bool bad = c[i].bad[where] != before;
      if (t) { const struct times ta = stamp(0), tb = v[i].vm2 ? stamp(3) : stamp(2); lasts[k] = us(ta.t[0], ta.t[3]); timed(&c[i], &ta, &tb); c[i].bad_timed += bad; }
      if (bad && v[i].role != CONTROL) failure("R1", v[i].name, size, cycle, where, tiles, got, words, base[m] + 1 + k);
      if (v[i].role == CONTROL && where != OTHER && !v[i].q2 && !v[i].vm2) by[bytes == 4 ? k & 3 : 2 + (k & 1)][bytes != 4 || m >= 6 ? 2 : m & 1] += bad;
      if (bad && where == SAME && getenv("RL_TRACE")) {
         const struct times ta = stamp(0), tb = stamp(2); fprintf(stderr, "wrong on the same ring: %s, A kind %u, %u tiles%s\n", v[i].name, k, tiles, t ? "" : ", not timed");
         if (t) fprintf(stderr, "  from A's tiling start: A %.1f %.1f %.1f, B %.1f %.1f %.1f %.1f us\n", us(ta.t[0], ta.t[1]), us(ta.t[0], ta.t[2]), us(ta.t[0], ta.t[3]), us(ta.t[0], tb.t[0]), us(ta.t[0], tb.t[1]), us(ta.t[0], tb.t[2]), us(ta.t[0], tb.t[3]));
         for (uint32_t j = 0; j < seen_n; j++) fprintf(stderr, "  %s\n", seen[j]);
      }
      settle(&X); seen_n = 0;
   }
   char setup[64]; snprintf(setup, sizeof(setup), "\"size\":%u,\"bytes\":%u", size, bytes); const char *names[N(v)]; enum role roles[N(v)]; for (uint32_t i = 0; i < N(v); i++) names[i] = v[i].name, roles[i] = v[i].role;
   report("R1", setup, names, roles, c, N(v));
   fprintf(stderr, "same-queue control, wrong rounds by A (slow corner, slow anywhere, fast, overdraw) and B (sample, sample mirrored, load):"); for (int i = 0; i < 4; i++) fprintf(stderr, " %llu/%llu/%llu", L(by[i][0]), L(by[i][1]), L(by[i][2])); fputc('\n', stderr);
}

/* ---- R1 with a deep queue: A, then five renders that each copy the one before into a target of their own ---- */
static void
r1_chain(double seconds, uint32_t size, uint32_t bytes)
{
   enum { HOPS = 5, KINDS = 4 };
   static const struct { const char *name; enum role role; uint32_t ta, frag, weight; bool swap; } v[] = {
      {"chain of 6, no wait", CONTROL, 0, 0, 4}, {"chain of 6, fragment waits", VARIANT, 0, 1, 4}, {"chain of 6, tiling waits", REFERENCE, 1, 1, 1}, {"chain of 6 on alternating queues, no wait", CONTROL, 0, 0, 1, true}};
   const uint32_t words = size * size * (bytes / 4); struct target t[HOPS + 1]; struct raw_mem out = {0}; struct built *A[VALUES], *H[HOPS][KINDS], X = {0}; struct count c[N(v)] = {0};
   for (uint32_t i = 0; i <= HOPS; i++) { const struct raw_mem m = raw_alloc(&r, words * 4, i == HOPS ? RAW_READBACK : RAW_DATA); t[i] = pass(size, m.va, bytes).target; if (i == HOPS) out = m; }
   struct raw_mem xm = raw_alloc(&r, 4096, RAW_DATA); struct pass xp = pass(32, xm.va, 4); build_pass(&r, &xp, &X);
   for (uint32_t i = 0; i < VALUES; i++) A[i] = writer(size, bytes, t[0].va, 1 + i, bytes == 4 ? i & 3 : 2 + (i & 1), i & 4 ? 1 << rnd(4) : 0);
   for (uint32_t h = 0; h < HOPS; h++) for (uint32_t k = 0; k < KINDS; k++) H[h][k] = bytes == 4 && k < 2 ? reader(size, t[h + 1].va, &t[h], 0, k ? size - 1 : 0, rnd(4)) : loader(size, t[h + 1].va, &t[h], rnd(2) << rnd(4));
   uint32_t last = VALUES; uint64_t cycle = 0;
   for (uint32_t k = 0; k < VALUES; k++) { /* in order once: the programs are right, and every target holds a known value */
      push(&q, A[k], 1, 1, -1); for (uint32_t h = 0; h < HOPS; h++) push(&q, H[h][k % KINDS], 1, 1, -1); kick(&q); finish(); trace_read(); last = k;
      if (!ON_PAPER) for (uint32_t j = 0; j < words; j++) if (((uint32_t *)out.cpu)[j] != 1 + k) DIE("the programs are wrong: pixel %u is %x, expected %x", j, ((uint32_t *)out.cpu)[j], 1 + k);
   }
   settle(&X);
   for (const double stop = raw_now() + seconds; raw_now() < stop; cycle++) for (uint32_t i = 0; i < N(v); i++) for (uint32_t w = 0; w < v[i].weight; w++) {
      doing = v[i].name;
      uint32_t k = rnd(VALUES - (last < VALUES)); k += k >= last; last = k; const uint32_t tm = cycle & 1, gap = rnd(3) ? 0 : rnd(40);
      push(&q, A[k], 0, 0, tm ? 0 : -1); kick(&q);
      for (uint32_t h = 0; h < HOPS; h++) { struct raw_queue *to = v[i].swap && !(h & 1) ? &q2 : &q; if (gap) spin(gap); push(to, H[h][rnd(KINDS)], v[i].ta, v[i].frag, tm && h == 0 ? 2 : -1); kick(to); }
      finish(); trace_read(); int where = qid_n != HOPS + 1 ? UNKNOWN : SAME; if (where == SAME) for (uint32_t j = 1; j <= HOPS; j++) if (qids[j] != qids[0]) where = OTHER;
      const uint64_t before = c[i].bad[where]; uint32_t tiles = 0; look(&c[i], where, out.cpu, words, 0, 1 + k, &tiles, size * (bytes / 4), 8 * bytes); const bool bad = c[i].bad[where] != before;
      if (tm) { const struct times ta = stamp(0), tb = stamp(2); timed(&c[i], &ta, &tb); c[i].bad_timed += bad; }
      if (bad && v[i].role != CONTROL) failure("R1 chain", v[i].name, size, cycle, where, tiles, out.cpu, words, 1 + k);
      settle(&X);
   }
   char setup[64]; snprintf(setup, sizeof(setup), "\"size\":%u,\"bytes\":%u", size, bytes); const char *names[N(v)]; enum role roles[N(v)]; for (uint32_t i = 0; i < N(v); i++) names[i] = v[i].name, roles[i] = v[i].role;
   report("R1 chain", setup, names, roles, c, N(v));
}

/* ---- compute packets around the renders ---- */
static struct drm_aurora_compute_program need[64]; static uint32_t need_n;
struct job { struct stream s; uint32_t first; };
static struct job begin(void) { cs_used = (cs_used + 63) & ~63u; return (struct job){{.cpu = (uint8_t *)cs.cpu + cs_used, .va = cs.va + cs_used, .cap = cs.size - cs_used}, need_n}; }
static void
launch(struct job *j, const struct program *p, uint32_t x, uint32_t y)
{
   struct launch l = launch_defaults(&r, (uint32_t[]){x, y, 1}, (uint32_t[]){y > 1 ? 8 : 64, y > 1 ? 8 : 1, 1}); enc_launch(&r, &j->s, p, &l); if (need_n == N(need)) DIE("too many launches");
   if (enc_resources(&r, p, &l, &need[need_n])) need_n++;
}
static struct raw_queue *compute_to = &q; static uint32_t compute_flags; static uint64_t compute_stamp; /* where the next packet stores its start and end */
static void
send_with(struct job *j, uint32_t after_render, uint32_t after_compute, uint32_t tail)
{
   if (tail) enc_barrier(&r, &j->s, tail);
   enc_end(&r, &j->s); cs_used += j->s.len;
   raw_push(compute_to, &(struct raw_compute){.stream = j->s.va, .stream_end = j->s.va + j->s.len, .prior_render = after_render, .prior_compute = after_compute, .flags = compute_flags, .start_va = compute_stamp, .end_va = compute_stamp ? compute_stamp + 8 : 0, .programs = &need[j->first], .program_count = need_n - j->first});
}
static void send(struct job *j, uint32_t after_render, uint32_t after_compute) { send_with(j, after_render, after_compute, enc_barrier_words(&r).strong_memory); } /* results become visible to the CPU */
static struct program put(uint32_t kind, uint64_t to, uint32_t value, uint32_t spins);
static struct program get(uint64_t from, uint64_t to, uint32_t words) { return enc_program(&r, pass_shader(&r, "get"), (uint64_t[]){from, to, 1, FACTOR | (uint64_t)(words - 1) << 32}, 4); }

/* Makes q and q2 two queues whose compute runs side by side, whichever is kicked first. Not every two do on the M1: the kernel puts the first in ring 0 and the second in ring 1 + number % 3 (tier3_pick_comp_queue), and
 * one of those rings waits for ring 0. Which one differs from boot to boot, and a pair may do in one order only. So pairs are tried in both orders, with a new queue after each failure, as in litmus.c.
 * RL_ONE_ORDER=1 takes a pair on purpose that never does if q is first, to see what such a test misses. */
static char pair_[128]; /* for the rows */
static void
two_queues(void)
{
   enum { TRIES = 8, MOST = 6 }; struct raw_queue some[MOST] = {q, q2}; const struct raw_mem m = raw_alloc(&r, 4096, RAW_DATA); const struct program brief = put(0, m.va, 1, 1); struct program lasting; int most = -1, one = 0, two = 1, n = 1; const bool bad = getenv("RL_ONE_ORDER");
#define SEND(to, p) do { compute_to = to; struct job j = begin(); launch(&j, p, 64, 1); send_with(&j, 1, 1, 0); kick(to); } while (0)
   double took = 0; for (uint32_t turns = 1000; took < 3e-3; turns *= 2) { if (turns > 1 << 28) DIE("no shader lasts 3 ms"); lasting = put(0, m.va + 2048, 1, turns); took = 1; for (int i = 0; i < 3; i++) { const double t0 = raw_now(); SEND(&some[0], &lasting); finish(); need_n = 0; const double t = raw_now() - t0; if (t < took) took = t; } }
   for (; most < TRIES && n < MOST; n++) {
      if (n > 1) raw_queue_open(&r, &some[n]);
      for (int k = 0; k < n && most < TRIES; k++) {
         int both[2] = {0}; struct raw_queue *const pair[2] = {&some[k], &some[n]};
         for (int i = 0; i < 2 * TRIES; i++) { SEND(pair[i & 1], &lasting); SEND(pair[!(i & 1)], &brief); wait_for(1); both[i & 1] += !finished(0); finish(); need_n = 0; }
         fprintf(stderr, "queues %u and %u, modulo 3 %u and %u: side by side in %d of %d if the one is first, %d if the other is\n", pair[0]->id, pair[1]->id, pair[0]->id % 3, pair[1]->id % 3, both[0], TRIES, both[1]);
         const int least = both[0] < both[1] ? both[0] : both[1]; if (bad ? !least && both[0] + both[1] == TRIES : least > most) most = bad ? TRIES : least, one = bad && both[0] ? n : k, two = bad && both[0] ? k : n;
      }
   }
#undef SEND
   if (most < TRIES / 2) DIE("no two such queues found"); q = some[one]; q2 = some[two]; compute_to = &q;
   snprintf(pair_, sizeof(pair_), "\"queues\":[%u,%u],\"queues_opened\":%d,\"tries_each_order\":%d,\"side_by_side_in_the_worse_order\":%d", q.id, q2.id, n, TRIES, bad ? 0 : most);
}

/* ---- vertex work: 49152 vertices write or read 32768 words ---- */
enum { VERTICES = 49152, SLOTS = 32768 };
static struct built *
vertices(uint64_t target, const char *shader, const uint32_t *u, uint32_t n, uint32_t count, uint64_t indirect)
{
   struct built *b = calloc(1, sizeof(*b)); struct pass p = pass(32, target, 4); struct layer l = {.vertex = shader, .vertex_uniform_count = n, .vertices = count, .indirect_va = indirect}; memcpy(l.vertex_uniforms, u, n * 4);
   p.layers[p.layer_count++] = l; build_pass(space, &p, b); return b;
}
static struct built *vput(uint64_t target, uint64_t to, uint32_t value, uint32_t spins, uint32_t count) { return vertices(target, "rl_vput", (uint32_t[]){to, to >> 32, value, spins}, 4, count, 0); }
static struct built *vget(uint64_t target, uint64_t from, uint64_t to, uint64_t indirect) { return vertices(target, "rl_vget", (uint32_t[]){from, from >> 32, to, to >> 32, FACTOR, SLOTS - 1}, 6, VERTICES, indirect); }

/* ---- the vertex part of R3 ---- */
static void
r3(double seconds)
{
   static const struct { const char *name; enum role role; uint32_t ta, frag, weight; bool q2, compute, vm2, together; } v[] = {
      {"A|B no wait", VARIANT, 0, 0, 6}, {"A|B tiling waits for the fragment half", REFERENCE, 1, 1, 1}, {"A|B on another queue, no wait", CONTROL, 0, 0, 1, true}, {"A|compute reads, no wait", CONTROL, 0, 0, 1, false, true},
      {"A, compute reads in one kick, no wait", CONTROL, 0, 0, 1, false, true, false, true}, {"A|B in another address space, no wait", CONTROL, 0, 0, 1, false, false, true}};
   struct raw_mem buf = shared(SLOTS * 8), out = raw_alloc(&r, VERTICES * 4, RAW_READBACK), out2 = raw_alloc(&r2, VERTICES * 4, RAW_READBACK), t3 = raw_alloc(&r2, 4096, RAW_DATA), t = raw_alloc(&r, 4096, RAW_DATA), t2 = raw_alloc(&r, 4096, RAW_DATA), xx = raw_alloc(&r, 4096, RAW_DATA);
   struct built *A[VALUES], *B = vget(t2.va, buf.va, out.va, 0), *B2, X = {0}; struct count c[N(v)] = {0}; space = &r2; B2 = vget(t3.va, buf.va, out2.va, 0); space = &r; struct pass xp = pass(32, xx.va, 4); build_pass(&r, &xp, &X);
   for (uint32_t i = 0; i < VALUES; i++) A[i] = vput(t.va, buf.va, 1 + i, 30 + rnd(1500), VERTICES);
   const struct program read = get(buf.va, out.va, SLOTS); uint32_t last = 0; uint64_t cycle = 0;
   for (uint32_t k = 0; k < VALUES; k++) {
      push(&q, A[k], 1, 1, -1); push(&q, B, 1, 1, -1); kick(&q); finish();
      if (!ON_PAPER) for (uint32_t j = 0; j < VERTICES; j++) if (((uint32_t *)out.cpu)[j] != 1 + k) DIE("the programs are wrong: vertex %u read %x, expected %x", j, ((uint32_t *)out.cpu)[j], 1 + k);
      last = k;
   }
   settle(&X);
   for (const double stop = raw_now() + seconds; raw_now() < stop; cycle++) for (uint32_t i = 0; i < N(v); i++) for (uint32_t w = 0; w < v[i].weight; w++) {
      doing = v[i].name;
      uint32_t k = rnd(VALUES - 1); k += k >= last; last = k; const uint32_t tm = cycle & 1; struct raw_queue *second = v[i].q2 ? &q2 : v[i].vm2 ? &q3 : &q; const uint32_t *got = v[i].vm2 ? out2.cpu : out.cpu; need_n = 0;
      push(&q, A[k], 0, 0, tm ? 0 : -1); if (!v[i].together) { kick(&q); if (rnd(2)) spin(rnd(60)); }
      if (v[i].compute) { struct job j = begin(); launch(&j, &read, SLOTS, 1); send(&j, 0, 0); } else push(second, v[i].vm2 ? B2 : B, v[i].ta, v[i].frag, tm ? 2 : -1);
      kick(second); finish(); trace_read();
      const int where = qid_n != 2 ? UNKNOWN : qids[0] == qids[1] ? SAME : OTHER; const uint64_t before = c[i].bad[where]; uint32_t tiles = 0;
      look(&c[i], where, got, v[i].compute ? SLOTS : VERTICES, 0, 1 + k, &tiles, 0, 0); const bool bad = c[i].bad[where] != before;
      if (tm && !v[i].compute) { struct times a = stamp(0), b = stamp(v[i].vm2 ? 3 : 2); a.t[2] = a.t[0], a.t[3] = a.t[1], b.t[2] = b.t[0], b.t[3] = b.t[1]; /* here the tiling halves count */ timed(&c[i], &a, &b); c[i].bad_timed += bad; }
      if (bad && v[i].role != CONTROL) failure("R3", v[i].name, SLOTS, cycle, where, 0, got, VERTICES, 1 + k);
      settle(&X);
   }
   char setup[64]; snprintf(setup, sizeof(setup), "\"vertices\":%u", VERTICES); const char *names[N(v)]; enum role roles[N(v)]; for (uint32_t i = 0; i < N(v); i++) names[i] = v[i].name, roles[i] = v[i].role;
   report("R3 vertex", setup, names, roles, c, N(v));
}

/* ---- R4 ---- */
static struct program
fetch(uint32_t size, uint64_t from, uint64_t to) /* out[pixel] = texel */
{
   const struct target t = pass(size, from, 4).target; struct raw_mem d = raw_alloc(&r, 4096, RAW_DATA); uint32_t w[8]; enc_texture_descriptor(&r, w, &t); memcpy(d.cpu, w, 32); enc_sampler_descriptor(&r, w); memcpy((char *)d.cpu + 64, w, 32);
   return enc_texture_program(&r, pass_shader(&r, "rl_ctex"), (uint32_t[]){to, to >> 32, size, 0}, d.va, d.va + 64);
}
static void
r4(double seconds, uint32_t size)
{
   const struct barrier_words bw = enc_barrier_words(&r); static const char *const read_as[] = {"target as a buffer", "target as a texture", "buffer written by vertex shaders"};
   const struct { const char *name; enum role role; uint32_t head; bool early, alias; } v[] = {
      {"head none", VARIANT, bw.none}, {"head weak", VARIANT, bw.weak}, {"head strong", VARIANT, bw.strong}, {"head strong and memory", VARIANT, bw.strong_memory},
      {"no wait for the render", CONTROL, bw.strong_memory, true}, {"read through a second address, head strong", CONTROL, bw.strong, false, true}, {"read through a second address, head strong and memory", VARIANT, bw.strong_memory, false, true}};
   const uint32_t words = size * size; struct raw_mem a = raw_alloc(&r, words * 4, RAW_DATA), a2 = raw_alias(&r, &a, 0), out = raw_alloc(&r, words * 4, RAW_READBACK), junk = raw_alloc(&r, words * 4, RAW_DATA), xm = raw_alloc(&r, 4096, RAW_DATA);
   struct raw_mem vb = raw_alloc(&r, SLOTS * 8, RAW_DATA), vb2 = raw_alias(&r, &vb, 0), vo = raw_alloc(&r, SLOTS * 4, RAW_READBACK), vj = raw_alloc(&r, SLOTS * 4, RAW_DATA);
   struct built *A[3][VALUES]; struct count c[3][N(v)] = {0}; for (uint32_t i = 0; i < VALUES; i++) A[0][i] = A[1][i] = writer(size, 4, a.va, 1 + i, i & 3, 0), A[2][i] = vput(xm.va, vb.va, 1 + i, 30 + rnd(1000), VERTICES);
   struct program read[3][2], warm[3][2]; for (int i = 0; i < 2; i++) { read[2][i] = get(i ? vb2.va : vb.va, vo.va, SLOTS); warm[2][i] = get(i ? vb2.va : vb.va, vj.va, SLOTS); const uint64_t at = i ? a2.va : a.va; read[0][i] = get(at, out.va, words); read[1][i] = fetch(size, at, out.va); warm[0][i] = get(at, junk.va, words); warm[1][i] = fetch(size, at, junk.va); }
   uint32_t *plain = malloc(words * 4), last = VALUES; uint64_t cycle = 0;
   for (const double stop = raw_now() + seconds; raw_now() < stop; cycle++) for (uint32_t tex = 0; tex < 3; tex++) for (uint32_t i = 0; i < N(v); i++) {
      uint32_t k = rnd(VALUES - 1); k += k >= last; last = k; need_n = 0; const uint32_t n = tex == 2 ? SLOTS : words, x = tex == 1 ? size : n, y = tex == 1 ? size : 1; /* tex: 0 target read as a buffer, 1 as a texture, 2 a buffer that vertex shaders wrote */
      struct job w = begin(); launch(&w, &warm[tex][v[i].alias], x, y); send(&w, 1, 1);
      struct raw_render p = A[tex][k]->packet; p.pkt.ta_prior_compute = p.pkt.frag_prior_compute = 1; raw_push_render(&q, &p);
      struct job j = begin(); if (v[i].head) enc_barrier(&r, &j.s, v[i].head); launch(&j, &read[tex][v[i].alias], x, y); send(&j, v[i].early ? 0 : 1, 1);
      kick(&q); finish(); trace_read(); uint32_t tiles = 0; const uint64_t before = c[tex][i].bad[UNKNOWN]; const uint32_t *got = tex == 2 ? vo.cpu : out.cpu;
      if (!tex) { for (uint32_t o = 0; o < words; o++) plain[o] = got[o] ^ (o * FACTOR & (words - 1)); got = plain; } /* get gives buffer[p] ^ p */
      look(&c[tex][i], UNKNOWN, got, n, 0, 1 + k, &tiles, tex == 1 ? size : 0, 32); const bool bad = c[tex][i].bad[UNKNOWN] != before;
      if (!cycle && !v[i].early && !v[i].alias && v[i].head == bw.strong_memory && bad) SURPRISE("R4: %s read of word 0 is %x, expected %x", read_as[tex], got[0], 1 + k);
      if (bad && v[i].role != CONTROL) failure(tex == 2 ? "R4 vertex-written buffer" : tex ? "R4 texture" : "R4 buffer", v[i].name, size, cycle, UNKNOWN, tiles, got, n, 1 + k);
   }
   const char *names[N(v)]; enum role roles[N(v)]; for (uint32_t i = 0; i < N(v); i++) names[i] = v[i].name, roles[i] = v[i].role;
   for (uint32_t tex = 0; tex < 3; tex++) { char setup[96]; snprintf(setup, sizeof(setup), "\"size\":%u,\"read_as\":\"%s\"", size, read_as[tex]); report("R4", setup, names, roles, c[tex], N(v)); }
}

/* ---- C4texture and C2texture: compute writes, then compute reads through a texture ---- */
static const char *const store[] = {"put", "put_coherent"}; /* do stores set the coherent bit (AGX3)? */
static struct program put(uint32_t kind, uint64_t to, uint32_t value, uint32_t spins) { return enc_program(&r, pass_shader(&r, store[kind]), (uint64_t[]){to, value, spins, 1}, 4); } /* word p becomes value ^ p */
static void fill(const struct raw_mem *m, uint32_t words) { for (uint32_t i = 0; i < m->size / 4; i++) ((uint32_t *)m->cpu)[i] = i % words ^ 1; } /* as if value 1 had been put there */
static const uint32_t *undo(uint32_t *plain, const uint32_t *got, uint32_t words) { for (uint32_t o = 0; o < words; o++) plain[o] = got[o] ^ o; return plain; }
static void
texture(const char *test, double seconds, bool packets)
{
   /* head: before the read. tail: after the write. In one packet they are the same thing. The caches are filled with the old contents in
    * a packet of its own, so that no barrier stands between that and the write but the one under test. */
   const struct barrier_words bw = enc_barrier_words(&r); struct v { const char *name; enum role role; uint32_t tail, head; bool alias; };
   const struct v one[] = {{"write read", CONTROL, 0, 0, false}, {"write weak read", VARIANT, bw.weak, 0, false}, {"write strong read", VARIANT, bw.strong, 0, false}, {"write memory read", VARIANT, bw.strong_memory, 0, false},
      {"write weak read alias", VARIANT, bw.weak, 0, true}, {"write strong read alias", VARIANT, bw.strong, 0, true}, {"write memory read alias", VARIANT, bw.strong_memory, 0, true}};
   const struct v two[] = {{"write -> read alias", CONTROL, 0, 0, true}, {"write -> read", VARIANT, 0, 0, false}, {"write weak -> read", VARIANT, bw.weak, 0, false}, {"write strong -> read", VARIANT, bw.strong, 0, false}, {"write memory -> read", VARIANT, bw.strong_memory, 0, false},
      {"write -> strong read", VARIANT, 0, bw.strong, false}, {"write memory -> read alias", REFERENCE, bw.strong_memory, 0, true}};
   enum { N_ = N(one), CHAINS = 4 }; _Static_assert(N(one) == N(two), "one table size"); const struct v *v = packets ? two : one; static const uint32_t sizes[] = {64, 256}; const uint32_t kinds = r.agx3 ? 2 : 1;
   struct raw_mem a = raw_alloc(&r, 256 * 256 * 4, RAW_DATA), a2 = raw_alias(&r, &a, 0), out = raw_alloc(&r, CHAINS * a.size, RAW_READBACK), junk = raw_alloc(&r, a.size, RAW_DATA); static uint32_t plain[256 * 256]; fill(&a, N(plain));
   for (uint32_t z = 0; z < N(sizes); z++) for (uint32_t s = 0; s < kinds; s++) {
      const uint32_t size = sizes[z], words = size * size; struct program write[VALUES], warm[2], read[CHAINS][2]; struct count c[N_] = {0}; uint32_t next = 0; uint64_t cycle = 0;
      for (uint32_t i = 0; i < VALUES; i++) write[i] = put(s, a.va, 1 + i, 1 + rnd(16));
      for (int i = 0; i < 2; i++) { warm[i] = fetch(size, i ? a2.va : a.va, junk.va); for (uint32_t j = 0; j < CHAINS; j++) read[j][i] = fetch(size, i ? a2.va : a.va, out.va + j * a.size); }
      for (const double stop = raw_now() + seconds / N(sizes) / kinds; raw_now() < stop; cycle++) for (uint32_t i = 0; i < N_; i++) {
         uint32_t k[CHAINS]; need_n = 0; doing = v[i].name;
         for (uint32_t j = 0; j < CHAINS; j++) {
            k[j] = next++ % VALUES; struct job w = begin(); launch(&w, &warm[v[i].alias], size, size); send_with(&w, 0, j != 0, 0);
            w = begin(); launch(&w, &write[k[j]], words, 1); if (packets) { send_with(&w, 0, 1, v[i].tail); w = begin(); if (v[i].head) enc_barrier(&r, &w.s, v[i].head); } else if (v[i].tail) enc_barrier(&r, &w.s, v[i].tail);
            launch(&w, &read[j][v[i].alias], size, size); send(&w, 0, 1);
         }
         kick(&q); finish(); trace_read();
         for (uint32_t j = 0; j < CHAINS; j++) {
            const uint32_t *got = undo(plain, (uint32_t *)((char *)out.cpu + j * a.size), words); uint32_t tiles = 0; const uint64_t before = c[i].bad[UNKNOWN]; look(&c[i], UNKNOWN, got, words, 0, 1 + k[j], &tiles, size, 32);
            if (c[i].bad[UNKNOWN] != before && v[i].tail == bw.strong_memory && !v[i].alias && !cycle) SURPRISE("%s: texel 0 is %x, expected %x", test, got[0], 1 + k[j]);
            if (c[i].bad[UNKNOWN] != before && v[i].role != CONTROL) failure(test, v[i].name, size, cycle, UNKNOWN, tiles, got, words, 1 + k[j]);
         }
      }
      const char *names[N_]; enum role roles[N_]; for (uint32_t i = 0; i < N_; i++) names[i] = v[i].name, roles[i] = v[i].role;
      char setup[96]; snprintf(setup, sizeof(setup), "\"size\":%u,\"read_as\":\"texture\",\"store\":\"%s\"", size, s ? "coherent" : "plain"); report(test, setup, names, roles, c, N_);
   }
}

/* ---- R5 ---- */
static bool
drawn(const uint32_t *o, uint32_t v, uint32_t mark) /* did the indirect draw use the arguments v, v^1, v^2: vertices, instances, first? */
{
   for (uint32_t i = 0; i < 64; i++) if ((o[i] == mark) != (i >= (v ^ 2) && i < (v ^ 2) + v)) return false;
   return true;
}
static void
r5(double seconds, uint32_t size)
{
   static const struct { const char *name; enum role role; uint32_t wait; bool alias; } v[] = {
      {"tiling waits", VARIANT, 1}, {"no wait", CONTROL, 0}, {"tiling waits, read through a second address", CONTROL, 1, true}};
   static const char *const kind[] = {"texture in a fragment shader", "buffer in a vertex shader", "indirect draw arguments"}; enum { KINDS = 3, DRAWS = 6 };
   const uint32_t words = size * size; struct raw_mem a = raw_alloc(&r, words * 4, RAW_DATA), a2 = raw_alias(&r, &a, 0), out = raw_alloc(&r, words * 4, RAW_READBACK), junk = raw_alloc(&r, words * 4, RAW_DATA), xm = raw_alloc(&r, 4096, RAW_DATA), xb = raw_alloc(&r, 4096, RAW_DATA), xx = raw_alloc(&r, 4096, RAW_DATA); /* targets in buffers of their own: the kernel orders renders that share one */
   struct raw_mem vb = raw_alloc(&r, SLOTS * 8, RAW_DATA), vb2 = raw_alias(&r, &vb, 0), vo = raw_alloc(&r, VERTICES * 4, RAW_READBACK), vj = raw_alloc(&r, VERTICES * 4, RAW_DATA);
   struct raw_mem ib = raw_alloc(&r, 4096, RAW_DATA), ib2 = raw_alias(&r, &ib, 0), io_ = raw_alloc(&r, VERTICES * 4, RAW_READBACK), ones = raw_alloc(&r, SLOTS * 4, RAW_DATA);
   static struct built *A[KINDS][VALUES], *B[KINDS][2], *W[KINDS][2]; struct built X = {0}; struct count c[KINDS][N(v)] = {0}; struct pass xp = pass(32, xx.va, 4); build_pass(&r, &xp, &X);
   for (uint32_t j = 0; j < SLOTS; j++) ((uint32_t *)ones.cpu)[j] = 77 ^ j; /* vget turns this into 77 for every vertex */
   for (uint32_t i = 0; i < VALUES; i++) { A[0][i] = writer(size, 4, a.va, 1 + i, i & 3, 0); A[1][i] = vput(xm.va, vb.va, 1 + i, 30 + rnd(1000), VERTICES); A[2][i] = vput(xm.va, ib.va, 3 * (1 + i % DRAWS), 30 + rnd(3000), 6); }
   memcpy(ib.cpu, (uint32_t[]){3, 2, 1, 0}, 16);
   for (int i = 0; i < 2; i++) {
      const struct target t = pass(size, i ? a2.va : a.va, 4).target; B[0][i] = reader(size, out.va, &t, 0, 0, 0); W[0][i] = reader(size, junk.va, &t, 0, 0, 0);
      B[1][i] = vget(xb.va, i ? vb2.va : vb.va, vo.va, 0); W[1][i] = vget(xb.va, i ? vb2.va : vb.va, vj.va, 0); B[2][i] = vget(xb.va, ones.va, io_.va, i ? ib2.va : ib.va); W[2][i] = vget(xb.va, ones.va, vj.va, i ? ib2.va : ib.va);
   }
   uint32_t last[KINDS] = {VALUES, VALUES, 0}; uint64_t cycle = 0; bool sure[KINDS] = {0};
   for (const double stop = raw_now() + seconds; raw_now() < stop; cycle++) for (uint32_t g = 0; g < KINDS; g++) for (uint32_t i = 0; i < N(v); i++) {
      const uint32_t values = g == 2 ? DRAWS : VALUES; uint32_t k = rnd(values - (last[g] < values)); k += k >= last[g]; const uint32_t old = last[g]; last[g] = k;
      if (g == 2) memset(io_.cpu, 0, 256);
      push(&q, W[g][v[i].alias], 1, 1, -1); push(&q, A[g][k], 1, 1, -1); kick(&q); push(&q, B[g][v[i].alias], v[i].wait, v[i].wait, -1); kick(&q); finish(); trace_read();
      const int where = qid_n != 3 ? UNKNOWN : qids[1] == qids[2] ? SAME : OTHER; struct count *n = &c[g][i]; const uint64_t before = n->bad[where]; uint32_t tiles = 0;
      if (g == 0) look(n, where, out.cpu, words, 0, 1 + k, &tiles, size, 32);
      else if (g == 1) look(n, where, vo.cpu, VERTICES, 0, 1 + k, &tiles, 0, 0);
      else { n->rounds[where]++; if (!drawn(io_.cpu, 3 * (1 + k), 77)) { n->bad[where]++; if (drawn(io_.cpu, 3 * (1 + old), 77)) n->stale++; else n->strange++; } }
      const bool bad = n->bad[where] != before;
      if (!i && !sure[g]) { if (bad && !cycle) fprintf(stderr, "first round of \"%s\" is wrong\n", kind[g]); sure[g] = true; }
      if (bad && v[i].role != CONTROL) failure("R5", kind[g], size, cycle, where, tiles, g == 0 ? out.cpu : g == 1 ? vo.cpu : io_.cpu, g == 0 ? words : g == 1 ? VERTICES : 64, g == 2 ? 77 : 1 + k);
      settle(&X);
   }
   const char *names[N(v)]; enum role roles[N(v)]; for (uint32_t i = 0; i < N(v); i++) names[i] = v[i].name, roles[i] = v[i].role;
   for (uint32_t g = 0; g < KINDS; g++) { char setup[96]; snprintf(setup, sizeof(setup), "\"size\":%u,\"read_as\":\"%s\"", size, kind[g]); report("R5", setup, names, roles, c[g], N(v)); }
}

static struct program
store_image(bool fence, uint32_t size, uint64_t to, uint32_t value, uint32_t spins) /* compute that stores texel p = p ^ value through an image; fence: its shader ends with the fence a driver may put there */
{
   const struct target t = pass(size, to, 4).target; struct raw_mem d = raw_alloc(&r, 4096, RAW_DATA); uint32_t w[8]; enc_store_descriptor(&r, w, &t); memcpy(d.cpu, w, 32); enc_sampler_descriptor(&r, w); memcpy((char *)d.cpu + 64, w, 32);
   return enc_texture_program(&r, pass_shader(&r, fence ? "rl_cimg_fence" : "rl_cimg"), (uint32_t[]){value, spins, size, 0}, d.va, d.va + 64);
}

/* ---- R6: compute writes, a render reads. Both halves of the render wait for the compute packet, or none does. R6image: it writes through an image. ---- */
static void
r6(double seconds, uint32_t size, bool image)
{
   const struct barrier_words bw = enc_barrier_words(&r); static const char *const kind[] = {"texture in a fragment shader", "buffer in a vertex shader", "indirect draw arguments"}; enum { KINDS = 3, DRAWS = 6 };
   const struct { const char *name; enum role role; uint32_t tail; bool early, alias, q2, fence; } v[] = {
      {"write -> read", VARIANT, 0}, {"write weak -> read", VARIANT, bw.weak}, {"write strong -> read", VARIANT, bw.strong}, {"write memory -> read", VARIANT, bw.strong_memory},
      {"write memory -> read, no wait", CONTROL, bw.strong_memory, true}, {"write -> read alias", CONTROL, 0, false, true}, {"write memory -> read alias", REFERENCE, bw.strong_memory, false, true},
      {"write -> read on another queue", VARIANT, 0, false, false, true}, {"write weak -> read on another queue", VARIANT, bw.weak, false, false, true}, {"write strong -> read on another queue", VARIANT, bw.strong, false, false, true}, {"write memory -> read on another queue", VARIANT, bw.strong_memory, false, false, true},
      {"write memory -> read on another queue, no wait", CONTROL, bw.strong_memory, true, false, true}, {"write -> read alias on another queue", CONTROL, 0, false, true, true}, {"write with a fence, memory -> read", REFERENCE, bw.strong_memory, false, false, false, true}}; /* another queue waits for the sync object, in hardware where the kernel can: hence the flag */
   const uint32_t visible = r.info.feat_compat & DRM_AURORA_FEAT_COMPUTE_VISIBLE_COMPLETION ? DRM_AURORA_COMPUTE_VISIBLE_COMPLETION : 0;
   const uint32_t words = size * size, stores = r.agx3 && !image ? 2 : 1; struct raw_mem a = raw_alloc(&r, words * 4, RAW_DATA), a2 = raw_alias(&r, &a, 0), vb = raw_alloc(&r, SLOTS * 4, RAW_DATA), vb2 = raw_alias(&r, &vb, 0), ib = raw_alloc(&r, 4096, RAW_DATA), ib2 = raw_alias(&r, &ib, 0);
   struct raw_mem out = raw_alloc(&r, words * 4, RAW_READBACK), vo = raw_alloc(&r, VERTICES * 4, RAW_READBACK), io_ = raw_alloc(&r, VERTICES * 4, RAW_READBACK), junk = raw_alloc(&r, words * 4, RAW_DATA), vj = raw_alloc(&r, VERTICES * 4, RAW_DATA), ones = raw_alloc(&r, SLOTS * 4, RAW_DATA), xb = raw_alloc(&r, 4096, RAW_DATA), xw = raw_alloc(&r, 4096, RAW_DATA);
   for (uint32_t j = 0; j < SLOTS; j++) ((uint32_t *)ones.cpu)[j] = 77 ^ j; /* vget turns this into 77 for every vertex */
   fill(&a, words); fill(&vb, SLOTS); memcpy(ib.cpu, (uint32_t[]){3, 2, 1, 0}, 16); static struct built *B[KINDS][2], *W[KINDS][2]; struct program write[KINDS][2][VALUES], fenced[VALUES]; uint32_t *plain = malloc(words * 4);
   for (int i = 0; i < 2; i++) {
      const struct target t = pass(size, i ? a2.va : a.va, 4).target; B[0][i] = reader(size, out.va, &t, 0, 0, 0); W[0][i] = reader(size, junk.va, &t, 0, 0, 0);
      B[1][i] = vget(xb.va, i ? vb2.va : vb.va, vo.va, 0); W[1][i] = vget(xw.va, i ? vb2.va : vb.va, vj.va, 0); B[2][i] = vget(xb.va, ones.va, io_.va, i ? ib2.va : ib.va); W[2][i] = vget(xw.va, ones.va, vj.va, i ? ib2.va : ib.va);
   }
   for (uint32_t s = 0; s < stores; s++) for (uint32_t i = 0; i < VALUES; i++) { const uint32_t n = 1 + rnd(32); write[0][s][i] = image ? store_image(false, size, a.va, 1 + i, n) : put(s, a.va, 1 + i, n); if (image) fenced[i] = store_image(true, size, a.va, 1 + i, n); write[1][s][i] = put(s, vb.va, 1 + i, 1 + rnd(32)); write[2][s][i] = put(s, ib.va, 3 * (1 + i % DRAWS), 1 + rnd(200)); }
   const uint32_t many[KINDS] = {words, SLOTS, 64}; uint32_t last[KINDS] = {VALUES, VALUES, 0};
   for (uint32_t s = 0; s < stores; s++) {
      struct count c[KINDS][N(v)] = {0}; uint64_t cycle = 0;
      for (const double stop = raw_now() + seconds / stores; raw_now() < stop; cycle++) for (uint32_t g = 0; g < (image ? 1 : KINDS); g++) for (uint32_t i = 0; i < N(v) - !image; i++) {
         const uint32_t values = g == 2 ? DRAWS : VALUES; uint32_t k = rnd(values - (last[g] < values)); k += k >= last[g]; const uint32_t old = last[g]; last[g] = k; need_n = 0; doing = v[i].name;
         if (g == 2) memset(io_.cpu, 0, 256);
         push(&q, W[g][v[i].alias], 1, 1, -1); struct job j = begin(); launch(&j, v[i].fence ? &fenced[k] : &write[g][s][k], image ? size : many[g], image ? size : 1); compute_flags = v[i].q2 ? visible : 0; send_with(&j, 1, 1, v[i].tail); compute_flags = 0;
         struct raw_render p = B[g][v[i].alias]->packet; if (v[i].q2) ; else if (!v[i].early) p.pkt.ta_prior_compute = p.pkt.frag_prior_compute = 1; else p.pkt.ta_prior_render = p.pkt.frag_prior_render = 1;
         if (v[i].q2) kick(&q);
         raw_push_render(v[i].q2 ? &q2 : &q, &p); if (v[i].q2 && !v[i].early) kick_after(&q2, 0); else kick(v[i].q2 ? &q2 : &q);
         finish(); trace_read();
         struct count *n = &c[g][i]; const uint64_t before = n->bad[UNKNOWN]; uint32_t tiles = 0; const uint32_t *got = g == 0 ? undo(plain, out.cpu, words) : g == 1 ? vo.cpu : io_.cpu;
         if (g < 2) look(n, UNKNOWN, got, g ? VERTICES : words, 0, 1 + k, &tiles, g ? 0 : size, 32);
         else { n->rounds[UNKNOWN]++; if (!drawn(got, 3 * (1 + k), 77)) { n->bad[UNKNOWN]++; if (drawn(got, 3 * (1 + old), 77)) n->stale++; else n->strange++; } }
         const bool bad = n->bad[UNKNOWN] != before;
         if (bad && !cycle && v[i].tail == bw.strong_memory && (image ? v[i].fence : v[i].role == VARIANT) && !v[i].q2) SURPRISE("R6: %s, word 0 is %x, expected %x", kind[g], got[0], 1 + k);
         if (bad && v[i].role != CONTROL) failure(image ? "R6 image store" : "R6", kind[g], size, cycle, UNKNOWN, tiles, got, g == 0 ? words : g == 1 ? VERTICES : 64, g == 2 ? 77 : 1 + k);
      }
      const char *names[N(v)]; enum role roles[N(v)]; for (uint32_t i = 0; i < N(v); i++) names[i] = v[i].name, roles[i] = v[i].role;
      for (uint32_t g = 0; g < KINDS; g++) { char setup[128]; snprintf(setup, sizeof(setup), "\"size\":%u,\"read_as\":\"%s\",\"store\":\"%s\"", size, kind[g], image ? "image" : s ? "coherent" : "plain"); report(image ? "R6 image store" : "R6", setup, names, roles, c[g], N(v)); }
   }
}

static struct built idle;
static void
idle_build(void) { struct raw_mem m = raw_alloc(&r, 4096, RAW_DATA); struct pass p = pass(32, m.va, 4); build_pass(&r, &p, &idle); }
/* Lasts at least us_ by the GPU's own stamps, at most about twice that. The first version went by the CPU's clock, and one late wake-up made it take far too short a program. */
static uint32_t turns_; /* how often the program goes round its loop */
static struct program
computes_for(uint64_t va, uint32_t words, double us_, double *lasts)
{
   volatile uint64_t *const at = (uint64_t *)ts.cpu;
   for (uint32_t n = 1;; n *= 2) {
      const struct program work = put(0, va, 1, n); double best = 1e9, wall = 0; /* the shortest of five: a GPU that has to wake up looks slow */
      for (int i = 0; i < 5; i++) { memset(ts.cpu, 0, 128); need_n = 0; struct job j = begin(); launch(&j, &work, words, 1); compute_stamp = ts.va + 64; send(&j, 1, 1); compute_stamp = 0; const double t0 = raw_now(); kick(&q); finish(); wall = raw_now() - t0; const double t = us(at[8], at[9]); if (t < best) best = t; }
      need_n = 0; if (best >= us_ || wall > 0.05 || n > 1 << 18) { *lasts = best; turns_ = n; return work; }
   }
}

/* ---- R6halves: does the fragment half of a render wait for its own tiling half? ---- */
enum { CLEAR = 0xdead, BLANK = 0xbeef }; /* no value of R6halves reaches these: 0xdead is what pass() clears to, BLANK was there before the render */
struct sorted { uint64_t old, clear, blank, other, tiles_old, tiles_part; };
static bool
sort_words(struct sorted *c, const uint32_t *got, uint32_t n, uint32_t size, uint32_t now, uint32_t old) /* size: pixels p ^ value, in tiles of 32. 0: the value alone. Was anything wrong? */
{
   uint32_t bad = 0, in[64] = {0}, stale[64] = {0};
   for (uint32_t i = 0; i < n; i++) {
      const uint32_t p = size ? i : 0; if (got[i] == (now ^ p)) continue;
      const uint32_t t = size ? i / size / 32 * (size / 32) + i % size / 32 : 0; bad++; in[t]++;
      if (got[i] == (old ^ p)) c->old++, stale[t]++; else if (got[i] == CLEAR) c->clear++; else if (got[i] == BLANK) c->blank++; else c->other++;
   }
   if (size) for (uint32_t t = 0; t < size * size / 1024; t++) { c->tiles_old += stale[t] == 1024; c->tiles_part += in[t] && stale[t] != 1024; }
   return bad;
}
static int
r6_halves(double seconds, uint32_t size)
{
   /* Compute works for a while and then writes; a render behind it, on the same queue, reads. Which of its halves waits for compute differs by case. If only the tiling half waits, nothing but the wait for its
    * own tiling half keeps a fragment half back. The kernel's event says what the program asked for, not what it sent. That is why vertex shaders read, too: they must go wrong if only the fragment half waits.
    * If they don't, the kernel gave that wait to the tiling half, and this run says nothing about the fragments. The M5's kernel does so while the other render pair is busy, so the render that fills the caches
    * is over before the round starts. A round counts only if the kernel handed the render over in the first half of the time that compute lasts at least: later the CPU may have done the waiting. */
   if (size > 128) DIE("at most 128 pixels: larger ones use the values that mean clear and blank"); if (!traced) DIE("R6halves needs the kernel's events on file descriptor 3");
   enum { TILING = 1, FRAGMENTS, BOTH, PIXELS = 0, VERTEX, KINDS, CASES = 4 }; static const char *const kind[KINDS] = {"texture in a fragment shader", "buffer in a vertex shader"}, *const names[CASES] = {"both halves wait", "only the tiling half waits", "only the fragment half waits", "no wait"};
   static const uint32_t waits[CASES] = {BOTH, TILING, FRAGMENTS, 0}; static const enum role roles[KINDS][CASES] = {{REFERENCE, VARIANT, VARIANT, CONTROL}, {REFERENCE, VARIANT, CONTROL, CONTROL}};
   const uint32_t M = enc_barrier_words(&r).strong_memory, words = size * size, many[KINDS] = {words, SLOTS}, reads[KINDS] = {words, VERTICES}; uint32_t last[KINDS] = {0};
   struct raw_mem a = raw_alloc(&r, words * 4, RAW_DATA), vb = raw_alloc(&r, SLOTS * 4, RAW_DATA), out[KINDS] = {raw_alloc(&r, words * 4, RAW_READBACK), raw_alloc(&r, VERTICES * 4, RAW_READBACK)}, junk = raw_alloc(&r, VERTICES * 4, RAW_DATA), xb = raw_alloc(&r, 4096, RAW_DATA), xw = raw_alloc(&r, 4096, RAW_DATA);
   const struct target t = pass(size, a.va, 4).target; struct built *const B[KINDS] = {reader(size, out[0].va, &t, 0, 0, 0), vget(xb.va, vb.va, out[1].va, 0)}, *const W[KINDS] = {reader(size, junk.va, &t, 0, 0, 0), vget(xw.va, vb.va, junk.va, 0)};
   struct program write[KINDS][VALUES]; double lasts[KINDS]; idle_build(); settle(&idle); fill(&a, words); fill(&vb, SLOTS); const uint64_t to[KINDS] = {a.va, vb.va};
   for (int g = 0; g < KINDS; g++) { computes_for(junk.va, many[g], 400, &lasts[g]); for (uint32_t i = 0; i < VALUES; i++) write[g][i] = put(0, to[g], 1 + i, turns_); }
   struct count c[KINDS][CASES] = {0}; struct { struct sorted s; uint64_t rounds_old, rounds_holes, late, wrong_late, unseen, wrong_unseen, not_asked; double gap; } m[KINDS][CASES] = {0}; const char *stopped = "no";
   for (const double stop = raw_now() + seconds; raw_now() < stop && *stopped == 'n';) for (int g = 0; g < KINDS && *stopped == 'n'; g++) for (int i = 0; i < CASES && *stopped == 'n'; i++) {
      doing = names[i]; const uint32_t w = waits[i], old = last[g]; uint32_t k = rnd(VALUES - 1); k += k >= old; last[g] = k; need_n = 0;
      push(&q, W[g], 1, 1, -1); kick(&q); finish(); trace_read(); for (uint32_t o = 0; o < reads[g]; o++) ((uint32_t *)out[g].cpu)[o] = BLANK;
      struct job j = begin(); launch(&j, &write[g][k], many[g], 1); send_with(&j, 1, 1, M); struct raw_render p = B[g]->packet; p.pkt.ta_prior_compute = w & TILING ? 1 : 0; p.pkt.frag_prior_compute = w & FRAGMENTS ? 1 : 0; raw_push_render(&q, &p); kick(&q); finish(); trace_read();
      const struct handed_over *from = NULL, *then = NULL; for (uint32_t e = 0; e < gave_n; e++) if (gave[e].compute) from = &gave[e]; else then = &gave[e];
      struct sorted s = {0}; const bool bad = sort_words(&s, out[g].cpu, reads[g], g ? 0 : size, 1 + k, 1 + old); __typeof__(&m[0][0]) x = &m[g][i];
      if (gave_n != 2 || !from || !then) { x->unseen++; x->wrong_unseen += bad; }
      else if (then->us < from->us || then->us - from->us > lasts[g] / 2) { x->late++; x->wrong_late += bad; }
      else {
         struct count *n = &c[g][i]; n->rounds[UNKNOWN]++; n->bad[UNKNOWN] += bad; n->stale += s.old; n->strange += s.clear + s.blank + s.other; n->tiles += s.tiles_old + s.tiles_part; x->rounds_old += s.old != 0; x->rounds_holes += s.clear || s.blank;
         for (uint32_t e = 0; e < sizeof(s) / 8; e++) ((uint64_t *)&x->s)[e] += ((uint64_t *)&s)[e];
         x->not_asked += then->ta != (w & TILING ? 2 : 0) || then->frag != (w & FRAGMENTS ? 2 : 0); if (then->us - from->us > x->gap) x->gap = then->us - from->us;
      }
      /* Fragments in front of their own tiling half read a list that is not finished. Once is enough, whatever the round counts for. */
      if (g == PIXELS && (s.clear || s.blank)) stopped = "holes"; else if (g == PIXELS && w & TILING && bad) stopped = "old pixels though the tiling half waits";
      if (*stopped != 'n') failure("R6 halves", names[i], size, c[g][i].rounds[UNKNOWN], UNKNOWN, s.tiles_old + s.tiles_part, undo(junk.cpu, out[g].cpu, words), words, 1 + k);
      settle(&idle);
   }
   static char more[CASES][640]; struct utsname u; uname(&u); char built[32] = "unknown", month[4]; unsigned day, year; static const char *const months = "JanFebMarAprMayJunJulAugSepOctNovDec"; const char *d = u.version, *in; /* "... Mon Dec 21 17:22:36 UTC 2026": which source belongs to these rows */
   for (; *d; d++) if (sscanf(d, " %3[A-Za-z] %u %*u:%*u:%*u %*s %u", month, &day, &year) == 3 && (in = strstr(months, month))) { snprintf(built, sizeof(built), "%u-%02u-%02u", year, (unsigned)(in - months) / 3 + 1, day); break; }
   for (int g = 0; g < KINDS; g++) {
      for (int i = 0; i < CASES; i++) { const __typeof__(&m[0][0]) x = &m[g][i]; snprintf(more[i], sizeof(more[i]), "\"asked_tiling_waits\":%s,\"asked_fragments_wait\":%s,\"rounds_kernel_saw_other_waits\":%llu,\"longest_us_to_hand_over\":%.0f,\"rounds_handed_over_late\":%llu,\"wrong_handed_over_late\":%llu,\"rounds_not_seen\":%llu,\"wrong_not_seen\":%llu,"
         "\"rounds_with_old\":%llu,\"rounds_with_holes\":%llu,\"old_words\":%llu,\"clear_words\":%llu,\"blank_words\":%llu,\"other_words\":%llu,\"tiles_all_old\":%llu,\"tiles_partly_wrong\":%llu,", waits[i] & TILING ? "true" : "false", waits[i] & FRAGMENTS ? "true" : "false", L(x->not_asked), x->gap, L(x->late), L(x->wrong_late), L(x->unseen), L(x->wrong_unseen),
         L(x->rounds_old), L(x->rounds_holes), L(x->s.old), L(x->s.clear), L(x->s.blank), L(x->s.other), L(x->s.tiles_old), L(x->s.tiles_part)); }
      char setup[256]; snprintf(setup, sizeof(setup), "\"kernel_built\":\"%s\",\"size\":%u,\"read_as\":\"%s\",\"compute_us\":%.0f,\"stopped\":\"%s\"", built, size, kind[g], lasts[g], stopped); per_case = more; report("R6 halves", setup, names, roles[g], c[g], CASES); per_case = NULL;
   }
   return *stopped == 'n' ? 0 : 3;
}

/* ---- R6more: the readers that R6 lacks, and image stores, behind no word, weak and strong. ---- */
static uint64_t vertex_loader; static void note_loader(struct render_program *g) { if (g->stage == STAGE_VERTEX) vertex_loader = r.code_next; } /* where the next loader will be */
static struct built *
indexed(uint64_t target, uint64_t from, uint64_t indices, uint32_t count, uint64_t to) /* rl_vget with 32-bit indices: the vertex id is the index. The draw word gets the bits "indices, their size in words less one" */
{
   struct built *b = vget(target, from, to, 0); uint8_t *const c = b->stream.cmd.cpu; uint32_t at = 0, w[8], n = 0; const uint32_t head = r.info.hal_generation >= 300 ? 0x69c40600 : r.agx3 ? 0x61c40600 : 0x61c00600;
   for (uint32_t i = 0; i < b->stream.cmd.len; i += 4) if (!memcmp(c + i, &head, 4)) at = i; if (!at) DIE("no draw in the stream");
   w[n++] = (head & ~0x01ff0000u) | 0x01f40000 | (uint32_t)(indices >> 32 & 0xff); w[n++] = (uint32_t)indices; w[n++] = count; w[n++] = 1; w[n++] = 0; if (r.info.hal_generation >= 300) w[n++] = 7; w[n++] = r.agx3 ? count - 1 : count; if (r.agx3) w[n++] = indices >> 40;
   const uint32_t was = r.info.hal_generation >= 300 ? 20 : 16; memmove(c + at + n * 4, c + at + was, b->stream.cmd.len - at - was); memcpy(c + at, w, n * 4); b->stream.cmd.len += n * 4 - was; return b;
}
static struct built *
uniforms(uint64_t target, uint64_t data, uint64_t to, uint64_t factor) /* M1: rl_vget whose uniform u4, the factor, is fetched from `factor` when the shader starts. The loader is that of enc_render_agx2.c with three ranges instead of one */
{
   struct built *b = calloc(1, sizeof(*b)); struct pass p = pass(32, target, 4); p.program = note_loader; p.layers[p.layer_count++] = (struct layer){.vertex = "rl_vget", .vertex_uniform_count = 6, .vertices = VERTICES, .vertex_uniforms = {data, data >> 32, to, to >> 32, 1, SLOTS - 1}}; build_pass(&r, &p, b);
   const uint32_t old = (uint32_t)(vertex_loader - r.code_base); const struct shader *const s = pass_shader(&r, "rl_vget"); struct raw_mem u = raw_alloc(&r, 64, RAW_DATA), m = raw_alloc(&r, 128 + s->size + 16, RAW_CODE); uint8_t *c = m.cpu; memcpy(u.cpu, (uint32_t[]){data, data >> 32, to, to >> 32, 0, SLOTS - 1}, 24);
#define PUT(value, bytes) do { const uint64_t v_ = (value); memcpy(c, &v_, bytes); c += bytes; } while (0)
#define RANGE(first, words, va) PUT(0x1d | (uint64_t)(first) * 2 << 8 | (uint64_t)(words) * 2 << 20 | (uint64_t)(va) >> 2 << 26, 8)
   RANGE(0, 4, u.va); RANGE(4, 1, factor); RANGE(5, 1, u.va + 20); PUT(0x4d | 0x24 << 10, 4); PUT(0x0d | 3 << 10 | (m.va + 128 - r.code_base) << 16, 6); PUT(0x8d | (((s->regs_16 < 14 ? 14 : s->regs_16) + 7) / 8 & 31) << 8 | 1 << 24, 4); PUT(0x88, 2);
#undef RANGE
#undef PUT
   memcpy((uint8_t *)m.cpu + 128, s->code, s->size); for (int i = 0; i < 8; i++) memcpy((uint8_t *)m.cpu + 128 + s->size + i * 2, &(uint16_t){0x0008}, 2);
   uint32_t hits = 0; for (uint32_t i = 0; i < b->stream.cmd.len; i += 4) { uint32_t w; memcpy(&w, b->stream.cmd.cpu + i, 4); if ((w & ~63u) == old) { w = (uint32_t)(m.va - r.code_base) | (w & 63); memcpy(b->stream.cmd.cpu + i, &w, 4); hits++; } } if (hits != 1) DIE("%u places name the vertex loader", hits); return b;
}
static void
r6_more(double seconds, uint32_t size, const char *which) /* which: "" everything, "buffer" stores by address without the index buffer, "image" image stores, "index" the index buffer */
{
   /* W reads the old words, compute writes, B reads; each waits for the one before it on the GPU, both halves. So wrong words are never a matter of order. Two controls for visibility: a second address, and (not after the M4) the same address
    * and a reader whose stream lacks the word that empties the shader cores' caches. */
   const struct barrier_words bw = enc_barrier_words(&r); enum { TEX, LOAD, FBUF, VBUF, INDEX, UNIFORM, KINDS }; enum { BUFFER, IMAGE, WRITERS }; enum { IDS = 16384, DRAWN = IDS / 3 * 3 }; const bool late = r.info.hal_generation >= 300;
   static const char *const kind[KINDS] = {"texture in a fragment shader", "tile load", "buffer in a fragment shader", "buffer in a vertex shader", "index buffer", "uniforms"}, *const by[WRITERS] = {"address", "image"};
   const struct { const char *name; enum role role; uint32_t weight, tail; bool alias, bare; } v[] = {
      {"no word", VARIANT, 1, 0}, {"weak", VARIANT, 3, bw.weak}, {"strong", VARIANT, 1, bw.strong}, {"memory", VARIANT, 1, bw.strong_memory}, {"second address, no word", CONTROL, 1, 0, true}, {"second address, memory", REFERENCE, 1, bw.strong_memory, true},
      {"the reader lacks the cache word, no word", CONTROL, 1, 0, false, true}, {"the reader lacks the cache word, weak", REFERENCE, 1, bw.weak, false, true}, {"the reader lacks the cache word, strong", REFERENCE, 1, bw.strong, false, true}, {"the reader lacks the cache word, memory", REFERENCE, 1, bw.strong_memory, false, true}};
   const uint32_t words = size * size, outs = (VALUES + 1) * IDS; if (words < SLOTS / 2) DIE("at least 128"); const bool on[WRITERS] = {strcmp(which, "image"), !*which || !strcmp(which, "image")};
#define ON(w, g) (on[w] && ((g) != UNIFORM || r.info.hal_generation == 100) && (w == IMAGE ? (g) <= FBUF : !*which || ((g) == INDEX) == !strcmp(which, "index")))
   struct raw_mem m[KINDS][2], out[KINDS], junk = raw_alloc(&r, outs * 4, RAW_DATA), ones = raw_alloc(&r, SLOTS * 4, RAW_DATA), zeros = raw_alloc(&r, SLOTS * 4, RAW_DATA), xb = raw_alloc(&r, 4096, RAW_DATA), xw = raw_alloc(&r, 4096, RAW_DATA);
   const uint32_t many[KINDS] = {words, words, words, SLOTS, IDS, 64}, reads[KINDS] = {words, words, words, VERTICES, DRAWN, VERTICES}; static struct built *B[KINDS][2][2], *W[KINDS][2]; static struct program write[WRITERS][KINDS][VALUES]; uint32_t last[KINDS] = {0};
   for (uint32_t j = 0; j < SLOTS; j++) ((uint32_t *)ones.cpu)[j] = 77 ^ j, ((uint32_t *)zeros.cpu)[j] = 0;
   for (int g = 0; g < KINDS; g++) {
      if (!ON(BUFFER, g) && !ON(IMAGE, g)) continue;
      m[g][0] = raw_alloc(&r, many[g] * 4, RAW_DATA); m[g][1] = raw_alias(&r, &m[g][0], 0); out[g] = raw_alloc(&r, (g == INDEX ? outs : reads[g]) * 4, RAW_READBACK); for (uint32_t i = 0; i < many[g]; i++) ((uint32_t *)m[g][0].cpu)[i] = i ^ (g == INDEX ? IDS : 1); /* as value 0 below */
      for (int i = 0; i < 2; i++) for (int w = 0; w < (late ? 2 : 3); w++) { /* w: 1 the one that reads first, 2 without the cache word */
         const uint64_t from = m[g][i].va, to = w == 1 ? junk.va : out[g].va, x = w == 1 ? xw.va : xb.va; const struct target t = pass(size, from, 4).target; struct built *b;
         if (g == TEX) b = reader(size, to, &t, 0, 0, 0); else if (g == LOAD) b = loader(size, to, &t, 0); else if (g == VBUF) b = vget(x, from, to, 0); else if (g == INDEX) b = indexed(x, ones.va, from, DRAWN, to); else if (g == UNIFORM) b = uniforms(x, zeros.va, to, from);
         else { struct pass p = pass(size, to, 4); p.layers[p.layer_count++] = (struct layer){.grid = whole, .fragment = "rl_fget", .color = {0, 0, from, from >> 32}, .width = size}; b = calloc(1, sizeof(*b)); build_pass(&r, &p, b); }
         if (w == 2) { struct stream *const c = &b->stream.cmd; if (r.agx3) *(uint32_t *)c->cpu &= ~8u; else memmove(c->cpu, (uint32_t *)c->cpu + 1, c->len - 4); }
         if (w == 1) W[g][i] = b; else B[g][i][w == 2] = b; }
      for (uint32_t i = 0; i < VALUES; i++) { const uint32_t n = 1 + rnd(32); if (ON(BUFFER, g)) write[BUFFER][g][i] = put(0, m[g][0].va, g == INDEX ? (1 + i) * IDS : 1 + i, n); if (ON(IMAGE, g)) write[IMAGE][g][i] = store_image(false, size, m[g][0].va, 1 + i, n); }
   }
   static struct count c[WRITERS][KINDS][N(v)]; uint64_t cycle = 0;
   for (const double stop = raw_now() + seconds; raw_now() < stop; cycle++) for (int w = 0; w < WRITERS; w++) for (int g = 0; g < KINDS; g++) for (uint32_t i = 0; i < N(v) && ON(w, g); i++) for (uint32_t t = 0; t < v[i].weight; t++) {
      if (v[i].bare && late) continue; /* a render without the cache word has hung a chip after the M4 */
      doing = kind[g]; uint32_t k = rnd(VALUES - 1); k += k >= last[g]; const uint32_t old = last[g]; last[g] = k; need_n = 0; uint32_t *const got = out[g].cpu; memset(got, 0, out[g].size);
      push(&q, W[g][v[i].alias], 1, 1, -1); struct job j = begin(); launch(&j, &write[w][g][k], w == IMAGE ? size : many[g], w == IMAGE ? size : 1); send_with(&j, 1, 1, v[i].tail);
      struct raw_render p = B[g][v[i].alias][v[i].bare]->packet; p.pkt.ta_prior_compute = p.pkt.frag_prior_compute = 1; /* and compute waited for W. With a wait for W here, too, the M1's second address was right in 9 rounds of 10 */ raw_push_render(&q, &p); kick(&q); finish(); trace_read();
      uint32_t stale = 0, strange = 0;
      for (uint32_t o = 0; o < reads[g]; o++) {
         if (g == INDEX) { if (got[(1 + k) * IDS + o] != 77) { if (got[(1 + old) * IDS + o] == 77) stale++; else strange++; } continue; }
#define SEEN(value) (g <= LOAD ? o ^ (1 + (value)) : g == UNIFORM ? o * (1 + (value)) & (SLOTS - 1) : 1 + (value))
         if (got[o] != SEEN(k)) { if (got[o] == SEEN(old)) stale++; else strange++; }
#undef SEEN
      }
      struct count *const n = &c[w][g][i]; const bool bad = stale || strange; n->rounds[UNKNOWN]++; n->bad[UNKNOWN] += bad; n->stale += stale; n->strange += strange;
      if (bad && !cycle && v[i].tail == bw.strong_memory && v[i].role == VARIANT) SURPRISE("R6more: %s, %u old and %u strange words", kind[g], stale, strange);
   }
   const char *names[N(v)]; enum role roles[N(v)]; for (uint32_t i = 0; i < N(v); i++) names[i] = v[i].name, roles[i] = v[i].role;
   for (int w = 0; w < WRITERS; w++) for (int g = 0; g < KINDS; g++) if (ON(w, g)) { char setup[128]; snprintf(setup, sizeof(setup), "\"size\":%u,\"read_as\":\"%s\",\"store\":\"%s\"", size, kind[g], by[w]); report("R6 more", setup, names, roles, c[w][g], N(v)); }
#undef ON
}

/* ---- what a producer left in memory, and what each kind of reader makes of it ---- */
struct content { bool mixed; uint32_t v; }; /* word p is v, or v ^ p */
enum how { DIRECT, PERMUTED /* get and rl_vget: word p ^ p, p = o * FACTOR */, MIRRORED };
static uint32_t
seen_as(struct content c, uint32_t words, enum how how, uint32_t o)
{
   const uint32_t p = how == PERMUTED ? o * FACTOR & (words - 1) : how == MIRRORED ? o ^ (words - 1) : o; return (c.mixed ? c.v ^ p : c.v) ^ (how == PERMUTED ? p : 0);
}
static bool
judge(struct count *c, int where, const uint32_t *got, uint32_t n, uint32_t words, enum how how, uint32_t base, struct content now, struct content old) /* counts one round; was it wrong? */
{
   uint32_t stale = 0, strange = 0; for (uint32_t o = 0; o < n; o++) if (got[o] != base + seen_as(now, words, how, o)) { if (got[o] == base + seen_as(old, words, how, o)) stale++; else strange++; }
   const bool bad = stale || strange; if (swapped) { c->swapped++; c->wrong_swapped += bad; return false; }
   c->rounds[where]++; c->bad[where] += bad; c->stale += stale; c->strange += strange; return bad;
}

/* ---- R2: tiler memory runs out ---- */
enum { UNTOUCHED = 0x5a5a5a5a, SLOW_MS = 100 }; /* no pass may tile longer than this */
static struct raw_mem side; static struct target side_t; /* where partial renders keep their tiles; the CPU clears it before every round */
static void side_clear(void) { memset(side.cpu, 0x5a, side.size); __atomic_thread_fence(__ATOMIC_SEQ_CST); }
static bool side_used(void) { const uint32_t *p = side.cpu; for (uint32_t i = 0; i < side.size / 4; i++) if (p[i] != UNTOUCHED) return true; return false; }
static void
reopen(struct raw_queue *x) /* a new queue starts with little tiler memory; the kernel gives a busy one more */
{
   struct drm_aurora_queue_destroy d = {.queue_id = x->id}; munmap(x->ring, x->bytes); munmap((void *)x->progress, RAW_PAGE);
   if (io(DRM_IOCTL_AURORA_QUEUE_DESTROY, &d)) DIE("QUEUE_DESTROY: %s", strerror(errno));
   struct drm_syncobj_destroy s = {.handle = x->syncobj}; io(DRM_IOCTL_SYNCOBJ_DESTROY, &s); raw_queue_open(&r, x); ctx_n = 0;
}
static struct grid slivers(uint32_t size) { return (struct grid){32768, 8, 0, 0, 0, size / 128.f, size, 2}; } /* as wide as the target: one triangle costs memory in every tile of its row */
static struct built *
flood(uint32_t size, uint64_t va, const struct target *from, uint32_t base, uint32_t flip, uint32_t draws) /* reader(), in front of draws * 32768 triangles that show the same picture */
{
   struct built *b = calloc(1, sizeof(*b)); struct pass p = pass(size, va, 4); p.partial_to = side.va ? &side_t : NULL; p.layers[p.layer_count++] = (struct layer){.grid = whole, .fragment = "rl_tex", .color = {base, flip, flip}, .texture = from};
   if (draws) p.layers[p.layer_count++] = (struct layer){.grid = slivers(size), .fragment = "rl_tex", .color = {base, flip, flip}, .texture = from, .repeat = draws};
   build_pass(&r, &p, b); return b;
}
static struct built *
slow(uint32_t size, uint64_t va, uint32_t value, uint32_t spins, uint32_t draws) /* value everywhere, every pixel spins; draws: after so many triangles */
{
   struct built *b = calloc(1, sizeof(*b)); struct pass p = pass(size, va, 4); p.partial_to = side.va ? &side_t : NULL;
   if (draws) p.layers[p.layer_count++] = (struct layer){.grid = slivers(size), .color = {value, value, value, value}, .repeat = draws};
   p.layers[p.layer_count++] = (struct layer){.grid = whole, .fragment = "rl_slow", .color = {value, spins}}; build_pass(&r, &p, b); return b;
}
static void settle_new(void) { reopen(&q); reopen(&q2); settle(&idle); settle(&idle); }
static double lasted(const struct times *t, int half) { return us(t->t[half * 2], t->t[half * 2 + 1]); }

/* The smallest number of draws that runs out of tiler memory on a new queue. 0: none within the limits. Doubling, and then
 * one step of four: a kernel that grows its heap to two or three times the last need keeps ahead of doubling.
 * hard_limit: cap draws strictly at limit (used by safe gated mode); deadline: stop probing if wall clock passes it. */
static uint32_t
enough(uint32_t size, uint32_t limit, const struct raw_mem *a, const struct raw_mem *out, double *tiling, bool tell_all, bool hard_limit, double deadline)
{
   const uint32_t words = size * size; const struct target from = pass(size, a->va, 4).target; struct built *A = slow(size, a->va, 5, 1, 0);
   const uint32_t cap = hard_limit ? limit : 4 * limit;
   for (uint32_t draws = 1, step; draws <= cap && raw_now() < deadline; draws *= step) {
      step = draws < limit ? 2 : 4; double shading = 0;
      struct built *B = flood(size, out->va, &from, 0x100, 0, draws); settle_new(); bool first = false;
      for (uint32_t i = 0; i < (tell_all ? 4 : 1); i++) { /* again on the same queue: does the kernel's growth end it? */
         side_clear(); memset(out->cpu, 0, words * 4); push(&q, A, 1, 1, 0); push(&q, B, 1, 1, 2); kick(&q); finish(); trace_read(); const struct times t = stamp(2); const bool ran_out = side_used(); uint32_t bad = 0, kept = 0;
         for (uint32_t o = 0; o < words; o++) { bad += ((uint32_t *)out->cpu)[o] != 0x105; kept += ((uint32_t *)side.cpu)[o] != UNTOUCHED; }
         if (tell_all) { printf("{\"driver\":\"none\",\"kernel\":\"%s\",\"gpu\":\"G%u%c\",\"test\":\"R2 probe\",\"size\":%u,\"triangle_shape\":\"sliver\",\"triangles\":%llu,\"run_on_new_queue\":%u,\"tiler_memory_ran_out\":%s,\"pixels_kept_by_partial_renders\":%u,\"wrong_pixels\":%u,\"tiling_us\":%.1f,\"fragment_us\":%.1f,\"fragment_started_before_tiling_ended_us\":%.1f}\n",
                                kernel, r.info.gpu_generation, r.info.gpu_variant, size, L(draws) * 32768, i, ran_out ? "true" : "false", kept, bad, lasted(&t, 0), lasted(&t, 1), us(t.t[2], t.t[1])); fflush(stdout); }
         if (!ON_PAPER && bad) DIE("the programs are wrong: %u pixels after %u draws, %s", bad, draws, ran_out ? "tiler memory ran out" : "tiler memory was enough");
         *tiling = lasted(&t, 0); shading = lasted(&t, 1); if (!i) first = ran_out;
      }
      if (first) return draws;
      if (*tiling * step > SLOW_MS * 1000 || shading * step > SLOW_MS * 10000) break;
   }
   return 0;
}
static uint32_t between(double lo, double hi, double want) { const double each = (hi - lo) / 900, n = each > 0 ? 100 + (want - lo) / each : 100; return n < 1 ? 1 : n > 60000 ? 60000 : n; } /* spins for a time, from the times of 100 and 1000 */

static void
overflow(double seconds, uint32_t size, uint32_t limit, bool safe_mode)
{
   enum { RENDER, COMPUTE, FLOOD, SMALL, GROUPS }; enum { N2 = 4, KEEP = 4 };
   static const char *const group[GROUPS] = {"a render, then a render that overflows", "compute, then a render that overflows", "a render that overflows, then a small render", "compute, then a small render"};
   static const struct { const char *name; enum role role; uint32_t wait_ta, wait_frag; bool q2; } v[N2] = {
      {"no wait", CONTROL, 0, 0}, {"fragment waits", VARIANT, 0, 1}, {"tiling waits", REFERENCE, 1, 1}, {"on another queue, no wait", CONTROL, 0, 0, true}};
   const uint32_t words = size * size; struct raw_mem a = raw_alloc(&r, words * 4, RAW_DATA), out = raw_alloc(&r, words * 4, RAW_READBACK); const struct target from = pass(size, a.va, 4).target; const uint32_t rich = enc_barrier_words(&r).strong_memory;
   const double probe_budget = seconds > 0 && seconds < 10 ? seconds : 10;
   double tiling = 0; uint32_t draws = enough(size, limit, &a, &out, &tiling, false, safe_mode, raw_now() + probe_budget);
   if (!draws) {
      printf("{\"driver\":\"none\",\"kernel\":\"%s\",\"gpu\":\"G%u%c\",\"test\":\"R2\",\"size\":%u,\"tiler_memory_ran_out\":false,\"draw_limit\":%u,\"result\":\"no overflow within safety limits\"}\n",
             kernel, r.info.gpu_generation, r.info.gpu_variant, size, limit);
      fflush(stdout);
      raw_refuse(&r, "tiler-memory overflow within conservative safety limits");
   }
   static struct count c[2][GROUPS][N2]; memset(c, 0, sizeof(c)); struct built *B[2] = {0}, *P[KEEP], *F[KEEP]; struct program C[KEEP]; struct built *S = reader(size, out.va, &from, 0x100, 0, 0); struct content old = {false, 5};
   bool again = true; uint32_t fresh = 0, last = 0; uint64_t cycle = 0, grown = 0, renewed = 0;
   for (const double stop = raw_now() + seconds; raw_now() < stop; cycle++) for (uint32_t g = 0; g < GROUPS && raw_now() < stop; g++) for (uint32_t i = 0; i < N2 && raw_now() < stop; i++) {
      if (again) { /* the producers must outlast B's tiling, or an early partial render has nothing to read too early */
         again = false; const double want = tiling * 1.2 + 300; double t[2][2]; for (int s = 0; s < 2; s++) {
            struct built *x = slow(size, a.va, 5, s ? 1000 : 100, 0); struct program y = put(0, a.va, 1, s ? 1000 : 100);
            for (int n = 0; n < 3; n++) { push(&q, x, 1, 1, 0); kick(&q); finish(); trace_read(); const struct times m = stamp(0); t[0][s] = lasted(&m, 1); }
            for (int n = 0; n < 3; n++) { need_n = 0; struct job j = begin(); launch(&j, &y, words, 1); enc_barrier(&r, &j.s, rich); enc_end(&r, &j.s); cs_used += j.s.len;
               raw_push(&q, &(struct raw_compute){.stream = j.s.va, .stream_end = j.s.va + j.s.len, .prior_render = 1, .prior_compute = 1, .programs = &need[j.first], .program_count = need_n - j.first, .start_va = ts.va, .end_va = ts.va + 8});
               kick(&q); finish(); trace_read(); const struct times m = stamp(0); t[1][s] = lasted(&m, 0); }
         }
         old = (struct content){true, 1}; for (int x = 0; x < 2; x++) B[x] = flood(size, out.va, &from, 0x100, x ? size - 1 : 0, draws);
         for (uint32_t k = 0; k < KEEP; k++) { const double w = want * (0.8 + 0.1 * rnd(8)); P[k] = slow(size, a.va, 1 + k, between(t[0][0], t[0][1], w), 0); F[k] = slow(size, a.va, 1 + k, between(t[0][0], t[0][1], 300 + rnd(500)), draws); C[k] = put(0, a.va, 1 + k, between(t[1][0], t[1][1], w)); }
         settle_new(); fresh = 0;
      }
      doing = v[i].name; uint32_t k = rnd(KEEP - 1); k += k >= last; last = k; const bool tm = cycle & 1, compute = g == COMPUTE || g == SMALL, over = g != SMALL; const uint32_t m = g == RENDER ? rnd(2) : 0; const struct content now = {compute, 1 + k}; struct raw_queue *to = v[i].q2 ? &q2 : &q;
      need_n = 0; side_clear();
      if (compute) { struct job j = begin(); launch(&j, &C[k], words, 1); compute_stamp = tm ? ts.va : 0; send_with(&j, 0, 0, rich); compute_stamp = 0; } else push(&q, (g == FLOOD ? F : P)[k], 0, 0, tm ? 0 : -1);
      kick(&q); struct raw_render p = (g < FLOOD ? B[m] : S)->packet; if (compute) p.pkt.ta_prior_compute = v[i].wait_ta, p.pkt.frag_prior_compute = v[i].wait_frag; else p.pkt.ta_prior_render = v[i].wait_ta, p.pkt.frag_prior_render = v[i].wait_frag;
      if (tm) { const uint64_t t = ts.va + 64; p.times = (struct drm_aurora_sub_timestamps){.ta_start_va = t, .ta_end_va = t + 8, .frag_start_va = t + 16, .frag_end_va = t + 24}; }
      raw_push_render(to, &p); kick(to); finish(); trace_read();
      const bool ran_out = side_used(); const int where = qid_n != (compute ? 1 : 2) ? UNKNOWN : compute || qids[0] == qids[1] ? SAME : OTHER; struct count *n = &c[ran_out][g][i];
      bool bad = judge(n, where, out.cpu, words, words, m ? MIRRORED : DIRECT, 0x100, now, old); n->overflowed += ran_out;
      if (ran_out && g < FLOOD && !swapped) { /* later triangles repaint the final picture; only the side image shows what the partial render read */
         const uint32_t *s = side.cpu; bool early = false; for (uint32_t o = 0; o < words && !early; o++) early = s[o] == 0x100 + seen_as(old, words, m ? MIRRORED : DIRECT, o);
         n->partial_old += early; n->bad[where] += early && !bad; bad |= early;
      }
      if (tm) { struct times x = stamp(0); const struct times y = stamp(2); if (compute) x.t[3] = x.t[1]; timed(n, &x, &y); } n->bad_timed += tm && bad;
      if (bad && v[i].role != CONTROL) { static uint32_t shown; if (shown++ < 10) fprintf(stderr, "wrong: %s, %s, tiler memory %s\n", group[g], v[i].name, ran_out ? "ran out" : "was enough"); }
      old = now; settle(&idle); fresh++;
      if (over && !ran_out) { if (fresh <= 1) { if (draws * 2 <= limit && tiling < SLOW_MS * 500) { draws *= 2; tiling *= 2; again = true; grown++; } } settle_new(); renewed++; fresh = 0; }
   }
   const char *names[N2]; enum role roles[N2]; for (uint32_t i = 0; i < N2; i++) names[i] = v[i].name, roles[i] = v[i].role;
   for (uint32_t g = 0; g < GROUPS; g++) for (int over = 1; over >= 0; over--) { char setup[200]; snprintf(setup, sizeof(setup), "\"size\":%u,\"schedule\":\"%s\",\"triangle_shape\":\"sliver\",\"triangles\":%llu,\"tiler_memory_ran_out\":%s", size, group[g], L(draws) * 32768, over ? "true" : "false"); report("R2", setup, names, roles, c[over][g], N2); }
   fprintf(stderr, "%u draws, tiling %.0f us, %llu new queues, %llu times more triangles\n", draws, tiling, L(renewed), L(grown));
}

/* ---- R1tile: B is one tile that reads the tile A finishes last ---- */
static void
r1_tile(double seconds, uint32_t size)
{
   static const struct { const char *name; enum role role; uint32_t ta, frag, weight; bool x, q2; } v[] = {
      {"A|B no wait", CONTROL, 0, 0, 6}, {"A|B fragment waits", VARIANT, 0, 1, 4}, {"A|B tiling waits", REFERENCE, 1, 1, 1}, {"A|X|B no wait", CONTROL, 0, 0, 2, true}, {"A|X|B fragment waits for 2 back", VARIANT, 0, 2, 2, true}, {"A|B on another queue, no wait", CONTROL, 0, 0, 1, false, true}};
   enum { AS = 32 }; const uint32_t words = 32 * 32; struct raw_mem a = raw_alloc(&r, size * size * 4, RAW_DATA), out = raw_alloc(&r, words * 4, RAW_READBACK), pm = raw_alloc(&r, size * size * 4, RAW_DATA); const struct target from = pass(size, a.va, 4).target;
   struct built *A[AS], *B[AS], *P[4]; struct count c[2][N(v)] = {0}; double lasts[AS] = {0}; idle_build(); settle(&idle);
   for (uint32_t i = 0; i < AS; i++) { /* one slow tile, where B reads. Half of them have the rest of the pass covered 64 times, for many stores in flight */
      const uint32_t x = i & 1 ? size - 32 : rnd(size / 32) * 32, y = i & 1 ? size - 32 : rnd(size / 32) * 32; struct pass p = pass(size, a.va, 4); p.layers[p.layer_count++] = (struct layer){.grid = whole, .color = {1 + i}, .repeat = i & 2 ? 64 : 1, .pass_type = i & 2 ? 1 : 0};
      p.layers[p.layer_count++] = (struct layer){.grid = {1, 0, x, y, 0, 0, 64, 64}, .fragment = "rl_slow", .color = {1 + i, 50 + rnd(4000)}}; A[i] = calloc(1, sizeof(struct built)); build_pass(&r, &p, A[i]);
      p = pass(32, out.va, 4); p.layers[p.layer_count++] = (struct layer){.grid = whole, .fragment = "rl_tex", .color = {0x100, x, y}, .texture = &from}; B[i] = calloc(1, sizeof(struct built)); build_pass(&r, &p, B[i]);
   }
   for (uint32_t i = 0; i < 4; i++) P[i] = slow(size, pm.va, 1 + i, 1 + rnd(4), 0);
   uint32_t last = AS; uint64_t cycle = 0;
   for (uint32_t k = 0; k < AS; k++) { push(&q, A[k], 1, 1, 0); push(&q, B[k], 1, 1, -1); kick(&q); finish(); trace_read(); const struct times t = stamp(0); lasts[k] = us(t.t[0], t.t[3]); for (uint32_t o = 0; o < words; o++) if (((uint32_t *)out.cpu)[o] != 0x101 + k) DIE("the programs are wrong: pixel %u is %x, expected %x", o, ((uint32_t *)out.cpu)[o], 0x101 + k); last = k; }
   for (const double stop = raw_now() + seconds; raw_now() < stop; cycle++) for (uint32_t i = 0; i < N(v); i++) for (uint32_t w = 0; w < v[i].weight; w++) {
      if (v[i].frag > 1 && !(r.info.feat_compat & DRM_AURORA_FEAT_EXACT_RENDER_PRIOR)) continue;
      doing = v[i].name; uint32_t k = rnd(AS - 1); k += k >= last; const struct content old = {false, 1 + last}, now = {false, 1 + k}; last = k; const uint32_t front = rnd(2) ? 0 : 1 + rnd(3), tm = cycle & 1; struct raw_queue *to = v[i].q2 ? &q2 : &q;
      for (uint32_t f = 0; f < front; f++) push(&q, P[rnd(4)], 0, 0, -1); /* with work in front, A and B both stand ready when it ends */
      push(&q, A[k], 0, 0, tm ? 0 : -1); const bool one = rnd(2) && !v[i].q2; if (!one) kick(&q);
      if (!one && !front && rnd(2)) spin((lasts[k] > 60 ? lasts[k] - 60 : 0) + rnd(80));
      if (v[i].x) push(&q, rnd(2) ? &idle : P[rnd(4)], 0, 0, tm ? 1 : -1); /* far shorter than A */
      push(to, B[k], v[i].ta, v[i].frag, tm ? 2 : -1); kick(to); finish(); trace_read();
      const uint32_t want = front + 2 + v[i].x; const int where = qid_n != want ? UNKNOWN : qids[front] == qids[want - 1] ? SAME : OTHER; struct count *n = &c[front != 0][i];
      const bool bad = judge(n, where, out.cpu, words, words, DIRECT, 0x100, now, old); if (tm) { const struct times x = stamp(0), y = stamp(2); timed(n, &x, &y); n->bad_timed += bad; n->middle_early += v[i].x && !swapped && stamp(1).t[3] < x.t[3]; }
      settle(&idle);
   }
   const char *names[N(v)]; enum role roles[N(v)]; for (uint32_t i = 0; i < N(v); i++) names[i] = v[i].name, roles[i] = v[i].role;
   for (int f = 0; f < 2; f++) { char setup[96]; snprintf(setup, sizeof(setup), "\"size\":%u,\"in_front\":\"%s\"", size, f ? "1 to 3 renders" : "nothing"); report("R1 tile", setup, names, roles, c[f], N(v)); }
}

/* ---- R7: vertex work reads what a fragment stage stored ---- */
static void
r7(double seconds, uint32_t size)
{
   static const struct { const char *name; enum role role; uint32_t ta, frag; bool alias; } v[] = {
      {"tiling waits", VARIANT, 1, 1}, {"fragment waits", CONTROL, 0, 1}, {"no wait", CONTROL, 0, 0}, {"tiling waits, read through a second address", VARIANT, 1, 1, true}};
   static const char *const kind[] = {"buffer in a vertex shader", "indirect draw arguments"}; enum { KINDS = 2, DRAWS = 6 }; const uint32_t words = size * size;
   struct raw_mem a = raw_alloc(&r, words * 4, RAW_DATA), a2 = raw_alias(&r, &a, 0), ib = raw_alloc(&r, 32 * 32 * 16, RAW_DATA), ib2 = raw_alias(&r, &ib, 0), vo = raw_alloc(&r, VERTICES * 4, RAW_READBACK), vj = raw_alloc(&r, VERTICES * 4, RAW_DATA), io_ = raw_alloc(&r, VERTICES * 4, RAW_READBACK), ones = raw_alloc(&r, SLOTS * 4, RAW_DATA), xb = raw_alloc(&r, 4096, RAW_DATA), xw = raw_alloc(&r, 4096, RAW_DATA);
   for (uint32_t j = 0; j < SLOTS; j++) ((uint32_t *)ones.cpu)[j] = 77 ^ j;
   static struct built *A[KINDS][VALUES], *B[KINDS][2], *W[KINDS][2]; struct count c[KINDS][N(v)] = {0}; idle_build(); memcpy(ib.cpu, (uint32_t[]){3, 2, 1, 0}, 16);
   for (uint32_t i = 0; i < VALUES; i++) {
      A[0][i] = writer(size, 4, a.va, 1 + i, i & 1, 0); const uint32_t d = 3 * (1 + i % DRAWS); struct pass p = pass(32, ib.va, 16);
      p.layers[p.layer_count++] = (struct layer){.grid = whole, .color = {d, d ^ 1, d ^ 2, 0}, .repeat = 200 + rnd(1000), .pass_type = 1}; A[1][i] = calloc(1, sizeof(struct built)); build_pass(&r, &p, A[1][i]);
   }
   for (int i = 0; i < 2; i++) for (int w = 0; w < 2; w++) {
      const uint64_t at = i ? a2.va : a.va, to = w ? vj.va : vo.va, target = w ? xw.va : xb.va; (w ? W : B)[0][i] = vertices(target, "rl_vget", (uint32_t[]){at, at >> 32, to, to >> 32, FACTOR, (words < 65536 ? words : 65536) - 1}, 6, VERTICES, 0);
      (w ? W : B)[1][i] = vget(target, ones.va, w ? vj.va : io_.va, i ? ib2.va : ib.va);
   }
   uint32_t last[KINDS] = {0, 0}; uint64_t cycle = 0; push(&q, A[0][0], 1, 1, -1); push(&q, A[1][0], 1, 1, -1); kick(&q); finish(); settle(&idle);
   for (const double stop = raw_now() + seconds; raw_now() < stop; cycle++) for (uint32_t g = 0; g < KINDS; g++) for (uint32_t i = 0; i < N(v); i++) {
      doing = v[i].name; const uint32_t values = g ? DRAWS : VALUES; uint32_t k = rnd(values - 1); k += k >= last[g]; const uint32_t before = last[g]; last[g] = k; const uint32_t tm = cycle & 1;
      if (g) memset(io_.cpu, 0, 256);
      push(&q, W[g][v[i].alias], 1, 1, -1); push(&q, A[g][k], 1, 1, tm ? 0 : -1); kick(&q); push(&q, B[g][v[i].alias], v[i].ta, v[i].frag, tm ? 2 : -1); kick(&q); finish(); trace_read();
      const int where = qid_n != 3 ? UNKNOWN : qids[1] == qids[2] ? SAME : OTHER; struct count *n = &c[g][i]; bool bad;
      if (!g) bad = judge(n, where, vo.cpu, VERTICES, words < 65536 ? words : 65536, PERMUTED, 0, (struct content){false, 1 + k}, (struct content){false, 1 + before});
      else { bad = !drawn(io_.cpu, 3 * (1 + k), 77); n->rounds[where]++; n->bad[where] += bad; if (bad) { if (drawn(io_.cpu, 3 * (1 + before), 77)) n->stale++; else n->strange++; } }
      if (tm) { const struct times x = stamp(0), y = stamp(2); timed(n, &x, &y); n->bad_timed += bad; }
      settle(&idle);
   }
   const char *names[N(v)]; enum role roles[N(v)]; for (uint32_t i = 0; i < N(v); i++) names[i] = v[i].name, roles[i] = v[i].role;
   for (uint32_t g = 0; g < KINDS; g++) { char setup[96]; snprintf(setup, sizeof(setup), "\"size\":%u,\"read_as\":\"%s\"", g ? 32 : size, kind[g]); report("R7", setup, names, roles, c[g], N(v)); }
}

/* ---- R8: how far the end of a render publishes ---- */
static void
r8(double seconds, uint32_t size, bool two) /* two: the reader is on a second queue and waits for the writer's sync object */
{
   enum { TILES, VERTEX, COMPUTE, WRITERS }; enum { GET, FETCH, SAMPLE, VGET, READERS };
   static const char *const read_as[READERS] = {"buffer in a compute shader", "texture in a compute shader", "texture in a fragment shader", "buffer in a vertex shader"};
   static const struct { const char *name; enum role role; uint32_t writer; bool alias; bool two, early; uint32_t head; } v[] = {{"tile store", VARIANT, TILES, false}, {"tile store, second address", VARIANT, TILES, true}, {"vertex shader write", VARIANT, VERTEX, false}, {"vertex shader write, second address", VARIANT, VERTEX, true},
      {"compute write, no word", VARIANT, COMPUTE, false}, {"compute write, no word, second address", CONTROL, COMPUTE, true},
      {"tile store, no wait", CONTROL, TILES, false, true, true}, {"vertex shader write, no wait", CONTROL, VERTEX, false, true, true}, {"vertex shader write, second address, strong in front of the reader", VARIANT, VERTEX, true, true, false, 1}, {"vertex shader write, second address, memory in front of the reader", VARIANT, VERTEX, true, true, false, 2}};
   const uint32_t visible = r.info.feat_compat & DRM_AURORA_FEAT_COMPUTE_VISIBLE_COMPLETION ? DRM_AURORA_COMPUTE_VISIBLE_COMPLETION : 0; struct raw_queue *const reads = two ? &q2 : &q;
   if (size > 128) size = 128; /* the vertex shader writes one word per vertex */
   const uint32_t words = size * size; struct raw_mem a = raw_alloc(&r, words * 4 + 4096, RAW_DATA), a2 = raw_alias(&r, &a, 0), out = raw_alloc(&r, VERTICES * 4, RAW_READBACK), junk = raw_alloc(&r, VERTICES * 4, RAW_DATA), xb = raw_alloc(&r, 4096, RAW_DATA), xw = raw_alloc(&r, 4096, RAW_DATA);
   static struct built *T[2][VALUES], *R[2][READERS][2]; struct program C[VALUES], D[2][SAMPLE][2]; struct count c[READERS][N(v)] = {0}; idle_build(); fill(&a, words);
   for (uint32_t i = 0; i < VALUES; i++) { T[0][i] = writer(size, 4, a.va, 1 + i, i & 1, 0); T[1][i] = vput(xw.va, a.va, 1 + i, 30 + rnd(300), (words + 2) / 3 * 3); C[i] = put(0, a.va, 1 + i, 1 + rnd(32)); }
   for (int w = 0; w < 2; w++) for (int i = 0; i < 2; i++) { /* w: the read that fills the caches */
      const uint64_t at = i ? a2.va : a.va, to = w ? junk.va : out.va; const struct target t = pass(size, at, 4).target; D[w][GET][i] = get(at, to, words); D[w][FETCH][i] = fetch(size, at, to);
      R[w][SAMPLE][i] = reader(size, to, &t, 0, 0, 0); R[w][VGET][i] = vertices(w ? xw.va : xb.va, "rl_vget", (uint32_t[]){at, at >> 32, to, to >> 32, FACTOR, words - 1}, 6, VERTICES, 0);
   }
   struct content old = {true, 1}; uint32_t last = 0; settle(&idle);
   for (const double stop = raw_now() + seconds; raw_now() < stop;) for (uint32_t g = 0; g < READERS; g++) for (uint32_t i = 0; i < N(v); i++) {
      if (v[i].two && !two || v[i].head && g >= SAMPLE) continue;
      doing = v[i].name; uint32_t k = rnd(VALUES - 1); k += k >= last; last = k; need_n = 0; const struct content now = {v[i].writer != TILES, 1 + k};
#define RENDER_(b) do { struct raw_render p_ = (b)->packet; p_.pkt.ta_prior_render = p_.pkt.frag_prior_render = p_.pkt.ta_prior_compute = p_.pkt.frag_prior_compute = 1; raw_push_render(to_, &p_); } while (0)
      for (int w = 1; w >= 0; w--) {
         struct raw_queue *to_ = compute_to = reads;
         if (g < SAMPLE) { struct job j = begin(); if (!w && v[i].head) enc_barrier(&r, &j.s, v[i].head == 1 ? enc_barrier_words(&r).strong : enc_barrier_words(&r).strong_memory); launch(&j, &D[w][g][v[i].alias], g == FETCH ? size : words, g == FETCH ? size : 1); send_with(&j, 1, 1, w ? 0 : enc_barrier_words(&r).strong_memory); } else RENDER_(R[w][g][v[i].alias]);
         if (two) { if (w || v[i].early) kick(&q2); else kick_after(&q2, 1); }
         to_ = compute_to = &q; if (w) { if (v[i].writer == COMPUTE) { struct job j = begin(); launch(&j, &C[k], words, 1); compute_flags = two ? visible : 0; send_with(&j, 1, 1, 0); compute_flags = 0; } else RENDER_(T[v[i].writer][k]); if (two) kick_after(&q, 0); }
      }
#undef RENDER_
      if (!two) kick(&q);
      finish(); trace_read(); swapped = false; /* the read that fills the caches is published before A, and the reader waits for A's sync object */ judge(&c[g][i], UNKNOWN, out.cpu, g == VGET ? VERTICES : words, words, g == GET || g == VGET ? PERMUTED : DIRECT, 0, now, old); old = now; settle(&idle);
   }
   const char *names[N(v)]; enum role roles[N(v)]; for (uint32_t i = 0; i < N(v); i++) names[i] = v[i].name, roles[i] = v[i].role;
   for (uint32_t g = 0; g < READERS; g++) { char setup[96]; snprintf(setup, sizeof(setup), "\"size\":%u,\"read_as\":\"%s\"", size, read_as[g]); report(two ? "R8 other queue" : "R8", setup, names, roles, c[g], N(v)); }
}

/* For R8cure and R8curestores: a render that shades for 3 ms. */
static uint32_t
shades_long(struct built *b, uint32_t size, uint64_t va)
{
   for (uint32_t spins = 1000;; spins *= 2) { struct pass p = pass(size, va, 4); p.layers[p.layer_count++] = (struct layer){.grid = {1, 0, 0, 0, 0, 0, size, size}, .fragment = "rl_slow", .color = {1, spins}}; build_pass(&r, &p, b); if (alone(b) > 3e-3 || spins > 500000) return spins; }
}
/* ---- R8cure: what makes vertex shader writes visible through a second address ---- */
static void
r8_cure(double seconds)
{
   const struct barrier_words bw = enc_barrier_words(&r); enum between { DIRECTLY, CPU_WAITS, CPU_WAITS_BUSY, LATER, OWN_PACKET, WORK, RENDER, TOUCH, TOUCH_BEFORE, SLOW_A };
   const struct { const char *name; enum role role; uint32_t head; enum between how; bool same; } v[] = {{"same address, no word", REFERENCE, 0, DIRECTLY, true}, {"no word", CONTROL}, {"memory word", VARIANT, bw.strong_memory},
      {"a packet with only the memory word, then memory word", VARIANT, bw.strong_memory, OWN_PACKET}, {"1 ms of compute, then memory word", VARIANT, bw.strong_memory, WORK}, {"a small render, then memory word", VARIANT, bw.strong_memory, RENDER},
      {"compute reads the written address, memory word, same packet", VARIANT, bw.strong_memory, TOUCH}, {"compute reads the written address, memory word, next packet", VARIANT, 0, TOUCH_BEFORE}, {"A shades fragments for 3 ms, then memory word", VARIANT, bw.strong_memory, SLOW_A},
      {"sent 3 ms later, memory word", VARIANT, bw.strong_memory, LATER}, {"the CPU waits, no word", VARIANT, 0, CPU_WAITS}, {"the CPU waits, strong word", VARIANT, bw.strong, CPU_WAITS}, {"the CPU waits, memory word", VARIANT, bw.strong_memory, CPU_WAITS},
      {"the CPU waits, no word, another render runs", VARIANT, 0, CPU_WAITS_BUSY}, {"the CPU waits, memory word, another render runs", VARIANT, bw.strong_memory, CPU_WAITS_BUSY}};
   enum { SIZE = 256, WORDS = 1 << 14 }; struct raw_mem a = raw_alloc(&r, WORDS * 4 + 4096, RAW_DATA), a2 = raw_alias(&r, &a, 0), out = raw_alloc(&r, WORDS * 4, RAW_READBACK), junk = raw_alloc(&r, WORDS * 4, RAW_DATA), xw = raw_alloc(&r, 4096, RAW_DATA), t = raw_alloc(&r, SIZE * SIZE * 4, RAW_DATA), t2 = raw_alloc(&r, SIZE * SIZE * 4, RAW_DATA);
   const struct program read[2] = {get(a.va, out.va, WORDS), get(a2.va, out.va, WORDS)}, warm[2] = {get(a.va, junk.va, WORDS), get(a2.va, junk.va, WORDS)}; struct built *A[2][VALUES], slow; struct count c[N(v)] = {0}; uint64_t late = 0; idle_build(); fill(&a, WORDS);
   const uint32_t spins = shades_long(&slow, SIZE, t2.va); double lasts; const struct program work = computes_for(junk.va, WORDS, 1000, &lasts); const struct layer shade = {.grid = {1, 0, 0, 0, 0, 0, SIZE, SIZE}, .fragment = "rl_slow"};
   for (uint32_t i = 0; i < VALUES; i++) { const uint32_t n = 30 + rnd(300); A[0][i] = vput(xw.va, a.va, 1 + i, n, (WORDS + 2) / 3 * 3); A[1][i] = calloc(1, sizeof(slow));
      struct pass p = pass(SIZE, t.va, 4); struct layer l = {.vertex = "rl_vput", .vertex_uniform_count = 4, .vertices = (WORDS + 2) / 3 * 3}; memcpy(l.vertex_uniforms, (uint32_t[]){a.va, a.va >> 32, 1 + i, n}, 16); p.layers[p.layer_count++] = l; p.layers[p.layer_count] = shade; memcpy(p.layers[p.layer_count++].color, (uint32_t[]){1, spins}, 8); build_pass(&r, &p, A[1][i]); }
#define RENDER_(to, b, times_) do { struct raw_render p_ = (b)->packet; p_.pkt.ta_prior_render = p_.pkt.frag_prior_render = p_.pkt.ta_prior_compute = p_.pkt.frag_prior_compute = 1; p_.times = (times_); raw_push_render(to, &p_); } while (0)
   struct content old = {true, 1}; uint32_t last = 0; settle(&idle); const struct drm_aurora_sub_timestamps none = {0};
   for (const double stop = raw_now() + seconds; raw_now() < stop;) for (uint32_t i = 0; i < N(v); i++) {
      doing = v[i].name; const enum between how = v[i].how; uint32_t k = rnd(VALUES - 1); k += k >= last; last = k; const struct content now = {true, 1 + k}; need_n = 0; memset(ts.cpu, 0, 128); volatile uint64_t *const at = (uint64_t *)ts.cpu;
      struct job j = begin(); launch(&j, &warm[!v[i].same], WORDS, 1); send_with(&j, 1, 1, 0); /* fills the caches with the old words */
      RENDER_(&q, A[how == SLOW_A][k], none);
      if (how >= CPU_WAITS && how <= LATER) { kick(&q); if (how == CPU_WAITS_BUSY) { RENDER_(&q2, &slow, ((struct drm_aurora_sub_timestamps){.frag_end_va = ts.va + 24})); kick(&q2); } if (how == LATER) spin(3000); else wait_for(0); }
      if (how == OWN_PACKET) { j = begin(); enc_barrier(&r, &j.s, bw.strong_memory); send_with(&j, 1, 1, 0); }
      if (how == WORK) { j = begin(); launch(&j, &work, WORDS, 1); send_with(&j, 1, 1, 0); }
      if (how == TOUCH_BEFORE) { j = begin(); launch(&j, &warm[0], WORDS, 1); send_with(&j, 1, 1, bw.strong_memory); }
      if (how == RENDER) RENDER_(&q, &idle, none);
      j = begin(); if (how == TOUCH) launch(&j, &warm[0], WORDS, 1); if (v[i].head) enc_barrier(&r, &j.s, v[i].head); launch(&j, &read[!v[i].same], WORDS, 1); compute_stamp = ts.va + 64; send_with(&j, 1, 1, bw.strong_memory); compute_stamp = 0;
      kick(&q); finish(); trace_read(); swapped = false; const bool counts = how != CPU_WAITS_BUSY || at[9] && at[9] < at[3]; if (counts) judge(&c[i], UNKNOWN, out.cpu, WORDS, WORDS, PERMUTED, 0, now, old); else late++;
      old = now; settle(&idle);
   }
#undef RENDER_
   const char *names[N(v)]; enum role roles[N(v)]; for (uint32_t i = 0; i < N(v); i++) names[i] = v[i].name, roles[i] = v[i].role;
   char setup[128]; snprintf(setup, sizeof(setup), "\"read_as\":\"buffer in a compute shader\",\"work_us\":%.0f,\"rounds_not_counted\":%llu", lasts, L(late)); report("R8 cure", setup, names, roles, c, N(v)); /* not counted: the other render was over before the reader */
}

/* ---- R8curestores: the same for what fragment shaders stored, with compute and a fragment shader as readers ---- */
static void
r8_cure_stores(double seconds, bool kit)
{
   /* Every case first reads all of it through the address that the reader will use, by the same kind of shader, so that the caches hold the old words. Every packet waits for all before it, but for
    * the render behind compute that is a control: with a wait for the first reader, too, the M1 is right most of the time, see R6more. A render's own stream has no memory word that we know. */
   const struct barrier_words bw = enc_barrier_words(&r); const uint32_t W = bw.weak, S = bw.strong, M = bw.strong_memory; enum between { DIRECTLY, WORK, RENDER, TOUCH, TOUCH_BEFORE, TOUCH_RENDER, LATER, CPU_WAITS, CPU_WAITS_BUSY, OTHER_QUEUE };
   enum { BY_COMPUTE, BY_FRAGMENT, READERS }; static const char *const read_as[READERS] = {"buffer in a compute shader", "buffer in a fragment shader"}; const enum role tiled = r.info.hal_generation == 100 ? VARIANT : CONTROL; /* on the M1 a tiling wait is enough (R8small) */
   const struct { const char *name; uint32_t reader; enum role role; enum between how; uint32_t packet, head; bool same, computed; uint32_t tail; } v[] = {
      {"same address, no word", BY_COMPUTE, REFERENCE, .same = true}, {"no word", BY_COMPUTE, CONTROL}, {"weak word", BY_COMPUTE, .head = W}, {"strong word", BY_COMPUTE, .head = S}, {"memory word", BY_COMPUTE, .head = M},
      {"a packet with only the weak word, then memory word", BY_COMPUTE, .packet = W, .head = M}, {"a packet with only the strong word, then memory word", BY_COMPUTE, .packet = S, .head = M}, {"a packet with only the memory word, then memory word", BY_COMPUTE, .packet = M, .head = M},
      {"1 ms of compute, then memory word", BY_COMPUTE, .how = WORK, .head = M}, {"a small render, then memory word", BY_COMPUTE, .how = RENDER, .head = M}, {"a render reads the written address, then memory word", BY_COMPUTE, .how = TOUCH_RENDER, .head = M},
      {"compute reads the written address, memory word, same packet", BY_COMPUTE, .how = TOUCH, .head = M}, {"compute reads the written address, memory word, next packet", BY_COMPUTE, .how = TOUCH_BEFORE}, {"sent 3 ms later, memory word", BY_COMPUTE, .how = LATER, .head = M},
      {"the CPU waits, no word", BY_COMPUTE, .how = CPU_WAITS}, {"the CPU waits, memory word", BY_COMPUTE, .how = CPU_WAITS, .head = M}, {"the CPU waits, no word, another render runs", BY_COMPUTE, .how = CPU_WAITS_BUSY},
      {"another queue, waits for the sync object, no word", BY_COMPUTE, .how = OTHER_QUEUE}, {"another queue, waits for the sync object, memory word", BY_COMPUTE, .how = OTHER_QUEUE, .head = M},
      {"compute writes, no word", BY_COMPUTE, CONTROL, .computed = true}, {"compute writes, memory word at its end", BY_COMPUTE, .computed = true, .tail = M}, {"compute writes, the CPU waits, no word", BY_COMPUTE, .computed = true, .how = CPU_WAITS},
      {"same address", BY_FRAGMENT, REFERENCE, .same = true}, {"nothing", BY_FRAGMENT, tiled}, {"a packet with only the weak word", BY_FRAGMENT, .packet = W}, {"a packet with only the strong word", BY_FRAGMENT, .packet = S}, {"a packet with only the memory word", BY_FRAGMENT, .packet = M},
      {"a small render", BY_FRAGMENT, .how = RENDER}, {"a render reads the written address", BY_FRAGMENT, .how = TOUCH_RENDER}, {"a render reads the written address, a packet with only the memory word", BY_FRAGMENT, .how = TOUCH_RENDER, .packet = M},
      {"compute reads the written address, then memory word", BY_FRAGMENT, .how = TOUCH_BEFORE}, {"the CPU waits", BY_FRAGMENT, .how = CPU_WAITS}, {"the CPU waits, another render runs", BY_FRAGMENT, .how = CPU_WAITS_BUSY}, {"another queue, waits for the sync object", BY_FRAGMENT, .how = OTHER_QUEUE},
      {"compute writes, no word", BY_FRAGMENT, CONTROL, .computed = true}, {"compute writes, memory word at its end", BY_FRAGMENT, .computed = true, .tail = M}, {"compute writes, the CPU waits", BY_FRAGMENT, .computed = true, .how = CPU_WAITS}};
   /* For Macs of other people (R8curekit): only what COMPUTE_ and RENDER_RETIRED_REACHES_ALIASES need. No packet with only a barrier, no reader on another queue, and not the
    * cases in which the CPU looks at everything behind the fence, which hides the fault. */
#define LEFT_OUT(i) (kit && (v[i].packet || v[i].tail || v[i].head && v[i].head != M || !(v[i].how == DIRECTLY || v[i].how == CPU_WAITS_BUSY || v[i].how == CPU_WAITS && v[i].computed)))
   enum { SIZE = 128, WORDS = SIZE * SIZE, LONG = 256 }; struct raw_mem a = raw_alloc(&r, WORDS * 4, RAW_DATA), a2 = raw_alias(&r, &a, 0), out = raw_alloc(&r, WORDS * 4, RAW_READBACK), junk = raw_alloc(&r, WORDS * 4, RAW_DATA), ta_ = raw_alloc(&r, WORDS * 4, RAW_DATA), t2 = raw_alloc(&r, LONG * LONG * 4, RAW_DATA);
   struct built *A[VALUES], *R[2][2], slow; struct program C[VALUES], G[2][2]; struct count c[N(v)] = {0}; uint64_t late[READERS] = {0}, looked = 0, old_to_cpu = 0; idle_build(); fill(&a, WORDS); shades_long(&slow, LONG, t2.va); double lasts; const struct program work = computes_for(junk.va, WORDS, 1000, &lasts);
#define PIXELS(b, target_, shader_, x_, y_, at_) do { struct pass p_ = pass(SIZE, target_, 4); p_.layers[p_.layer_count++] = (struct layer){.grid = whole, .fragment = shader_, .color = {x_, y_, at_, (at_) >> 32}, .width = SIZE}; b = calloc(1, sizeof(*b)); build_pass(&r, &p_, b); } while (0)
   for (uint32_t i = 0; i < VALUES; i++) { PIXELS(A[i], ta_.va, "rl_fput", 1 + i, 1 << rnd(6), a.va); C[i] = put(0, a.va, 1 + i, 1 + rnd(32)); }
   for (int w = 0; w < 2; w++) for (int i = 0; i < 2; i++) { const uint64_t at = i ? a2.va : a.va, to = w ? junk.va : out.va; G[w][i] = get(at, to, WORDS); PIXELS(R[w][i], to, "rl_fget", 0, 0, at); } /* w: the one that reads the old words */
#undef PIXELS
#define RENDER_(to, b, after_render, times_) do { struct raw_render p_ = (b)->packet; p_.pkt.ta_prior_render = p_.pkt.frag_prior_render = after_render; p_.pkt.ta_prior_compute = p_.pkt.frag_prior_compute = 1; p_.times = (times_); raw_push_render(to, &p_); } while (0)
#define ENDS(slot) ((struct drm_aurora_sub_timestamps){.frag_end_va = ts.va + 8 * (slot)})
   uint32_t last = 0; settle(&idle); const struct drm_aurora_sub_timestamps none = {0}; volatile uint64_t *const at = (uint64_t *)ts.cpu;
   for (const double stop = raw_now() + seconds; raw_now() < stop;) for (uint32_t i = 0; i < N(v); i++) {
      if (LEFT_OUT(i)) continue;
      doing = v[i].name; const enum between how = v[i].how; const bool second = !v[i].same, pixels = v[i].reader == BY_FRAGMENT; uint32_t k = rnd(VALUES - 1); k += k >= last; const uint32_t before = last; last = k;
      struct raw_queue *const to = how == OTHER_QUEUE ? &q2 : &q; need_n = 0; memset(ts.cpu, 0, 128); memset(out.cpu, 0, WORDS * 4); struct job j; compute_to = to;
      if (pixels) RENDER_(to, R[1][second], 1, none); else { j = begin(); launch(&j, &G[1][second], WORDS, 1); send_with(&j, 1, 1, 0); }
      if (to != &q) kick(to); compute_to = &q;
      if (v[i].computed) { j = begin(); launch(&j, &C[k], WORDS, 1); send_with(&j, 1, 1, v[i].tail); } else RENDER_(&q, A[k], 1, none);
      if (how == OTHER_QUEUE) kick_after(&q, 0);
      if (how >= LATER && how <= CPU_WAITS_BUSY) { kick(&q); if (how == CPU_WAITS_BUSY) { RENDER_(&q2, &slow, 1, ENDS(3)); kick(&q2); } if (how == LATER) spin(3000); else wait_for(0); }
      if (how == CPU_WAITS && !v[i].computed) { uint32_t n = 0; for (uint32_t x = 0; x < WORDS; x++) n += ((volatile uint32_t *)a.cpu)[x] != (x ^ (1 + k)); looked++; old_to_cpu += n != 0; }
      if (how == WORK) { j = begin(); launch(&j, &work, WORDS, 1); send_with(&j, 1, 1, 0); }
      if (how == TOUCH_BEFORE) { j = begin(); launch(&j, &G[1][0], WORDS, 1); send_with(&j, 1, 1, M); }
      if (how == RENDER) RENDER_(&q, &idle, 1, none);
      if (how == TOUCH_RENDER) RENDER_(&q, R[1][0], 1, none);
      if (v[i].packet) { j = begin(); enc_barrier(&r, &j.s, v[i].packet); send_with(&j, 1, 1, 0); }
      compute_to = to; if (pixels) RENDER_(to, R[0][second], !(v[i].computed && v[i].role == CONTROL), ENDS(9));
      else { j = begin(); if (how == TOUCH) launch(&j, &G[1][0], WORDS, 1); if (v[i].head) enc_barrier(&r, &j.s, v[i].head); launch(&j, &G[0][second], WORDS, 1); compute_stamp = ts.va + 64; send_with(&j, 1, 1, M); compute_stamp = 0; }
      compute_to = &q; if (how == OTHER_QUEUE) kick_after(to, 1); else kick(to);
      finish(); trace_read(); swapped = false; if (how != CPU_WAITS_BUSY || at[9] && at[9] < at[3]) judge(&c[i], UNKNOWN, out.cpu, WORDS, WORDS, pixels ? DIRECT : PERMUTED, 0, (struct content){!pixels, 1 + k}, (struct content){!pixels, 1 + before}); else late[pixels]++; /* rl_fget takes the place out again. Not counted: the other render was over before the reader */
      settle(&idle);
   }
#undef ENDS
#undef RENDER_
   for (uint32_t g = 0; g < READERS; g++) {
      const char *names[N(v)]; enum role roles[N(v)]; struct count mine[N(v)]; uint32_t n = 0; for (uint32_t i = 0; i < N(v); i++) if (v[i].reader == g && !LEFT_OUT(i)) names[n] = v[i].name, roles[n] = v[i].role, mine[n++] = c[i];
      char setup[200]; snprintf(setup, sizeof(setup), "\"size\":%u,\"read_as\":\"%s\",\"work_us\":%.0f,\"rounds_not_counted\":%llu,\"cpu_looked_behind_the_fence\":%llu,\"cpu_saw_old_words\":%llu", SIZE, read_as[g], lasts, L(late[g]), L(looked), L(old_to_cpu)); report("R8 cure stores", setup, names, roles, mine, n);
   }
#undef LEFT_OUT
}

/* ---- R8curetime: does time alone make what a render's shaders stored visible through a second address? ---- */
static void
r8_cure_time(double seconds)
{
   /* Everything but "sent later" goes to the kernel in one kick, so that the CPU has no part in it. The work between writes other memory and lasts as long as the rows say. */
   const uint32_t M = enc_barrier_words(&r).strong_memory; const enum role hard = r.info.hal_generation >= 300 ? CONTROL : VARIANT; enum { STEPS = 5 }; static const double step[STEPS] = {30, 100, 300, 1000, 3000}; double lasts[STEPS];
   const struct { const char *name; enum role role; int work; uint32_t later, head; bool pixels, same; } v[] = {{"same address, no word", REFERENCE, -1, .same = true}, {"no word", CONTROL, -1}, {"memory word", hard, -1, 0, M},
      {"compute for 30 us, memory word", VARIANT, 0, 0, M}, {"compute for 100 us, memory word", VARIANT, 1, 0, M}, {"compute for 300 us, memory word", VARIANT, 2, 0, M}, {"compute for 1 ms, memory word", VARIANT, 3, 0, M}, {"compute for 3 ms, memory word", VARIANT, 4, 0, M},
      {"compute for 300 us, no word", VARIANT, 2}, {"compute for 1 ms, no word", VARIANT, 3}, {"compute for 3 ms, no word", VARIANT, 4},
      {"sent 100 us later, memory word", VARIANT, -1, 100, M}, {"sent 300 us later, memory word", VARIANT, -1, 300, M}, {"sent 1 ms later, memory word", VARIANT, -1, 1000, M}, {"sent 3 ms later, memory word", VARIANT, -1, 3000, M}, {"sent 3 ms later, no word", VARIANT, -1, 3000},
      {"a fragment shader reads, nothing between", r.info.hal_generation > 100 ? CONTROL : VARIANT, -1, .pixels = true}, {"a fragment shader reads, compute for 300 us", VARIANT, 2, .pixels = true}, {"a fragment shader reads, compute for 1 ms", VARIANT, 3, .pixels = true}, {"a fragment shader reads, compute for 3 ms", VARIANT, 4, .pixels = true}};
   enum { SIZE = 128, WORDS = SIZE * SIZE, BY_FRAGMENT = 0, BY_VERTEX, WRITERS }; static const char *const by[WRITERS] = {"fragment shader", "vertex shader"};
   struct raw_mem a = raw_alloc(&r, WORDS * 4 + 4096, RAW_DATA), a2 = raw_alias(&r, &a, 0), out = raw_alloc(&r, WORDS * 4, RAW_READBACK), junk = raw_alloc(&r, WORDS * 4, RAW_DATA), other = raw_alloc(&r, WORDS * 4, RAW_DATA), xw = raw_alloc(&r, 4096, RAW_DATA), ta_ = raw_alloc(&r, WORDS * 4, RAW_DATA);
   struct built *A[WRITERS][VALUES], *R[2]; struct program G[2][2], work[STEPS]; static struct count c[WRITERS][N(v)]; idle_build(); fill(&a, WORDS); settle(&idle); for (int i = 0; i < STEPS; i++) work[i] = computes_for(other.va, WORDS, step[i], &lasts[i]);
#define PIXELS(b, target_, shader_, x_, y_, at_) do { struct pass p_ = pass(SIZE, target_, 4); p_.layers[p_.layer_count++] = (struct layer){.grid = whole, .fragment = shader_, .color = {x_, y_, at_, (at_) >> 32}, .width = SIZE}; b = calloc(1, sizeof(*b)); build_pass(&r, &p_, b); } while (0)
   for (uint32_t i = 0; i < VALUES; i++) { PIXELS(A[BY_FRAGMENT][i], ta_.va, "rl_fput", 1 + i, 1 << rnd(6), a.va); A[BY_VERTEX][i] = vput(xw.va, a.va, 1 + i, 30 + rnd(300), (WORDS + 2) / 3 * 3); }
   for (int w = 0; w < 2; w++) { const uint64_t to = w ? junk.va : out.va; PIXELS(R[w], to, "rl_fget", 0, 0, a2.va); for (int i = 0; i < 2; i++) G[w][i] = get(i ? a2.va : a.va, to, WORDS); } /* w: the one that reads the old words */
#undef PIXELS
#define RENDER_(b) do { struct raw_render p_ = (b)->packet; p_.pkt.ta_prior_render = p_.pkt.frag_prior_render = p_.pkt.ta_prior_compute = p_.pkt.frag_prior_compute = 1; raw_push_render(&q, &p_); } while (0)
   uint32_t last = 0; settle(&idle);
   for (const double stop = raw_now() + seconds; raw_now() < stop;) for (int w = 0; w < WRITERS; w++) for (uint32_t i = 0; i < N(v); i++) {
      doing = v[i].name; const uint32_t before = last; uint32_t k = rnd(VALUES - 1); k += k >= last; last = k; need_n = 0; memset(out.cpu, 0, WORDS * 4); struct job j;
      if (v[i].pixels) RENDER_(R[1]); else { j = begin(); launch(&j, &G[1][!v[i].same], WORDS, 1); send_with(&j, 1, 1, 0); }
      RENDER_(A[w][k]); if (v[i].later) { kick(&q); spin(v[i].later); }
      if (v[i].work >= 0) { j = begin(); launch(&j, &work[v[i].work], WORDS, 1); send_with(&j, 1, 1, 0); }
      if (v[i].pixels) RENDER_(R[0]); else { j = begin(); if (v[i].head) enc_barrier(&r, &j.s, v[i].head); launch(&j, &G[0][!v[i].same], WORDS, 1); send_with(&j, 1, 1, M); }
      kick(&q); finish(); trace_read(); swapped = false; judge(&c[w][i], UNKNOWN, out.cpu, WORDS, WORDS, v[i].pixels ? DIRECT : PERMUTED, 0, (struct content){!v[i].pixels, 1 + k}, (struct content){!v[i].pixels, 1 + before}); settle(&idle);
   }
#undef RENDER_
   const char *names[N(v)]; enum role roles[N(v)]; for (uint32_t i = 0; i < N(v); i++) names[i] = v[i].name, roles[i] = v[i].role;
   for (int w = 0; w < WRITERS; w++) { char setup[160]; snprintf(setup, sizeof(setup), "\"size\":%u,\"written_by\":\"%s\",\"work_us\":[%.0f,%.0f,%.0f,%.0f,%.0f]", SIZE, by[w], lasts[0], lasts[1], lasts[2], lasts[3], lasts[4]); report("R8 cure time", setup, names, roles, c[w], N(v)); }
}

/* ---- R8curewho: whose old copies does a reader find behind a render's stores, and what removes them? ---- */
#define PIXELS(b, target_, shader_, x_, y_, at_) do { struct pass p_ = pass(SIZE, target_, 4); p_.layers[p_.layer_count++] = (struct layer){.grid = whole, .fragment = shader_, .color = {x_, y_, at_, (at_) >> 32}, .width = SIZE}; b = calloc(1, sizeof(*b)); build_pass(&r, &p_, b); } while (0)
#define RENDER_(b) do { struct raw_render p_ = (b)->packet; p_.pkt.ta_prior_render = p_.pkt.frag_prior_render = p_.pkt.ta_prior_compute = p_.pkt.frag_prior_compute = 1; raw_push_render(&q, &p_); } while (0)
static void
r8_cure_who(double seconds)
{
   /* One kind of shader fetches the old words through the second address, a render's fragments store through the first, one kind of shader reads through the second. Old copies of earlier rounds would look like those of this one,
    * so each round starts with a memory word behind everything, for which the CPU waits. What such a copy still gives counts as strange, not as stale: it is older than the words fetched in this round. */
   enum { COMPUTE, FRAGMENT, KINDS }; static const char *const kind[KINDS] = {"compute shader", "fragment shader"}; enum { NOTHING, WORK, WORK_WORD, WORD, KICK, LATER, WAIT }; const uint32_t M = enc_barrier_words(&r).strong_memory;
   const enum role tiled = r.info.hal_generation == 100 ? VARIANT : CONTROL, stays = r.info.hal_generation >= 300 ? CONTROL : VARIANT; /* on the M1 the reader's tiling wait is enough; on the M5 Max neither time nor the word alone was */
   const struct { const char *name; enum role role; int fetch, read, how; bool same; } v[] = {{"same address, nothing between", REFERENCE, COMPUTE, COMPUTE, NOTHING, true}, {"same address, nothing between", REFERENCE, FRAGMENT, FRAGMENT, NOTHING, true},
      {"nothing between", CONTROL, COMPUTE, COMPUTE}, {"nothing between", tiled, FRAGMENT, FRAGMENT}, {"nothing between", tiled, COMPUTE, FRAGMENT}, {"nothing between", tiled, FRAGMENT, COMPUTE},
      {"compute for 300 us", VARIANT, COMPUTE, COMPUTE, WORK}, {"compute for 300 us", stays, FRAGMENT, FRAGMENT, WORK}, {"compute for 300 us", VARIANT, COMPUTE, FRAGMENT, WORK}, {"compute for 300 us", VARIANT, FRAGMENT, COMPUTE, WORK},
      {"a packet with only the memory word", stays, FRAGMENT, FRAGMENT, WORD}, {"compute for 300 us, then a packet with only the memory word", VARIANT, FRAGMENT, FRAGMENT, WORK_WORD},
      {"the reader in a kick of its own, sent at once", VARIANT, FRAGMENT, FRAGMENT, KICK}, {"the reader in a kick of its own, sent 3 ms later", VARIANT, FRAGMENT, FRAGMENT, LATER}, {"the CPU waits for the render", VARIANT, FRAGMENT, FRAGMENT, WAIT}};
   enum { SIZE = 128, WORDS = SIZE * SIZE }; struct raw_mem a = raw_alloc(&r, WORDS * 4, RAW_DATA), a2 = raw_alias(&r, &a, 0), out = raw_alloc(&r, WORDS * 4, RAW_READBACK), junk = raw_alloc(&r, WORDS * 4, RAW_DATA), other = raw_alloc(&r, WORDS * 4, RAW_DATA), ta_ = raw_alloc(&r, WORDS * 4, RAW_DATA);
   struct built *A[VALUES], *R[2][2]; struct program G[2][2]; struct count c[N(v)] = {0}; double lasts; idle_build(); fill(&a, WORDS); settle(&idle); const struct program work = computes_for(other.va, WORDS, 300, &lasts), little = put(0, other.va, 1, 1);
   for (uint32_t i = 0; i < VALUES; i++) PIXELS(A[i], ta_.va, "rl_fput", 1 + i, 1 << rnd(6), a.va);
   for (int w = 0; w < 2; w++) for (int i = 0; i < 2; i++) { const uint64_t at = i ? a2.va : a.va, to = w ? junk.va : out.va; G[w][i] = get(at, to, WORDS); PIXELS(R[w][i], to, "rl_fget", 0, 0, at); } /* w: the one that fetches the old words */
   uint32_t last = 0; settle(&idle);
   for (const double stop = raw_now() + seconds; raw_now() < stop;) for (uint32_t i = 0; i < N(v); i++) {
      doing = v[i].name; const uint32_t before = last; uint32_t k = rnd(VALUES - 1); k += k >= last; last = k; const int how = v[i].how, at = !v[i].same; const bool pixels = v[i].read == FRAGMENT;
      need_n = 0; struct job j = begin(); launch(&j, &little, WORDS, 1); send_with(&j, 1, 1, M); kick(&q); finish(); need_n = 0; memset(out.cpu, 0, WORDS * 4);
      if (v[i].fetch == FRAGMENT) RENDER_(R[1][at]); else { j = begin(); launch(&j, &G[1][at], WORDS, 1); send_with(&j, 1, 1, 0); }
      RENDER_(A[k]);
      if (how == WORK || how == WORK_WORD) { j = begin(); launch(&j, &work, WORDS, 1); send_with(&j, 1, 1, 0); }
      if (how == WORD || how == WORK_WORD) { j = begin(); enc_barrier(&r, &j.s, M); send_with(&j, 1, 1, 0); }
      if (how >= KICK) { kick(&q); if (how == LATER) spin(3000); if (how == WAIT) wait_for(0); }
      if (pixels) RENDER_(R[0][at]); else { j = begin(); launch(&j, &G[0][at], WORDS, 1); send_with(&j, 1, 1, M); }
      kick(&q); finish(); trace_read(); swapped = false; judge(&c[i], UNKNOWN, out.cpu, WORDS, WORDS, pixels ? DIRECT : PERMUTED, 0, (struct content){!pixels, 1 + k}, (struct content){!pixels, 1 + before}); settle(&idle);
   }
   const char *names[N(v)]; static char whose[N(v)][640]; enum role roles[N(v)]; for (uint32_t i = 0; i < N(v); i++) { names[i] = v[i].name; roles[i] = v[i].role; snprintf(whose[i], sizeof(whose[i]), "\"fetched_by\":\"%s\",\"read_by\":\"%s\",", kind[v[i].fetch], kind[v[i].read]); }
   char setup[96]; snprintf(setup, sizeof(setup), "\"size\":%u,\"written_by\":\"fragment shader\",\"work_us\":%.0f", SIZE, lasts); per_case = whose; report("R8 cure who", setup, names, roles, c, N(v)); per_case = NULL;
}

/* ---- R8overwrite: can what a render's fragments stored land on top of a later store through a second address? ---- */
static void
r8_overwrite(double seconds)
{
   /* The render's stores come out only some time after its end. Compute that waited for the render stores to the same words through the other address meanwhile. The memory itself tells which value stays: the CPU looks behind the
    * fences, and again 1 ms later behind one more memory word. The second look counts. The first may see either write missing. In the control compute does not wait and is done while the render still shades. */
   const uint32_t M = enc_barrier_words(&r).strong_memory; const struct { const char *name; enum role role; bool same, early, cpu; uint32_t head, tail; } v[] = {{"same address, memory word at the end", REFERENCE, .same = true, .tail = M}, {"other address, no wait for the render, memory word at the end", CONTROL, .early = true, .tail = M},
      {"other address, no word", VARIANT}, {"other address, memory word at the end", VARIANT, .tail = M}, {"other address, memory word at the start and at the end", VARIANT, .head = M, .tail = M}, {"other address, the CPU waits for the render, memory word at the end", VARIANT, .cpu = true, .tail = M}};
   enum { SIZE = 128, WORDS = SIZE * SIZE }; struct raw_mem a = raw_alloc(&r, WORDS * 4, RAW_DATA), a2 = raw_alias(&r, &a, 0), junk = raw_alloc(&r, WORDS * 4, RAW_DATA), ta_ = raw_alloc(&r, WORDS * 4, RAW_DATA); static uint32_t copy[WORDS];
   struct built *A[VALUES]; struct program C[2][VALUES]; const struct program little = put(0, junk.va, 1, 1); struct count c[N(v)] = {0}; struct { uint64_t rounds_old, rounds_neither, fence_old, fence_neither; } m[N(v)] = {0}; idle_build(); fill(&a, WORDS); settle(&idle);
   uint32_t spins = 64; double lasts; for (;; spins *= 2) { PIXELS(A[0], ta_.va, "rl_fput", 1, spins, a.va); lasts = alone(A[0]); if (lasts > 500e-6 || spins >= 65536) break; }
   for (uint32_t i = 0; i < VALUES; i++) { if (i) PIXELS(A[i], ta_.va, "rl_fput", 1 + i, spins, a.va); for (int w = 0; w < 2; w++) C[w][i] = put(0, w ? a2.va : a.va, 1 + i, 1); }
   uint32_t was[2] = {0, 0}; settle(&idle);
   for (const double stop = raw_now() + seconds; raw_now() < stop;) for (uint32_t i = 0; i < N(v); i++) {
      doing = v[i].name; uint32_t k, n; do k = rnd(VALUES); while (k == was[0] || k == was[1]); do n = rnd(VALUES); while (n == k || n == was[0] || n == was[1]); was[0] = k; was[1] = n; /* the render's and compute's; neither is one that may still be there */
      need_n = 0; RENDER_(A[k]); if (v[i].cpu) { kick(&q); wait_for(0); }
      struct job j = begin(); if (v[i].head) enc_barrier(&r, &j.s, v[i].head); launch(&j, &C[!v[i].same][n], WORDS, 1); send_with(&j, !v[i].early, 1, v[i].tail); kick(&q); finish(); trace_read();
      uint32_t old[2] = {0}, neither[2] = {0};
      for (int look = 0; look < 2; look++) {
         if (look) { spin(1000); need_n = 0; j = begin(); launch(&j, &little, WORDS, 1); send_with(&j, 1, 1, M); kick(&q); finish(); }
         __atomic_thread_fence(__ATOMIC_SEQ_CST); memcpy(copy, a.cpu, WORDS * 4); for (uint32_t p = 0; p < WORDS; p++) { const uint32_t x = copy[p] ^ p; old[look] += x == 1 + k; neither[look] += x != 1 + k && x != 1 + n; }
      }
      c[i].rounds[UNKNOWN]++; c[i].bad[UNKNOWN] += old[1] || neither[1]; c[i].stale += old[1]; c[i].strange += neither[1]; m[i].rounds_old += old[1] != 0; m[i].rounds_neither += neither[1] != 0; m[i].fence_old += old[0] != 0; m[i].fence_neither += neither[0] != 0; settle(&idle);
   }
   const char *names[N(v)]; static char more[N(v)][640]; enum role roles[N(v)]; for (uint32_t i = 0; i < N(v); i++) { names[i] = v[i].name; roles[i] = v[i].role;
      snprintf(more[i], sizeof(more[i]), "\"rounds_render_on_top\":%llu,\"rounds_neither\":%llu,\"rounds_render_on_top_at_fence\":%llu,\"rounds_neither_at_fence\":%llu,", L(m[i].rounds_old), L(m[i].rounds_neither), L(m[i].fence_old), L(m[i].fence_neither)); }
   char setup[96]; snprintf(setup, sizeof(setup), "\"size\":%u,\"render_us_by_the_cpu\":%.0f", SIZE, lasts * 1e6); per_case = more; report("R8 overwrite", setup, names, roles, c, N(v)); per_case = NULL;
}
/* ---- R8second: which writers, which words? ---- */
static uint32_t flushed_[2048 * 2048]; /* what is in memory, once everything has come out */
static void
flush_and_look(const struct raw_mem *a, const struct program *little, uint32_t words)
{
   finish(); trace_read(); spin(500); need_n = 0; struct job j = begin(); launch(&j, little, words, 1); send_with(&j, 1, 1, enc_barrier_words(&r).strong_memory); kick(&q); finish(); memcpy(flushed_, a->cpu, words * 4);
}
static void two_new(uint32_t was[2], uint32_t *k, uint32_t *n) /* values for the first and the second writer; neither may still be there from the round before */
{
   do *k = rnd(VALUES); while (*k == was[0] || *k == was[1]);
   do *n = rnd(VALUES); while (*n == *k || *n == was[0] || *n == was[1]);
   was[0] = *k; was[1] = *n;
}
static void
r8_second(double seconds, bool swap)
{
   /* Two writers store to all words of a buffer, the second through another address, behind a wait for the first. Which value is in memory when all is over? A second compute writer ends with the memory word, so what it stored is out.
    * R8swap: the first writer takes the second address and the second writer the first one. Three pairs only, and more places before the colour target.
    * No render waits for another queue here (one that did has hung an M4), and no compute packet goes without the wait for the one before in its ring. */
   const struct barrier_words bw = enc_barrier_words(&r); const uint32_t W = bw.weak, S = bw.strong, M = bw.strong_memory; enum { COMPUTE, STORES, TILES, WRITERS }; enum { SAME_, NONE_, HEAD, TAIL, BETWEEN, READ_, FENCE_, ONE, OTHER_, OTHER_HEAD, OTHER_TAIL, EARLY };
   static const char *const through = "at the end of a packet between them that reads all through the second address"; static const char *const by[WRITERS] = {"compute", "stores of fragment shaders", "colour target"}, *const where[] = {"same address, no word", "no word", "at the start of the second packet", "at the end of the first packet", "in a packet of its own between them", "at the end of a packet between them that reads all through the first address", "the CPU waits for the first, no word", "one packet, between them",
      "two queues, no word", "two queues, at the start of the second packet", "two queues, at the end of the first packet", "no wait for the first"};
#define THREE(a_, b_, how_) {a_, b_, how_, W}, {a_, b_, how_, S}, {a_, b_, how_, M}
   const struct { uint8_t first, second, how; uint32_t word; bool more; /* R8swap only */ } v[] = {
      {COMPUTE, COMPUTE, SAME_}, {COMPUTE, COMPUTE, NONE_}, THREE(COMPUTE, COMPUTE, HEAD), THREE(COMPUTE, COMPUTE, TAIL), {COMPUTE, COMPUTE, READ_, M}, {COMPUTE, COMPUTE, FENCE_}, {COMPUTE, COMPUTE, ONE}, THREE(COMPUTE, COMPUTE, ONE),
      {COMPUTE, COMPUTE, OTHER_}, {COMPUTE, COMPUTE, OTHER_HEAD, S}, {COMPUTE, COMPUTE, OTHER_HEAD, M}, {COMPUTE, COMPUTE, OTHER_TAIL, S}, {COMPUTE, COMPUTE, OTHER_TAIL, M},
      {STORES, COMPUTE, SAME_}, {STORES, COMPUTE, NONE_}, THREE(STORES, COMPUTE, HEAD), {STORES, COMPUTE, READ_, M}, {STORES, COMPUTE, FENCE_}, {STORES, COMPUTE, OTHER_}, {STORES, COMPUTE, OTHER_HEAD, S}, {STORES, COMPUTE, OTHER_HEAD, M},
      {COMPUTE, STORES, SAME_}, {COMPUTE, STORES, NONE_}, THREE(COMPUTE, STORES, TAIL), {COMPUTE, STORES, BETWEEN, M}, {STORES, STORES, SAME_}, {STORES, STORES, NONE_}, {STORES, STORES, BETWEEN, S}, {STORES, STORES, BETWEEN, M}, {STORES, STORES, READ_, M},
      {TILES, COMPUTE, SAME_}, {TILES, COMPUTE, EARLY}, {TILES, COMPUTE, NONE_}, {TILES, COMPUTE, HEAD, M}, {COMPUTE, TILES, SAME_}, {COMPUTE, TILES, NONE_}, {COMPUTE, TILES, TAIL, M},
      {COMPUTE, TILES, TAIL, W, true}, {COMPUTE, TILES, TAIL, S, true}, {COMPUTE, TILES, READ_, M, true}, {COMPUTE, TILES, FENCE_, 0, true}};
#define SKIP(i_) (swap ? !(v[i_].second == COMPUTE && v[i_].first != TILES || v[i_].first == COMPUTE && v[i_].second == TILES) : v[i_].more)
#undef THREE
   enum { SIZE = 128, WORDS = SIZE * SIZE }; struct raw_mem a = raw_alloc(&r, WORDS * 4, RAW_DATA), a2 = raw_alias(&r, &a, 0), junk = raw_alloc(&r, WORDS * 4, RAW_DATA), ta_ = raw_alloc(&r, WORDS * 4, RAW_DATA);
   static struct built *F[2][2][VALUES]; struct program C[2][VALUES]; const struct program little = put(0, junk.va, 1, 1), fetch = get(swap ? a2.va : a.va, junk.va, WORDS); struct count c[N(v)] = {0}; uint64_t onto[N(v)] = {0}, neither[N(v)] = {0}; idle_build(); fill(&a, WORDS); settle(&idle);
   for (uint32_t i = 0; i < VALUES; i++) for (int w = 0; w < 2; w++) { const uint64_t to = (w != 0) != swap ? a2.va : a.va; C[w][i] = put(0, to, 1 + i, 1); PIXELS(F[0][w][i], ta_.va, "rl_fput", 1 + i, 1 << rnd(6), to); F[1][w][i] = writer(SIZE, 4, to, 1 + i, i & 1 ? 0 : 2, 0); }
   uint32_t was[2] = {0, 0}; settle(&idle);
   for (const double stop = raw_now() + seconds; raw_now() < stop;) for (uint32_t i = 0; i < N(v); i++) {
      if (SKIP(i)) continue;
      const int how = v[i].how, at = how != SAME_; const uint32_t word = v[i].word; const bool one = how == ONE, two = how >= OTHER_ && how <= OTHER_TAIL; doing = where[how]; uint32_t k, n; two_new(was, &k, &n); need_n = 0; struct job j;
      if (v[i].first == COMPUTE) { j = begin(); launch(&j, &C[0][k], WORDS, 1); if (!one) send_with(&j, 1, 1, how == TAIL || how == OTHER_TAIL ? word : 0); } else RENDER_(F[v[i].first - STORES][0][k]);
      if (how == FENCE_) { kick(&q); wait_for(0); } if (two) { kick(&q); compute_to = &q2; }
      if (how == BETWEEN) { j = begin(); enc_barrier(&r, &j.s, word); send_with(&j, 1, 1, 0); }
      if (how == READ_) { j = begin(); launch(&j, &fetch, WORDS, 1); send_with(&j, 1, 1, word); }
      if (v[i].second == COMPUTE) { if (!one) j = begin(); if ((how == HEAD || how == OTHER_HEAD || one) && word) enc_barrier(&r, &j.s, word); launch(&j, &C[at][n], WORDS, 1); send_with(&j, how != EARLY, 1, M); } else RENDER_(F[v[i].second - STORES][at][n]);
      compute_to = &q; if (two) kick_after(&q2, 0); else kick(&q);
      flush_and_look(&a, &little, WORDS); uint32_t old = 0, none = 0;
      for (uint32_t p = 0; p < WORDS; p++) { const uint32_t x = flushed_[p]; if (x == (v[i].second == TILES ? 1 + n : p ^ (1 + n))) continue; if (x == (v[i].first == TILES ? 1 + k : p ^ (1 + k))) old++; else none++; }
      c[i].rounds[UNKNOWN]++; c[i].bad[UNKNOWN] += old || none; c[i].stale += old; c[i].strange += none; onto[i] += old != 0; neither[i] += none != 0; settle(&idle);
   }
   for (uint32_t from = 0, to; from < N(v); from = to) { /* one group for each pair of writers */
      if (SKIP(from)) { to = from + 1; continue; }
      static char more[N(v)][640]; const char *names[N(v)]; enum role roles[N(v)]; for (to = from; to < N(v) && v[to].first == v[from].first && v[to].second == v[from].second && !SKIP(to); to++) {
         const uint32_t w = v[to].word; const int how = v[to].how; names[to - from] = swap && how == READ_ ? through : where[how]; roles[to - from] = how == SAME_ ? REFERENCE : how == EARLY || how == NONE_ && v[to].first != TILES || how == OTHER_ || how == ONE && !w ? CONTROL : VARIANT;
         snprintf(more[to - from], sizeof(more[0]), "\"word\":\"%s\",\"rounds_first_on_top\":%llu,\"rounds_neither\":%llu,", !w ? "none" : w == W ? "weak" : w == S ? "strong" : "memory", L(onto[to]), L(neither[to])); }
      char setup[160]; snprintf(setup, sizeof(setup), "\"size\":%u,\"first\":\"%s\",\"second\":\"%s\"%s", SIZE, by[v[from].first], by[v[from].second], swap ? ",\"first_through\":\"second address\"" : ""); per_case = more; report(swap ? "R8 swap" : "R8 second", setup, names, roles, &c[from], to - from); per_case = NULL;
   }
}
#undef SKIP

/* ---- R8line: neighbours in a line, and what the GPU reads where a store was lost ---- */
static void
r8_line(double seconds)
{
   /* First part: two writers store to different words of the same cache lines (64 bytes), the second through another address and behind a wait. Nothing overlaps, so all words must be there in the end. If a whole line comes out late, it takes what stood beside
    * the first writer's words along. A line that was read before is whole in the cache, one that was only written may be not. The controls store to all words.
    * Second part: both store to all words, and compute reads through both addresses, right behind them with a memory word in front, and again when all is over. */
   const uint32_t M = enc_barrier_words(&r).strong_memory; enum { ALL, EVERY_SECOND, HALF, HALF_BY_RENDER, ALL_BY_RENDER, SHAPES }; enum { BY_FIRST = 1, BY_SECOND, SAME_ = 4, WORD_ = 8 };
   static const char *const shape[SHAPES] = {"compute, all words; compute, all words", "compute, words 0, 2, 4 ...; compute, words 1, 3, 5 ...", "compute, words 0 to 7 of 16; compute, words 8 to 15", "fragment shader stores, words 0 to 7 of 16; compute, words 8 to 15", "fragment shader stores, all words; compute, all words"};
   static const struct { uint8_t shape, how; const char *name; } v[] = {{ALL, 0, "no word"}, {ALL_BY_RENDER, 0, "no word"},
#define FIVE(s_) {s_, SAME_, "same address, no word"}, {s_, 0, "no word"}, {s_, BY_FIRST, "no word, the lines were read before through the first writer's address"}, {s_, BY_SECOND, "no word, the lines were read before through the second writer's address"}, {s_, WORD_, "memory word at the start of the second packet"}
      FIVE(EVERY_SECOND), FIVE(HALF), FIVE(HALF_BY_RENDER)};
#undef FIVE
   enum { SIZE = 128, WORDS = SIZE * SIZE, H = WORDS / 16, LOOKS = 5, READS = 6 }; static const char *const look[LOOKS] = {"compute through the first writer's address, at once", "compute through the second writer's address, at once", "the CPU, when all is over", "compute through the first writer's address, when all is over", "compute through the second writer's address, when all is over"};
   struct raw_mem a = raw_alloc(&r, WORDS * 4, RAW_DATA), a2 = raw_alias(&r, &a, 0), junk = raw_alloc(&r, WORDS * 4, RAW_DATA), ta_ = raw_alloc(&r, WORDS * 4, RAW_DATA), out[4]; for (int i = 0; i < 4; i++) out[i] = raw_alloc(&r, WORDS * 4, RAW_READBACK);
   static struct built *F[2][VALUES]; static struct program whole_[2][VALUES], odd[2][VALUES][2], half[2][VALUES][16]; const struct program little = put(0, junk.va, 1, 1), look_[4] = {get(a.va, out[0].va, WORDS), get(a2.va, out[1].va, WORDS), get(a.va, out[2].va, WORDS), get(a2.va, out[3].va, WORDS)}, fetch[2] = {get(a.va, junk.va, WORDS), get(a2.va, junk.va, WORDS)};
   idle_build(); fill(&a, WORDS); settle(&idle);
   for (uint32_t i = 0; i < VALUES; i++) {
      PIXELS(F[0][i], ta_.va, "rl_fput", 1 + i, 1 << rnd(6), a.va);
      struct pass p = pass(8, ta_.va, 4); p.target.h = H; p.target.pitch = 64; p.layers[p.layer_count++] = (struct layer){.grid = whole, .fragment = "rl_fput", .color = {1 + i, 1 << rnd(6), a.va, a.va >> 32}, .width = 16}; F[1][i] = calloc(1, sizeof(struct built)); build_pass(&r, &p, F[1][i]);
      for (int w = 0; w < 2; w++) { const uint64_t to = w ? a2.va : a.va; whole_[w][i] = put(0, to, 1 + i, 1); for (uint32_t x = 0; x < 2; x++) odd[w][i][x] = enc_program(&r, pass_shader(&r, "put"), (uint64_t[]){to + 4 * x, 1 + i, 1, 2}, 4); for (uint32_t x = 0; x < 16; x++) half[w][i][x] = enc_program(&r, pass_shader(&r, "put"), (uint64_t[]){to + 4 * x, 1 + i, 1, 16}, 4); }
   }
   struct count c[N(v)] = {0}, seen_[LOOKS][READS] = {0}; struct { uint64_t rounds_first, rounds_second, before, other; } m[N(v)] = {0}; uint32_t was[2] = {0, 0}; settle(&idle);
#define WORD(s_, second_, v_, p_) ((s_) == EVERY_SECOND ? ((p_) & ~1u) ^ (v_) : (s_) == HALF || (s_) == HALF_BY_RENDER && (second_) ? ((p_) & ~15u) ^ (v_) : (p_) ^ (v_))
#define STORE(s_, w_, at_, i_) do { if ((s_) == EVERY_SECOND) launch(&j, &odd[at_][i_][w_], WORDS / 2, 1); else if ((s_) == HALF || (s_) == HALF_BY_RENDER) for (uint32_t x_ = 0; x_ < 8; x_++) launch(&j, &half[at_][i_][8 * (w_) + x_], H, 1); else launch(&j, &whole_[at_][i_], WORDS, 1); } while (0)
   for (const double stop = raw_now() + seconds; raw_now() < stop;) {
      for (uint32_t i = 0; i < N(v); i++) {
         doing = v[i].name; const uint32_t s = v[i].shape, how = v[i].how; uint32_t k, n; two_new(was, &k, &n); uint32_t b; do b = rnd(VALUES); while (b == k || b == n || b == was[0] || b == was[1]);
         need_n = 0; struct job j = begin(); launch(&j, &whole_[0][b], WORDS, 1); send_with(&j, 1, 1, M); kick(&q); finish(); need_n = 0; /* what stood there before */
         if (how & (BY_FIRST | BY_SECOND)) { j = begin(); launch(&j, &fetch[how & BY_SECOND ? 1 : 0], WORDS, 1); send_with(&j, 1, 1, 0); }
         if (s >= HALF_BY_RENDER) RENDER_(F[s == HALF_BY_RENDER][k]); else { j = begin(); STORE(s, 0, 0, k); send_with(&j, 1, 1, 0); }
         j = begin(); if (how & WORD_) enc_barrier(&r, &j.s, M); STORE(s, 1, !(how & SAME_), n); send_with(&j, 1, 1, M); kick(&q); flush_and_look(&a, &little, WORDS);
         uint32_t lost[2] = {0}, before = 0, other = 0; const bool all = s == ALL || s == ALL_BY_RENDER;
         for (uint32_t q_ = 0; q_ < WORDS; q_++) { const uint32_t w = all ? 1 : s == EVERY_SECOND ? q_ & 1 : q_ >> 3 & 1, x = flushed_[q_]; if (x == WORD(s, w, 1 + (w ? n : k), q_)) continue; lost[w]++; if (x == (q_ ^ (1 + b))) before++; else other++; }
         c[i].rounds[UNKNOWN]++; c[i].bad[UNKNOWN] += lost[0] || lost[1]; c[i].stale += before; c[i].strange += other; m[i].rounds_first += lost[0] != 0; m[i].rounds_second += lost[1] != 0; m[i].before += before; m[i].other += other; settle(&idle);
      }
      for (uint32_t i = 0; i < READS; i++) { /* same address, no word, memory word at the start of the second packet: for compute and for a render as the first writer */
         const uint32_t how = i % 3; uint32_t k, n; two_new(was, &k, &n); need_n = 0; doing = "read back"; struct job j; for (int o = 0; o < 4; o++) memset(out[o].cpu, 0, WORDS * 4);
         if (i >= 3) RENDER_(F[0][k]); else { j = begin(); launch(&j, &whole_[0][k], WORDS, 1); send_with(&j, 1, 1, 0); }
         j = begin(); if (how == 2) enc_barrier(&r, &j.s, M); launch(&j, &whole_[how != 0][n], WORDS, 1); send_with(&j, 1, 1, M);
         j = begin(); enc_barrier(&r, &j.s, M); launch(&j, &look_[0], WORDS, 1); launch(&j, &look_[1], WORDS, 1); send_with(&j, 1, 1, M); kick(&q); flush_and_look(&a, &little, WORDS);
         need_n = 0; j = begin(); enc_barrier(&r, &j.s, M); launch(&j, &look_[2], WORDS, 1); launch(&j, &look_[3], WORDS, 1); send_with(&j, 1, 1, M); kick(&q); finish(); swapped = false;
         for (int o = 0; o < LOOKS; o++) judge(&seen_[o][i], UNKNOWN, o == 2 ? flushed_ : out[o - (o > 2)].cpu, WORDS, WORDS, o == 2 ? DIRECT : PERMUTED, 0, (struct content){true, 1 + n}, (struct content){true, 1 + k});
         settle(&idle);
      }
   }
#undef STORE
#undef WORD
   for (uint32_t s = EVERY_SECOND; s <= HALF_BY_RENDER; s++) { /* the control of each shape: the same writers, all words */
      static char more[6][640]; const char *names[6]; enum role roles[6]; struct count mine[6]; uint32_t t = 0; for (uint32_t i = 0; i < N(v); i++) if (v[i].shape == s || i == (s == HALF_BY_RENDER)) {
         names[t] = v[i].name; roles[t] = i < 2 ? CONTROL : v[i].how & SAME_ ? REFERENCE : VARIANT; mine[t] = c[i];
         snprintf(more[t++], sizeof(more[0]), "\"stored\":\"%s\",\"rounds_first_lost_words\":%llu,\"rounds_second_lost_words\":%llu,\"words_as_before\":%llu,\"words_otherwise\":%llu,", shape[v[i].shape], L(m[i].rounds_first), L(m[i].rounds_second), L(m[i].before), L(m[i].other)); }
      char setup[64]; snprintf(setup, sizeof(setup), "\"words\":%u", WORDS); per_case = more; report("R8 line", setup, names, roles, mine, t); per_case = NULL;
   }
   static const char *const what[3] = {"same address, no word", "no word", "memory word at the start of the second packet"}; static const enum role as[3] = {REFERENCE, CONTROL, VARIANT};
   for (int g = 0; g < 2; g++) for (int o = 0; o < LOOKS; o++) { char setup[256]; snprintf(setup, sizeof(setup), "\"stored\":\"%s\",\"looks\":\"%s\"", shape[g ? ALL_BY_RENDER : ALL], look[o]); report("R8 lost store", setup, what, as, &seen_[o][3 * g], 3); }
}

/* ---- R8more: the two pairs of R8second that showed nothing on the M5 Max ---- */
static void
r8_more(double seconds, uint32_t size)
{
   /* As R8second, with more memory or a first writer that takes long. Fragment stores as the second writer: in R8second nothing brought them out before the end, so they might land last and hide a loss. Here compute reads them all through their own address and then
    * sends the memory word. If the older store is still in a cache then, it lands on top. */
   const struct barrier_words bw = enc_barrier_words(&r); const uint32_t S = bw.strong, M = bw.strong_memory; enum { SAME_, NONE_, TAIL, READ_, FENCE_ }; enum { FEW = 8 };
   static const char *const where[] = {"same address, no word", "no word", "at the end of the first packet", "at the end of a packet between them that reads all through the first address", "the CPU waits for the first, no word"};
   const struct { bool stores, slow, bare; uint8_t how; uint32_t word; } v[] = {{1, 0, 0, SAME_}, {1, 0, 0, NONE_}, {1, 1, 0, NONE_}, {1, 0, 1, NONE_}, {1, 0, 0, TAIL, S}, {1, 0, 0, TAIL, M}, {1, 1, 0, TAIL, M}, {1, 0, 0, READ_, M}, {1, 0, 0, FENCE_},
      {0, 0, 0, SAME_}, {0, 0, 0, NONE_}, {0, 1, 0, NONE_}, {0, 0, 0, TAIL, S}, {0, 0, 0, TAIL, M}, {0, 1, 0, TAIL, M}, {0, 0, 0, FENCE_}};
   if (size > 2048) DIE("at most 2048"); const uint32_t SIZE = size, WORDS = size * size; struct raw_mem a = raw_alloc(&r, WORDS * 4, RAW_DATA), a2 = raw_alias(&r, &a, 0), junk = raw_alloc(&r, WORDS * 4, RAW_DATA), ta_ = raw_alloc(&r, WORDS * 4, RAW_DATA);
   struct built *F[2][FEW]; struct program C[2][2][FEW]; const struct program little = put(0, junk.va, 1, 1), fetch[2] = {get(a.va, junk.va, WORDS), get(a2.va, junk.va, WORDS)}; struct count c[N(v)] = {0}; uint64_t onto[N(v)] = {0}, neither[N(v)] = {0}; idle_build(); fill(&a, WORDS);
   for (uint32_t i = 0; i < FEW; i++) for (int w = 0; w < 2; w++) { const uint64_t to = w ? a2.va : a.va; C[w][0][i] = put(0, to, 1 + i, 1); C[w][1][i] = put(0, to, 1 + i, 64); PIXELS(F[w][i], ta_.va, "rl_fput", 1 + i, 1 << rnd(3), to); }
   uint32_t last[2] = {0, 0}; settle(&idle);
   for (const double stop = raw_now() + seconds; raw_now() < stop;) for (uint32_t i = 0; i < N(v); i++) {
      const int how = v[i].how, at = how != SAME_; const uint32_t word = v[i].word; doing = where[how]; uint32_t k, n; do k = rnd(FEW); while (k == last[0] || k == last[1]); do n = rnd(FEW); while (n == k || n == last[0] || n == last[1]); last[0] = k; last[1] = n;
      need_n = 0; struct job j = begin(); launch(&j, &C[0][v[i].slow][k], WORDS, 1); send_with(&j, 1, 1, how == TAIL ? word : 0);
      if (how == FENCE_ || !v[i].stores) kick(&q); if (how == FENCE_) wait_for(0);
      if (how == READ_) { j = begin(); launch(&j, &fetch[0], WORDS, 1); send_with(&j, 1, 1, word); }
      if (v[i].stores) { RENDER_(F[at][n]); if (!v[i].bare) { j = begin(); launch(&j, &fetch[at], WORDS, 1); send_with(&j, 1, 1, M); } kick(&q); }
      else { compute_to = &q2; j = begin(); launch(&j, &C[at][0][n], WORDS, 1); send_with(&j, 1, 1, M); compute_to = &q; kick_after(&q2, 0); }
      flush_and_look(&a, &little, WORDS); uint32_t old = 0, none = 0; for (uint32_t p = 0; p < WORDS; p++) { const uint32_t x = flushed_[p] ^ p; old += x == 1 + k; none += x != 1 + k && x != 1 + n; }
      c[i].rounds[UNKNOWN]++; c[i].bad[UNKNOWN] += old || none; c[i].stale += old; c[i].strange += none; onto[i] += old != 0; neither[i] += none != 0; settle(&idle);
   }
   for (uint32_t from = 0, to; from < N(v); from = to) {
      static char more[N(v)][640]; const char *names[N(v)]; enum role roles[N(v)]; for (to = from; to < N(v) && v[to].stores == v[from].stores; to++) {
         names[to - from] = where[v[to].how]; roles[to - from] = v[to].how == SAME_ ? REFERENCE : v[to].how == NONE_ ? CONTROL : VARIANT;
         snprintf(more[to - from], sizeof(more[0]), "\"word\":\"%s\",\"first_writer\":\"%s\",\"behind_the_second\":\"%s\",\"rounds_first_on_top\":%llu,\"rounds_neither\":%llu,", !v[to].word ? "none" : v[to].word == S ? "strong" : "memory", v[to].slow ? "slow" : "quick", !v[to].stores ? "memory word" : v[to].bare ? "nothing" : "a read through its address, memory word", L(onto[to]), L(neither[to])); }
      char setup[128]; snprintf(setup, sizeof(setup), "\"size\":%u,\"first\":\"compute\",\"second\":\"%s\"", SIZE, v[from].stores ? "stores of fragment shaders" : "compute on another queue"); per_case = more; report("R8 more", setup, names, roles, &c[from], to - from); per_case = NULL;
   }
}

/* ---- R8queues: a store on another queue, behind a wait of the CPU or of the firmware ---- */
static void
r8_queues(double seconds, uint32_t extra)
{
   /* On HAL300 a kick waits in firmware for a render of another queue, but for compute only if that packet has the flag VISIBLE_COMPLETION; without it the kernel waits on the CPU, and that alone is a cure. No compute packet of R8second, R8swap and R8more had the flag.
    * Here the first writer has it, also behind endings that the flag's contract forbids, as in C6. Either queue comes first. Where a chip does not know the flag the same cases run without. [seed] modulo 3 more queues are opened between the two, so that their numbers differ from process to process. */
   const struct barrier_words bw = enc_barrier_words(&r); const uint32_t S = bw.strong, M = bw.strong_memory; enum { SAME_, NONE_, TAIL, HEAD, READ_, FENCE_ }; const uint32_t flag = r.info.feat_compat & DRM_AURORA_FEAT_COMPUTE_VISIBLE_COMPLETION ? DRM_AURORA_COMPUTE_VISIBLE_COMPLETION : 0;
   static const char *const where[] = {"same address, no word", "no word", "at the end of the first packet", "at the start of the second packet", "at the end of a packet on the first queue that reads all through the first address", "the CPU waits for the first, no word"};
   const struct { bool stores, plain; uint8_t how; uint32_t word; enum role role; } v[] = {{0, 0, SAME_, 0, REFERENCE}, {0, 0, NONE_, 0, CONTROL}, {0, 0, TAIL, S, VARIANT}, {0, 0, TAIL, M, VARIANT}, {0, 0, HEAD, M, VARIANT}, {0, 0, FENCE_, 0, VARIANT}, {0, 1, NONE_, 0, VARIANT},
      {1, 0, SAME_, 0, REFERENCE}, {1, 0, NONE_, 0, CONTROL}, {1, 0, HEAD, M, VARIANT}, {1, 0, READ_, M, VARIANT}, {1, 0, FENCE_, 0, VARIANT}};
   enum { SIZE = 128, WORDS = SIZE * SIZE }; struct raw_queue more_[2]; for (uint32_t i = 0; i < extra; i++) raw_queue_open(&r, &more_[i]); raw_queue_open(&r, &q2);
   struct raw_mem a = raw_alloc(&r, WORDS * 4, RAW_DATA), a2 = raw_alias(&r, &a, 0), junk = raw_alloc(&r, WORDS * 4, RAW_DATA), ta_ = raw_alloc(&r, WORDS * 4, RAW_DATA); static struct built *F[VALUES]; struct program C[2][VALUES]; const struct program little = put(0, junk.va, 1, 1), fetch = get(a.va, junk.va, WORDS);
   struct count c[2][N(v)] = {0}; uint64_t ran[2][N(v)] = {0}, lost_[2][N(v)] = {0}; idle_build(); fill(&a, WORDS); for (uint32_t i = 0; i < VALUES; i++) { C[0][i] = put(0, a.va, 1 + i, 4096); /* still runs when the second kick is sent */ C[1][i] = put(0, a2.va, 1 + i, 1); PIXELS(F[i], ta_.va, "rl_fput", 1 + i, 4096, a.va); }
   const struct program same = put(0, a.va, VALUES + 1, 1); uint32_t was[2] = {0, 0}; settle(&idle);
   for (const double stop = raw_now() + seconds; raw_now() < stop;) for (int d = 0; d < 2; d++) for (uint32_t i = 0; i < N(v); i++) {
      if (v[i].plain && !flag) continue;
      const int how = v[i].how; const uint32_t word = v[i].word; struct raw_queue *const one = d ? &q2 : &q, *const two = d ? &q : &q2; doing = where[how]; uint32_t k, n; two_new(was, &k, &n); need_n = 0; struct job j; compute_to = one; compute_flags = v[i].plain ? 0 : flag;
      if (v[i].stores) { struct raw_render p = F[k]->packet; p.pkt.ta_prior_render = p.pkt.frag_prior_render = p.pkt.ta_prior_compute = p.pkt.frag_prior_compute = 1; raw_push_render(one, &p); } else { j = begin(); launch(&j, &C[0][k], WORDS, 1); send_with(&j, 1, 1, how == TAIL ? word : 0); }
      if (how == READ_) { j = begin(); launch(&j, &fetch, WORDS, 1); send_with(&j, 1, 1, word); }
      kick(one); compute_flags = 0; if (how == FENCE_) wait_for(0);
      compute_to = two; j = begin(); if (how == HEAD) enc_barrier(&r, &j.s, word); launch(&j, how == SAME_ ? &same : &C[1][n], WORDS, 1); send_with(&j, 1, 1, M); kick_after(two, 0); const bool early = !finished(0); compute_to = &q; const uint32_t want = how == SAME_ ? VALUES : n;
      flush_and_look(&a, &little, WORDS); uint32_t old = 0, none = 0; for (uint32_t p = 0; p < WORDS; p++) { const uint32_t x = flushed_[p] ^ p; old += x == 1 + k; none += x != 1 + k && x != 1 + want; }
      c[d][i].rounds[UNKNOWN]++; c[d][i].bad[UNKNOWN] += old || none; c[d][i].stale += old; c[d][i].strange += none; ran[d][i] += early; lost_[d][i] += early && (old || none); settle(&idle);
   }
   for (int d = 0; d < 2; d++) for (uint32_t from = 0, to; from < N(v); from = to) {
      static char more[N(v)][640]; const char *names[N(v)]; enum role roles[N(v)]; struct count mine[N(v)]; uint32_t t = 0;
      for (to = from; to < N(v) && v[to].stores == v[from].stores; to++) { if (v[to].plain && !flag) continue; names[t] = where[v[to].how]; roles[t] = v[to].role; mine[t] = c[d][to];
         snprintf(more[t++], sizeof(more[0]), "\"word\":\"%s\",\"visible_completion\":%s,\"rounds_first_ran_when_the_second_was_sent\":%llu,\"wrong_of_those\":%llu,", !v[to].word ? "none" : v[to].word == S ? "strong" : "memory", v[to].stores && v[to].how != READ_ ? "null" : flag && !v[to].plain ? "true" : "false", L(ran[d][to]), L(lost_[d][to])); }
      const uint32_t id[2] = {d ? q2.id : q.id, d ? q.id : q2.id}; char setup[256]; snprintf(setup, sizeof(setup), "\"size\":%u,\"first\":\"%s\",\"second\":\"compute on another queue\",\"queue_opened_first\":\"%s\",\"queue_numbers_modulo_3\":[%u,%u]", SIZE, v[from].stores ? "stores of fragment shaders" : "compute", d ? "the second writer's" : "the first writer's", id[0] % 3, id[1] % 3);
      per_case = more; report("R8 queues", setup, names, roles, mine, t); per_case = NULL;
   }
}

/* ---- R8rare: compute, then compute on another queue, behind long and short first writers ---- */
static void
r8_rare(double seconds)
{
   /* On the M4 R8second and R8swap lost the later store in nearly every round, R8queues in 3 of 1,074. There the first writer looped 4,096 times. Is it the shader, the time since the store, or the kernel? The kernel may keep the second packet to itself until the first is over,
    * as it does with long compute after another program had to wait for the GPU, and the CPU's wait is a cure. Its trace tells when it gave each packet to the firmware: "held" means that the second came later than half the time that the first took.
    * In every second block a render of another address space asks for the GPU while the first writer runs. No render waits for another queue. */
   if (!traced) DIE("R8rare needs the kernel's events on file descriptor 3");
   const struct barrier_words bw = enc_barrier_words(&r); const uint32_t W = bw.weak, M = bw.strong_memory, flag = r.info.feat_compat & DRM_AURORA_FEAT_COMPUTE_VISIBLE_COMPLETION ? DRM_AURORA_COMPUTE_VISIBLE_COMPLETION : 0;
   enum { SIZE = 128, WORDS = SIZE * SIZE, SHOWN = 6 }; enum { ALONE, LONG_AFTER, LONG_BEFORE }; static const uint32_t turns[] = {1, 64, 512, 4096};
   static const struct { const char *name; enum role role; uint8_t turns, shape; bool word, one, cpu, same; } v[] = {{"the first writer loops once", CONTROL, 0}, {"the first writer loops 64 times", CONTROL, 1}, {"the first writer loops 512 times", CONTROL, 2}, {"the first writer loops 4096 times", CONTROL, 3},
      {"it stores at once, then another launch of its packet loops 4096 times", CONTROL, 0, LONG_AFTER}, {"another launch of its packet loops 4096 times, weak word, then it stores", CONTROL, 0, LONG_BEFORE}, {"it loops 4096 times, memory word at the end of its packet", VARIANT, 3, .word = true},
      {"it loops 4096 times, both on one queue", CONTROL, 3, .one = true}, {"it loops 4096 times, the CPU waits", VARIANT, 3, .cpu = true}, {"it loops 4096 times, same address", REFERENCE, 3, .same = true}};
   struct raw_mem a = raw_alloc(&r, WORDS * 4, RAW_DATA), a2 = raw_alias(&r, &a, 0), junk = raw_alloc(&r, WORDS * 4, RAW_DATA), far = raw_alloc(&r2, 4096, RAW_DATA); struct program first[N(turns)][VALUES], second[2][VALUES]; const struct program little = put(0, junk.va, 1, 1), lasting = put(0, junk.va, 1, 4096);
   for (uint32_t i = 0; i < VALUES; i++) { for (uint32_t t = 0; t < N(turns); t++) first[t][i] = put(0, a.va, 1 + i, turns[t]); second[0][i] = put(0, a2.va, 1 + i, 1); second[1][i] = put(0, a.va, 1 + i, 1); }
   struct built other; struct pass p_ = pass(32, far.va, 4); build_pass(&r2, &p_, &other); idle_build(); fill(&a, WORDS); settle(&idle);
   struct count c[2][N(v)] = {0}; struct { uint64_t held, lost_held, blind, lost_way[2], way[2]; double least[2][2], most[2][2]; uint32_t at[SHOWN], shown; } m[2][N(v)] = {0}; uint32_t was[2] = {0, 0}, order[N(v)], cycle = 0; for (uint32_t i = 0; i < N(v); i++) order[i] = i;
   const double begun = raw_now(); int block = 0;
   for (const double stop = begun + seconds; raw_now() < stop; cycle++) {
      const int now = (int)((raw_now() - begun) / 1.5) & 1; if (block && !now) usleep(600000); /* the kernel remembers for half a second that somebody had to wait */ block = now;
      for (uint32_t i = N(v) - 1; i; i--) { const uint32_t x = rnd(i + 1), t = order[i]; order[i] = order[x]; order[x] = t; }
      for (uint32_t o = 0; o < N(v); o++) {
         const uint32_t i = order[o], d = rnd(2); struct raw_queue *const one = d ? &q2 : &q, *const two = v[i].one ? one : d ? &q : &q2; doing = v[i].name; uint32_t k, n; two_new(was, &k, &n); need_n = 0; compute_to = one; compute_flags = flag;
         struct job j = begin(); if (v[i].shape == LONG_BEFORE) { launch(&j, &lasting, WORDS, 1); enc_barrier(&r, &j.s, W); } launch(&j, &first[v[i].turns][k], WORDS, 1); if (v[i].shape == LONG_AFTER) launch(&j, &lasting, WORDS, 1); send_with(&j, 1, 1, v[i].word ? M : 0); compute_flags = 0;
         const double t0 = raw_now(); if (!v[i].one) kick(one);
         if (block && !v[i].one) { push(&q3, &other, 1, 1, -1); kick(&q3); }
         if (v[i].cpu) wait_for(0);
         compute_to = two; j = begin(); launch(&j, &second[v[i].same][n], WORDS, 1); send_with(&j, 1, 1, M); if (v[i].one) { kick(two); if (block) { push(&q3, &other, 1, 1, -1); kick(&q3); } } else kick_after(two, 0);
         compute_to = &q; wait_for(0); const double took = (raw_now() - t0) * 1e6; flush_and_look(&a, &little, WORDS); uint32_t old = 0, none = 0; for (uint32_t p = 0; p < WORDS; p++) { const uint32_t x = flushed_[p] ^ p; old += x == 1 + k; none += x != 1 + k && x != 1 + n; }
         const bool lost = old || none; double at[2]; uint32_t e = 0; for (uint32_t g = 0; g < gave_n; g++) if (gave[g].compute) { if (e < 2) at[e] = gave[g].us; e++; }
         c[block][i].rounds[UNKNOWN]++; c[block][i].bad[UNKNOWN] += lost; c[block][i].stale += old; c[block][i].strange += none; m[block][i].way[d]++; m[block][i].lost_way[d] += lost; if (lost && m[block][i].shown < SHOWN) m[block][i].at[m[block][i].shown++] = cycle;
         if (e != 2) m[block][i].blind++; else { const double gap = at[1] - at[0]; const bool held = gap > took / 2; m[block][i].held += held; m[block][i].lost_held += held && lost; double *const lo = &m[block][i].least[lost][held], *const hi = &m[block][i].most[lost][held]; if (!*hi || gap < *lo) *lo = gap; if (gap > *hi) *hi = gap; }
         settle(&idle);
      }
   }
   for (int b = 0; b < 2; b++) {
      static char more[N(v)][640]; const char *names[N(v)]; enum role roles[N(v)];
      for (uint32_t i = 0; i < N(v); i++) { names[i] = v[i].name; roles[i] = v[i].role; char list[80] = ""; for (uint32_t x = 0, w = 0; x < m[b][i].shown; x++) w += snprintf(list + w, sizeof(list) - w, "%s%u", x ? "," : "", m[b][i].at[x]);
#define SPAN(l_, h_) m[b][i].least[l_][h_], m[b][i].most[l_][h_]
         snprintf(more[i], sizeof(more[0]), "\"rounds_held\":%llu,\"wrong_of_those\":%llu,\"rounds_without_events\":%llu,\"rounds_each_queue_first\":[%llu,%llu],\"wrong_each_queue_first\":[%llu,%llu],\"us_between_the_two\":{\"wrong\":[%.0f,%.0f],\"wrong_held\":[%.0f,%.0f],\"right\":[%.0f,%.0f],\"right_held\":[%.0f,%.0f]},\"first_wrong_cycles\":[%s],",
            L(m[b][i].held), L(m[b][i].lost_held), L(m[b][i].blind), L(m[b][i].way[0]), L(m[b][i].way[1]), L(m[b][i].lost_way[0]), L(m[b][i].lost_way[1]), SPAN(1, 0), SPAN(1, 1), SPAN(0, 0), SPAN(0, 1), list); }
#undef SPAN
      char setup[200]; snprintf(setup, sizeof(setup), "\"size\":%u,\"visible_completion\":%s,\"another_address_space\":\"%s\",\"cycles\":%u", SIZE, flag ? "true" : "false", b ? "asks for the GPU meanwhile" : "idle", cycle); per_case = more; report("R8 rare", setup, names, roles, c[b], N(v)); per_case = NULL;
   }
}

/* ---- R8names: a packet that waits for another queue and also names a render of its own queue ---- */
static void
r8_names(double seconds)
{
   /* What the kernel's source says and R8rare, R8queues and R8other fit: on the M4 a compute packet waits in firmware for compute of one other queue, but if it names a render of its own queue, too, the kernel holds it back on the CPU, also when that render is long over.
    * So every clean result of such a pair may be the kernel's. Here the second packet names none, but in the two cases that say so. Both queues have had a render. Who stores or reads second does so through the second address.
    * Readers: compute, and on the M1 only also a render, whose kick waits for a kick with nothing but compute: a render that waited for another queue has hung an M4. "Held" as in R8rare. */
   if (!traced) DIE("R8names needs the kernel's events on file descriptor 3");
   if (r.info.hal_generation == 100) two_queues();
   const struct barrier_words bw = enc_barrier_words(&r); const uint32_t W = bw.weak, S = bw.strong, M = bw.strong_memory, flag = r.info.feat_compat & DRM_AURORA_FEAT_COMPUTE_VISIBLE_COMPLETION ? DRM_AURORA_COMPUTE_VISIBLE_COMPLETION : 0; const uint32_t hal = r.info.hal_generation; const bool m1 = hal == 100;
   enum { SIZE = 128, WORDS = SIZE * SIZE, BIG = 512 * 512, STORES = 0, READS, DRAWS, KINDS, TAIL = 1, HEAD }; static const char *const second[KINDS] = {"compute stores", "compute reads", "a fragment shader reads"};
   const enum role strong = m1 ? VARIANT : CONTROL, head = hal == 300 ? CONTROL : VARIANT, waits = m1 ? CONTROL : VARIANT; /* on the M1 the CPU's wait has not been enough behind compute */
   const struct { const char *name; enum role role; uint8_t kind, at; uint32_t word; bool big, names, one, cpu, same; } v[] = {
      {"no word", CONTROL, STORES}, {"no word, names a render of its queue", CONTROL, STORES, .names = true}, {"no word, 1 MB", CONTROL, STORES, .big = true}, {"memory word at the end of the first packet", VARIANT, STORES, TAIL, M}, {"memory word at the end of the first packet, 1 MB", VARIANT, STORES, TAIL, M, .big = true},
      {"no word", CONTROL, READS}, {"no word, names a render of its queue", CONTROL, READS, .names = true}, {"weak word at the end of the first packet", CONTROL, READS, TAIL, W}, {"strong word at the end of the first packet", strong, READS, TAIL, S}, {"memory word at the end of the first packet", VARIANT, READS, TAIL, M},
      {"memory word at the start of the second packet", head, READS, HEAD, M}, {"no word, one queue", CONTROL, READS, .one = true}, {"no word, the CPU waits", waits, READS, .cpu = true}, {"no word, same address", REFERENCE, READS, .same = true},
      {"no word", CONTROL, DRAWS}, {"strong word at the end of the first packet", VARIANT, DRAWS, TAIL, S}, {"memory word at the end of the first packet", VARIANT, DRAWS, TAIL, M}, {"no word, one queue", CONTROL, DRAWS, .one = true}, {"no word, the CPU waits", waits, DRAWS, .cpu = true}, {"no word, same address", REFERENCE, DRAWS, .same = true}};
   const uint32_t count = m1 ? N(v) : 14; if (v[count - 1].kind != (m1 ? DRAWS : READS)) DIE("the list has changed");
   struct raw_mem a[2], a2[2], junk = raw_alloc(&r, BIG * 4, RAW_DATA), out = raw_alloc(&r, WORDS * 4, RAW_READBACK); for (int b = 0; b < 2; b++) { a[b] = raw_alloc(&r, (b ? BIG : WORDS) * 4, RAW_DATA); a2[b] = raw_alias(&r, &a[b], 0); }
   struct program first[2][VALUES], then[2][VALUES], reads[2][2]; static struct built *draws[2][2]; const struct program little = put(0, junk.va, 1, 1);
   for (uint32_t i = 0; i < VALUES; i++) for (int b = 0; b < 2; b++) { first[b][i] = put(0, a[b].va, 1 + i, b ? 64 : 512); then[b][i] = put(0, a2[b].va, 1 + i, 1); }
   for (int w = 0; w < 2; w++) for (int i = 0; i < 2; i++) { /* w: the one that reads the old words */
      const uint64_t at = i ? a2[0].va : a[0].va, to = w ? junk.va : out.va; reads[w][i] = get(at, to, WORDS); if (!m1) continue;
      struct pass p = pass(SIZE, to, 4); p.layers[p.layer_count++] = (struct layer){.grid = whole, .fragment = "rl_fget", .color = {0, 0, at, at >> 32}, .width = SIZE}; draws[w][i] = calloc(1, sizeof(struct built)); build_pass(&r, &p, draws[w][i]); }
   idle_build(); fill(&a[0], WORDS); fill(&a[1], BIG); settle(&idle); push(&q2, &idle, 1, 1, -1); kick(&q2); finish(); trace_read();
   struct count c[N(v)] = {0}; struct { uint64_t held, lost_held, blind; double least[2][2], most[2][2]; } m[N(v)] = {0}; uint32_t was[2][2] = {0}, order[N(v)]; for (uint32_t i = 0; i < count; i++) order[i] = i;
   for (const double stop = raw_now() + seconds; raw_now() < stop;) {
      for (uint32_t i = count - 1; i; i--) { const uint32_t x = rnd(i + 1), t = order[i]; order[i] = order[x]; order[x] = t; }
      for (uint32_t o = 0; o < count; o++) {
         const uint32_t i = order[o], b = v[i].big, words = b ? BIG : WORDS, kind = v[i].kind, d = rnd(2); const bool through = !v[i].same; struct raw_queue *const one = d ? &q2 : &q, *const two = v[i].one ? one : d ? &q : &q2; doing = v[i].name; uint32_t k, n; two_new(was[b], &k, &n); need_n = 0; struct job j;
         if (kind != STORES) { compute_to = two; if (kind == READS) { j = begin(); launch(&j, &reads[1][through], WORDS, 1); send_with(&j, 1, 1, 0); } else push(two, draws[1][through], 1, 1, -1); kick(two); finish(); trace_read(); need_n = 0; memset(out.cpu, 0, WORDS * 4); }
         compute_to = one; compute_flags = flag; j = begin(); launch(&j, &first[b][k], words, 1); send_with(&j, 1, 1, v[i].at == TAIL ? v[i].word : 0); compute_flags = 0; const double t0 = raw_now(); kick(one); if (v[i].cpu) wait_for(0);
         if (kind == DRAWS) { struct raw_render p = draws[0][through]->packet; p.pkt.ta_prior_render = p.pkt.frag_prior_render = 0; p.pkt.ta_prior_compute = p.pkt.frag_prior_compute = v[i].one; raw_push_render(two, &p); }
         else { compute_to = two; j = begin(); if (v[i].at == HEAD) enc_barrier(&r, &j.s, v[i].word); launch(&j, kind == READS ? &reads[0][through] : &then[b][n], words, 1); send_with(&j, v[i].names, 1, M); }
         if (v[i].one) kick(two); else kick_after(two, 0);
         compute_to = &q; wait_for(0); const double took = (raw_now() - t0) * 1e6; flush_and_look(&a[b], &little, words); const uint32_t last = kind == STORES ? n : k, *const got = out.cpu; uint32_t old = 0, none = 0;
         for (uint32_t p = 0; p < words; p++) { const uint32_t x = flushed_[p] ^ p; if (x != 1 + last) { if (kind == STORES && x == 1 + k) old++; else none++; } if (kind != STORES && got[p] != 1 + k) { if (got[p] - 1 < VALUES) old++; else none++; } }
         const bool bad = old || none; c[i].rounds[UNKNOWN]++; c[i].bad[UNKNOWN] += bad; c[i].stale += old; c[i].strange += none;
         if (gave_n != 2) m[i].blind++; else { const double gap = gave[1].us - gave[0].us; const bool held = gap > took / 2; m[i].held += held; m[i].lost_held += held && bad; double *const lo = &m[i].least[bad][held], *const hi = &m[i].most[bad][held]; if (!*hi || gap < *lo) *lo = gap; if (gap > *hi) *hi = gap; }
         settle(&idle);
      }
   }
   for (uint32_t from = 0, to; from < count; from = to) {
      static char more[N(v)][640]; const char *names[N(v)]; enum role roles[N(v)]; for (to = from; to < count && v[to].kind == v[from].kind; to++) { names[to - from] = v[to].name; roles[to - from] = v[to].role;
#define SPAN(l_, h_) m[to].least[l_][h_], m[to].most[l_][h_]
         snprintf(more[to - from], sizeof(more[0]), "\"rounds_held\":%llu,\"wrong_of_those\":%llu,\"rounds_without_events\":%llu,\"us_between_the_two\":{\"wrong\":[%.0f,%.0f],\"wrong_held\":[%.0f,%.0f],\"right\":[%.0f,%.0f],\"right_held\":[%.0f,%.0f]},", L(m[to].held), L(m[to].lost_held), L(m[to].blind), SPAN(1, 0), SPAN(1, 1), SPAN(0, 0), SPAN(0, 1)); }
#undef SPAN
      char setup[400]; snprintf(setup, sizeof(setup), "\"size\":%u,\"first\":\"compute stores\",\"second\":\"%s\",\"visible_completion\":%s%s%s", SIZE, second[v[from].kind], flag ? "true" : "false", *pair_ ? "," : "", pair_); per_case = more; report("R8 names", setup, names, roles, &c[from], to - from); per_case = NULL;
   }
}

/* ---- R8sizes: M1, why no later store is lost from 1 MB on ---- */
static void
r8_sizes(double seconds)
{
   /* Compute stores, then compute on another queue stores to the same words through a second address, no word: at 64 KB each round loses words, at 1 MB none (R8more, R8names), and the kernel does not hold the second packet back. Guess: the first packet leaves only some tens of KB in a cache,
    * the lines it stored last, and the second one pushes them out while it stores its first part, long before it comes to those lines itself. Then what counts is which part each stores, not the size. Or a packet that stored much leaves nothing at all behind.
    * Every round starts with BLANK in all of the buffer, written out by the memory word at both ends. Which 64-byte lines are lost is counted line by line. */
   if (r.info.hal_generation != 100) DIE("R8sizes is for the M1");
   if (!traced) DIE("R8sizes needs the kernel's events on file descriptor 3");
   two_queues(); const uint32_t M = enc_barrier_words(&r).strong_memory; enum { KB = 256, BIG = 1024 * KB, PIECE = 64 * KB, PIECES = BIG / PIECE, LINES = BIG / 16, BLANK = 0x51000000, SOME = 8 /* values */ }; enum { WHOLE, FORWARDS, BACKWARDS, READS };
   static const struct { const char *name; enum role role; uint16_t f_at, f_kb, s_at, s_kb; uint8_t how, from, to; /* addresses */ bool one, word; } v[] = {
      {"64 KB", CONTROL, 0, 64, 0, 64, .to = 1}, {"96 KB", CONTROL, 0, 96, 0, 96, .to = 1}, {"128 KB", CONTROL, 0, 128, 0, 128, .to = 1}, {"192 KB", CONTROL, 0, 192, 0, 192, .to = 1}, {"256 KB", CONTROL, 0, 256, 0, 256, .to = 1}, {"384 KB", CONTROL, 0, 384, 0, 384, .to = 1}, {"512 KB", CONTROL, 0, 512, 0, 512, .to = 1}, {"1 MB", CONTROL, 0, 1024, 0, 1024, .to = 1},
      {"64 KB, one queue", CONTROL, 0, 64, 0, 64, .to = 1, .one = true}, {"256 KB, one queue", CONTROL, 0, 256, 0, 256, .to = 1, .one = true}, {"1 MB, one queue", CONTROL, 0, 1024, 0, 1024, .to = 1, .one = true},
      {"1 MB, the second stores the last 64 KB only", CONTROL, 0, 1024, 960, 64, .to = 1}, {"1 MB, the second stores the first 64 KB only", CONTROL, 0, 1024, 0, 64, .to = 1}, {"the first stores the first 64 KB only, the second 1 MB", CONTROL, 0, 64, 0, 1024, .to = 1}, {"the first stores the last 64 KB only, the second 1 MB", CONTROL, 960, 64, 0, 1024, .to = 1},
      {"1 MB, the second in 16 launches, forwards", CONTROL, 0, 1024, 0, 1024, FORWARDS, .to = 1}, {"1 MB, the second in 16 launches, backwards", CONTROL, 0, 1024, 0, 1024, BACKWARDS, .to = 1},
      {"1 MB, the second reads the last 64 KB", CONTROL, 0, 1024, 960, 64, READS, .to = 1}, {"1 MB, the second reads the first 64 KB", CONTROL, 0, 1024, 0, 64, READS, .to = 1}, {"1 MB, the second reads all", CONTROL, 0, 1024, 0, 1024, READS, .to = 1},
      {"64 KB, addresses exchanged", CONTROL, 0, 64, 0, 64, .from = 1}, {"64 KB, a third address", CONTROL, 0, 64, 0, 64, .to = 2}, {"64 KB, a fourth address", CONTROL, 0, 64, 0, 64, .to = 3},
      {"1 MB, the second stores the last 64 KB only, memory word at the end of the first packet", VARIANT, 0, 1024, 960, 64, .to = 1, .word = true}, {"64 KB, same address", REFERENCE, 0, 64, 0, 64}};
   struct raw_mem a = raw_alloc(&r, BIG * 4, RAW_DATA), alias[4] = {a}, junk = raw_alloc(&r, BIG * 4, RAW_DATA), out = raw_alloc(&r, BIG * 4, RAW_READBACK); for (int i = 1; i < 4; i++) alias[i] = raw_alias(&r, &a, 0);
   static struct program first[N(v)][SOME], then[N(v)][PIECES][SOME]; const struct program little = put(0, junk.va, 1, 1), blank = put(0, a.va, BLANK, 1); struct program reads[N(v)];
   for (uint32_t i = 0; i < N(v); i++) { const uint64_t from = alias[v[i].from].va + v[i].f_at * 1024, to = alias[v[i].to].va + v[i].s_at * 1024; const bool pieces = v[i].how == FORWARDS || v[i].how == BACKWARDS; if (v[i].how == READS) reads[i] = get(to, out.va, v[i].s_kb * KB);
      for (uint32_t k = 0; k < SOME; k++) { first[i][k] = put(0, from, 1 + k, 64); for (uint32_t x = 0; x < (pieces ? PIECES : v[i].how == READS ? 0 : 1); x++) then[i][x][k] = put(0, to + x * PIECE * 4, 1 + k, 1); } }
   idle_build(); fill(&a, BIG); settle(&idle); struct count c[N(v)] = {0}; struct { uint64_t held, blind, ran; uint32_t least, most; } m[N(v)] = {0}; static uint32_t lost[N(v)][LINES]; uint32_t order[N(v)]; for (uint32_t i = 0; i < N(v); i++) order[i] = i, m[i].least = ~0u;
   for (const double stop = raw_now() + seconds; raw_now() < stop;) {
      for (uint32_t i = N(v) - 1; i; i--) { const uint32_t x = rnd(i + 1), t = order[i]; order[i] = order[x]; order[x] = t; }
      for (uint32_t o = 0; o < N(v); o++) {
         const uint32_t i = order[o], how = v[i].how, d = rnd(2), k = rnd(SOME), n = (k + 1 + rnd(SOME - 1)) % SOME, f_at = v[i].f_at * KB, s_at = v[i].s_at * KB, words = v[i].s_kb * KB; const bool stores = how != READS, pieces = how == FORWARDS || how == BACKWARDS; struct raw_queue *const one = d ? &q2 : &q, *const two = v[i].one ? one : d ? &q : &q2; doing = v[i].name; need_n = 0;
         compute_to = &q; struct job j = begin(); enc_barrier(&r, &j.s, M); launch(&j, &blank, BIG, 1); send_with(&j, 1, 1, M); kick(&q); finish(); trace_read(); need_n = 0;
         compute_to = one; j = begin(); launch(&j, &first[i][k], v[i].f_kb * KB, 1); send_with(&j, 1, 1, v[i].word ? M : 0); const double t0 = raw_now(); kick(one);
         compute_to = two; j = begin(); if (!stores) launch(&j, &reads[i], words, 1); else if (pieces) for (uint32_t x = 0; x < PIECES; x++) launch(&j, &then[i][how == BACKWARDS ? PIECES - 1 - x : x][n], PIECE, 1); else launch(&j, &then[i][0][n], words, 1); send_with(&j, 1, 1, M);
         if (v[i].one) kick(two); else kick_after(two, 0);
         m[i].ran += !finished(0); compute_to = &q; wait_for(0); const double took = (raw_now() - t0) * 1e6; flush_and_look(&a, &little, BIG);
         /* the second writer's words, but only those that the first one stored, too */
         uint32_t old = 0, none = 0; for (uint32_t t = 0; t < words; t++) {
            const uint32_t p = stores ? t : t * FACTOR & (words - 1), at = s_at + p, x = stores ? flushed_[at] : ((uint32_t *)out.cpu)[t] ^ p, older = stores ? (at - f_at) ^ (1 + k) : at ^ BLANK, newer = stores ? (pieces ? p % PIECE : p) ^ (1 + n) : (at - f_at) ^ (1 + k);
            if (x == newer) continue; if (at >= f_at && at < f_at + v[i].f_kb * KB && x == older) { old++; lost[i][at / 16]++; } else none++; }
         if (!stores) for (uint32_t p = 0; p < BIG; p++) none += flushed_[p] != (p ^ (1 + k)); /* the first writer's words must be there in the end */
         c[i].rounds[UNKNOWN]++; c[i].bad[UNKNOWN] += old || none; c[i].stale += old; c[i].strange += none; if (old < m[i].least) m[i].least = old; if (old > m[i].most) m[i].most = old;
         if (gave_n != 2) m[i].blind++; else m[i].held += gave[1].us - gave[0].us > took / 2;
         settle(&idle);
      }
   }
   static char more[N(v)][640]; const char *names[N(v)]; enum role roles[N(v)];
   for (uint32_t i = 0; i < N(v); i++) {
      names[i] = v[i].name; roles[i] = v[i].role; uint32_t ever = 0, always = 0, both = 0, part[16] = {0}, n = v[i].s_kb * 16, at = v[i].s_at * 16; for (uint32_t x = 0; x < n; x++) { const uint32_t w = lost[i][at + x]; ever += w != 0; always += w && w == c[i].rounds[UNKNOWN] * 16; both += w && lost[0][at + x]; part[x * 16 / n] += w != 0; }
      char list[128] = ""; for (uint32_t x = 0, w = 0; x < 16; x++) w += snprintf(list + w, sizeof(list) - w, "%s%u", x ? "," : "", part[x]);
      snprintf(more[i], sizeof(more[0]), "\"first_kb\":[%u,%u],\"second_kb\":[%u,%u],\"second\":\"%s\",\"rounds_held\":%llu,\"rounds_without_events\":%llu,\"rounds_first_ran_when_the_second_was_sent\":%llu,\"words_lost\":[%u,%u],\"lines_lost_ever\":%u,\"lines_lost_always\":%u,\"of_these_lost_in_the_first_case\":%u,\"lines_lost_by_sixteenths\":[%s],",
         v[i].f_at, v[i].f_at + v[i].f_kb, v[i].s_at, v[i].s_at + v[i].s_kb, v[i].how == READS ? "reads" : "stores", L(m[i].held), L(m[i].blind), L(m[i].ran), m[i].least == ~0u ? 0 : m[i].least, m[i].most, ever, always, both, list); }
   char setup[400]; snprintf(setup, sizeof(setup), "\"first\":\"compute stores\",\"kb_from_the_first_address\":[%lld,%lld,%lld],%s", (long long)(alias[1].va - a.va) / 1024, (long long)(alias[2].va - a.va) / 1024, (long long)(alias[3].va - a.va) / 1024, pair_);
   per_case = more; report("R8 sizes", setup, names, roles, c, N(v)); per_case = NULL;
}

/* ---- R8latestore: a store over old copies ---- */
static void
r8_late_store(double seconds)
{
   /* Memory holds "before". Queue 1 (q) reads one word of every line through the second address, slowly. Meanwhile compute on queue 2 stores "older" through the first address, and the next packet starts with a memory word. On the M1 and M4 a read there through the
    * second address sometimes finds "before" (R8late): old lines came in while the word passed. Here that packet stores "newer" through the second address instead. When all is over the CPU looks: every word stored must be "newer", every other one "older".
    * "Read, then store" does both in one packet, with no word between, and so tells for each round whether old lines were there. No time stamps: they would keep the two queues apart. */
   two_queues(); const struct barrier_words bw = enc_barrier_words(&r); const uint32_t M = bw.strong_memory; enum { SIZE = 256, WORDS = SIZE * SIZE, SPINS = 4, SPOTS = 4 }; enum { READ_ = 1, STORE_ = 2, HALF = 4, IDLE = 8 };
   if (r.info.hal_generation >= 300) raw_refuse(&r, "a memory word at the start of a packet that reaches earlier packets, which this test needs, and"); /* as R8late */
   static const struct { const char *name; enum role role; uint8_t what, words, weight; } v[] = {{"read, memory word", CONTROL, READ_, 1, 3}, {"read, memory word twice", VARIANT, READ_, 2, 1}, {"read, memory word, queue 1 idle", REFERENCE, READ_ | IDLE, 1, 1},
      {"store, memory word", VARIANT, STORE_, 1, 3}, {"store, memory word twice", VARIANT, STORE_, 2, 1}, {"read, then store, memory word in front of both", VARIANT, READ_ | STORE_, 1, 4},
      {"store to every second word, memory word", VARIANT, STORE_ | HALF, 1, 2}, {"read, then store to every second word, memory word in front of both", VARIANT, READ_ | STORE_ | HALF, 1, 3}, {"read, then store to every second word, memory word twice in front of both", VARIANT, READ_ | STORE_ | HALF, 2, 1},
      {"store, no word", CONTROL, STORE_, 0, 1}, {"store, memory word, queue 1 idle", REFERENCE, STORE_ | IDLE, 1, 1}}; enum { LAST = 2 }; /* a group of their own: that the test can see a lost store is one thing, that old lines were there another */
   struct raw_mem a = raw_alloc(&r, WORDS * 4, RAW_DATA), a2 = raw_alias(&r, &a, 0), out = raw_alloc(&r, WORDS * 4, RAW_READBACK), junk = raw_alloc(&r, WORDS * 4, RAW_DATA);
   struct program before_[VALUES], older[VALUES], newer[2][VALUES], loop[SPINS][SPOTS]; const struct program little = put(0, junk.va, 1, 1), read = get(a2.va, out.va, WORDS), load = get(a2.va, junk.va, WORDS); idle_build(); fill(&a, WORDS);
   for (uint32_t i = 0; i < VALUES; i++) { before_[i] = put(0, a.va, 1 + i, 1); older[i] = put(0, a.va, 1 + i, 1 + rnd(32)); for (uint32_t h = 0; h < 2; h++) newer[h][i] = enc_program(&r, pass_shader(&r, "put"), (uint64_t[]){a2.va, 1 + i, 1 + rnd(16), 1 + h}, 4); }
   for (uint32_t s = 0; s < SPINS; s++) for (uint32_t o = 0; o < SPOTS; o++) loop[s][o] = enc_program(&r, pass_shader(&r, "get"), (uint64_t[]){a2.va + 4 * (5 * o), junk.va, (uint64_t[]){20, 80, 300, 1000}[s], (uint32_t)(FACTOR << 4) | (uint64_t)(WORDS - 1) << 32}, 4); /* as in R8late; words 0, 5, 10 and 15 of a line */
   struct count c[N(v)] = {0}; struct { uint64_t read_old, read_old_words, read_other, lost, lost_of_those, older_on_top, before, other; } m[N(v)] = {0}; settle(&idle);
   for (const double stop = raw_now() + seconds; raw_now() < stop;) for (uint32_t i = 0; i < N(v); i++) for (uint32_t w = 0; w < v[i].weight; w++) {
      doing = v[i].name; const uint32_t what = v[i].what; uint32_t b, k, n; b = rnd(VALUES); do k = rnd(VALUES); while (k == b); do n = rnd(VALUES); while (n == b || n == k); const struct program *const l = &loop[rnd(SPINS)][rnd(SPOTS)];
      need_n = 0; compute_to = &q2; struct job j = begin(); enc_barrier(&r, &j.s, M); launch(&j, &before_[b], WORDS, 1); enc_barrier(&r, &j.s, M); send_with(&j, 1, 1, M); if (what & IDLE) { j = begin(); launch(&j, &load, WORDS, 1); send_with(&j, 1, 1, 0); } kick(&q2); finish(); need_n = 0;
      const uint32_t way = what & IDLE ? 4 : rnd(4);
#define LOOP() do { compute_to = &q; struct job x = begin(); launch(&x, l, WORDS / 16, 1); send_with(&x, 0, 0, 0); kick(&q); compute_to = &q2; } while (0)
      if (way > 0 && way < 4) LOOP();
      if (way == 2 || way == 3) spin(rnd(way == 2 ? 40 : 300));
      j = begin(); launch(&j, &older[k], WORDS, 1); send_with(&j, 1, 1, 0);
      j = begin(); for (uint32_t x = 0; x < v[i].words; x++) enc_barrier(&r, &j.s, M); if (what & READ_) launch(&j, &read, WORDS, 1); if (what & STORE_) launch(&j, &newer[what & HALF ? 1 : 0][n], what & HALF ? WORDS / 2 : WORDS, 1); send_with(&j, 1, 1, M); kick(&q2);
      if (!way) { spin(rnd(60)); LOOP(); }
#undef LOOP
      finish(); compute_to = &q; flush_and_look(&a, &little, WORDS); const uint32_t *got = out.cpu; uint32_t old = 0, strange = 0, top = 0, was = 0, other = 0;
      if (what & READ_) for (uint32_t o = 0; o < WORDS; o++) { const uint32_t p = o * FACTOR & (WORDS - 1), y = got[o]; /* what the word was made from */ if (y == 1 + b) old++; else if (y != 1 + k && !(what & STORE_ && y == 1 + n && !(what & HALF && p & 1))) strange++; }
      for (uint32_t p = 0; p < WORDS; p++) { const uint32_t x = flushed_[p] ^ p; const bool new_ = what & STORE_ && !(what & HALF && p & 1); if (x == 1 + (new_ ? n : k)) continue; if (x == 1 + b) was++; else if (x == 1 + k) top++; else other++; }
      const bool lost = top || was || other, wrong = what & STORE_ ? lost || strange : old || strange || lost;
      c[i].rounds[UNKNOWN]++; c[i].bad[UNKNOWN] += wrong; c[i].stale += what & STORE_ ? top + was : old; c[i].strange += strange + other; m[i].read_old += old != 0; m[i].read_old_words += old; m[i].read_other += strange != 0; m[i].lost += lost; m[i].lost_of_those += lost && old; m[i].older_on_top += top; m[i].before += was; m[i].other += other; settle(&idle);
   }
   static char more[N(v)][640]; const char *names[N(v)]; enum role roles[N(v)];
   for (uint32_t i = 0; i < N(v); i++) { names[i] = v[i].name; roles[i] = v[i].role; snprintf(more[i], sizeof(more[0]), "\"rounds_read_old\":%llu,\"words_read_old\":%llu,\"rounds_read_otherwise\":%llu,\"rounds_memory_wrong\":%llu,\"memory_wrong_where_read_old\":%llu,\"words_older_on_top\":%llu,\"words_as_before\":%llu,\"words_otherwise\":%llu,", L(m[i].read_old), L(m[i].read_old_words), L(m[i].read_other), L(m[i].lost), L(m[i].lost_of_those), L(m[i].older_on_top), L(m[i].before), L(m[i].other)); }
   char setup[200]; snprintf(setup, sizeof(setup), "\"words\":%u,%s", WORDS, pair_); per_case = more; report("R8 late store", setup, names, roles, c, N(v) - LAST); per_case = more + N(v) - LAST; report("R8 late store", setup, names + N(v) - LAST, roles + N(v) - LAST, c + N(v) - LAST, LAST); per_case = NULL;
}

/* ---- R8args: arguments fetched from the lines of x, behind the CPU's wait ---- */
static void
launch_counts(struct job *j, const struct program *p, uint64_t counts) /* 64 threads for each workgroup; how many of those, memory tells */
{
   struct launch l = launch_defaults(&r, (uint32_t[]){0, 0, 0}, (uint32_t[]){64, 1, 1}); l.indirect_va = counts; enc_launch(&r, &j->s, p, &l); if (need_n == N(need)) DIE("too many launches");
   if (!enc_resources(&r, p, &l, &need[need_n])) return;
   for (uint32_t i = j->first; i < need_n; i++) if (!memcmp(&need[i], &need[need_n], sizeof(need[0]))) return;
   need_n++;
}
static void
r8_args(double seconds)
{
   /* Words 0 to 2 of each line are the counts of a launch, 1, 1, 1, and never change. Words 8 to 15 are x. First a packet fetches the counts and reads x, both through the second address, so both units have seen the old line. Then x is stored through the first address,
    * and the CPU waits for that. The kick sent after the wait fetches the counts through the second address again, sends the weak word and reads x there. If the fetch brings the old line along, x is old.
    * Can a fetch of counts bring old lines at all? Two more cases let queue 2 do nothing else through the second address while x is stored. */
   if (!r.indirect) raw_refuse(&r, "a launch that reads its counts from memory");
   const struct barrier_words bw = enc_barrier_words(&r); const uint32_t M = bw.strong_memory; enum { LINES = 256, WORDS = 16 * LINES, BEFORE = 32 }; enum { NOWHERE, BESIDE, ELSEWHERE }; static const char *const by[] = {"compute", "stores of fragment shaders"};
   const struct { const char *name; enum role role; bool cpu, first; uint8_t from; uint32_t head, between; bool beside; } v[] = {{"all through the first address, the CPU waits, arguments beside x, weak word, read x", REFERENCE, true, true, BESIDE, 0, bw.weak},
      {"the GPU waits, arguments beside x, weak word, read x", CONTROL, false, false, BESIDE, 0, bw.weak}, {"the GPU waits, no arguments, read x", CONTROL, false, false, NOWHERE}, {"the GPU waits, memory word, arguments beside x, weak word, read x", VARIANT, false, false, BESIDE, M, bw.weak},
      {"the CPU waits, no arguments, read x", VARIANT, true, false, NOWHERE}, {"the CPU waits, arguments from other memory, weak word, read x", VARIANT, true, false, ELSEWHERE, 0, bw.weak},
      {"the CPU waits, arguments beside x, weak word, read x", VARIANT, true, false, BESIDE, 0, bw.weak}, {"the CPU waits, arguments beside x, memory word, read x", VARIANT, true, false, BESIDE, 0, M},
      {"queue 2 fetches arguments beside x meanwhile, the GPU waits, memory word, read x", VARIANT, false, false, NOWHERE, M, 0, true}, {"queue 2 fetches arguments beside x meanwhile, the CPU waits for the writer, read x", VARIANT, true, false, NOWHERE, 0, 0, true}};
   two_queues(); struct raw_mem a = raw_alloc(&r, WORDS * 4, RAW_DATA), a2 = raw_alias(&r, &a, 0), far = raw_alloc(&r, WORDS * 4, RAW_DATA), ta_ = raw_alloc(&r, WORDS * 4, RAW_DATA), out = raw_alloc(&r, WORDS * 4, RAW_READBACK), junk = raw_alloc(&r, WORDS * 4, RAW_DATA), seen = raw_alloc(&r, 4096, RAW_READBACK);
   struct program X[VALUES][8], B[VALUES][8], count_ = enc_program(&r, pass_shader(&r, "tally"), (uint64_t[]){seen.va, 1}, 2), other_ = enc_program(&r, pass_shader(&r, "tally"), (uint64_t[]){seen.va + 1024, 20}, 2), read[2] = {get(a2.va, out.va, WORDS), get(a.va, out.va, WORDS)}, load = get(a2.va, junk.va, WORDS); struct built *F[VALUES]; idle_build();
   for (uint32_t p = 0; p < WORDS; p++) ((uint32_t *)a.cpu)[p] = ((uint32_t *)far.cpu)[p] = 1;
   for (uint32_t i = 0; i < VALUES; i++) {
      for (uint32_t x = 0; x < 8; x++) { X[i][x] = enc_program(&r, pass_shader(&r, "put"), (uint64_t[]){a.va + 4 * (8 + x), 1 + i, 1, 16}, 4); B[i][x] = enc_program(&r, pass_shader(&r, "put"), (uint64_t[]){a.va + 4 * (8 + x), BEFORE + i, 1, 16}, 4); }
      const uint64_t to = a.va + 32; struct pass p = pass(8, ta_.va, 4); p.target.h = LINES; p.target.pitch = 64; p.layers[p.layer_count++] = (struct layer){.grid = whole, .fragment = "rl_fput", .color = {1 + i, 1 << rnd(6), to, to >> 32}, .width = 16}; F[i] = calloc(1, sizeof(struct built)); build_pass(&r, &p, F[i]);
   }
   struct count c[2][N(v)] = {0}; uint64_t miscounted[2][N(v)] = {0}, ran[2][N(v)] = {0}; settle(&idle); volatile uint32_t *const total = seen.cpu;
#define COUNTS(p_, va_) do { for (uint32_t x_ = 0; x_ < LINES; x_++) launch_counts(&j, p_, (va_) + 64 * x_); } while (0)
   for (const double stop = raw_now() + seconds; raw_now() < stop;) for (uint32_t s = 0; s < 2; s++) for (uint32_t i = 0; i < N(v); i++) {
      doing = v[i].name; const uint32_t b = rnd(VALUES), k = rnd(VALUES); const uint32_t start = *total;
      need_n = 0; struct job j = begin(); for (uint32_t x = 0; x < 8; x++) launch(&j, &B[b][x], LINES, 1); send_with(&j, 1, 1, M); kick(&q); finish(); need_n = 0;
      j = begin(); enc_barrier(&r, &j.s, M); COUNTS(&count_, a2.va); launch(&j, &load, WORDS, 1); send_with(&j, 1, 1, 0); kick(&q); finish(); need_n = 0; /* both units have the old lines */
      if (v[i].beside) { j = begin(); for (int n = 0; n < 4; n++) COUNTS(&other_, a2.va); compute_to = &q2; send_with(&j, 0, 0, 0); kick(&q2); compute_to = &q; if (rnd(4)) spin(rnd(200)); }
      if (s) RENDER_(F[k]); else { j = begin(); for (uint32_t x = 0; x < 8; x++) launch(&j, &X[k][x], LINES, 1); send_with(&j, 1, 1, 0); }
      if (v[i].cpu) { kick(&q); wait_for(kicks - 1); ran[s][i] += v[i].beside && !finished(0); }
      j = begin(); if (v[i].head) enc_barrier(&r, &j.s, v[i].head); if (v[i].from) COUNTS(&count_, v[i].from == ELSEWHERE ? far.va : v[i].first ? a.va : a2.va); if (v[i].between) enc_barrier(&r, &j.s, v[i].between);
      launch(&j, &read[v[i].first], WORDS, 1); send_with(&j, 1, 1, M); kick(&q); finish(); trace_read(); miscounted[s][i] += *total - start != LINES * 64 * (v[i].from ? 2 : 1);
      const uint32_t *got = out.cpu; uint32_t old = 0, strange = 0; for (uint32_t o = 0; o < WORDS; o++) { const uint32_t p = o * FACTOR & (WORDS - 1), line = p & ~15u, x = got[o] ^ p; if (!(p & 8)) { strange += x != 1; continue; } if (x == ((s ? line | (p & 7) : line) ^ (1 + k))) continue; if (x == (line ^ (BEFORE + b))) old++; else strange++; }
      c[s][i].rounds[UNKNOWN]++; c[s][i].bad[UNKNOWN] += old || strange; c[s][i].stale += old; c[s][i].strange += strange; settle(&idle);
   }
#undef COUNTS
   for (uint32_t s = 0; s < 2; s++) { static char more[N(v)][640]; const char *names[N(v)]; enum role roles[N(v)]; for (uint32_t i = 0; i < N(v); i++) { names[i] = v[i].name; roles[i] = v[i].role; snprintf(more[i], sizeof(more[0]), "\"rounds_miscounted\":%llu,\"rounds_queue_2_still_ran\":%lld,", L(miscounted[s][i]), v[i].beside && v[i].cpu ? (long long)ran[s][i] : -1ll); }
      char setup[256]; snprintf(setup, sizeof(setup), "\"lines\":%u,\"writer\":\"%s\",%s", LINES, by[s], pair_); per_case = more; report("R8 args", setup, names, roles, c[s], N(v)); per_case = NULL; }
}

/* ---- R8argsmet: the write lands while another queue fetches the counts ---- */
static void
r8_args_met(double seconds)
{
   /* Lines as in R8args: words 0 to 2 are the counts of a launch, the rest is x. Compute on queue 1 replaces all of it through the first address, counts included: 1 workgroup before, 3 after. Meanwhile queue 2 fetches every count four times over through the second address and does
    * nothing else there. Each pass adds up its threads, so it tells how many of its 256 lines were new. A pass with some of both was "cut": fetches went on before and after the write landed. Then queue 1 sends the memory word and reads x, or fetches the counts, through the second address.
    * The same with queue 2 reading the counts in a shader: reads bring old lines back on the M1 and M4 (LATE_FILLS), so that is the control. On HAL300 the word stands at the end of the writer's packet, as one behind it does not reach the write; there reads bring nothing back and that row cannot fail. */
   if (!r.indirect) raw_refuse(&r, "a launch that reads its counts from memory");
   const uint32_t M = enc_barrier_words(&r).strong_memory; const bool own = r.info.hal_generation >= 300; enum { LINES = 256, WORDS = 16 * LINES, PASSES = 4, BEFORE = 1, AFTER = 3, SLOT = 16 /* words between two sums */ }; enum { NOBODY, FETCHES, READS };
   const struct { const char *name; enum role role; uint8_t beside, words, weight; bool counts, cpu; } v[] = {{"queue 2 fetches counts, memory word, read x", VARIANT, FETCHES, 1, 4}, {"queue 2 fetches counts, memory word, fetch the counts", VARIANT, FETCHES, 1, 3, true}, {"queue 2 reads the counts, memory word, read x", own ? VARIANT : CONTROL, READS, 1, 3},
      {"queue 2 reads the counts, memory word, fetch the counts", VARIANT, READS, 1, 3, true}, {"queue 2 fetches counts, memory word twice, read x", VARIANT, FETCHES, 2, 1}, {"queue 2 fetches counts, the CPU waits for the writer, no word, read x", VARIANT, FETCHES, 0, 2, .cpu = true},
      {"queue 2 fetches counts, no word, read x", CONTROL, FETCHES, 0, 1}, {"queue 2 fetches counts, no word, fetch the counts", CONTROL, FETCHES, 0, 1, true}, {"queue 2 idle, memory word, read x", REFERENCE, NOBODY, 1, 1}, {"queue 2 idle, memory word, fetch the counts", REFERENCE, NOBODY, 1, 1, true}};
   two_queues(); struct raw_mem a = raw_alloc(&r, WORDS * 4, RAW_DATA), a2 = raw_alias(&r, &a, 0), from = raw_alloc(&r, 2 * VALUES * WORDS * 4, RAW_DATA), out = raw_alloc(&r, WORDS * 4, RAW_READBACK), junk = raw_alloc(&r, WORDS * 4, RAW_DATA), sums = raw_alloc(&r, 4096, RAW_READBACK), beside = raw_alloc(&r, PASSES * LINES * 4, RAW_READBACK);
#define WANT(new_, v_, p_) (((p_) & 15) == 0 ? (new_) ? AFTER : BEFORE : ((p_) & 15) < 8 ? 1 : (p_) ^ ((new_) ? 64 + (v_) : 32 + (v_)))
   struct program copy[2][VALUES], pass_[PASSES], look[4][PASSES]; const struct program mine = enc_program(&r, pass_shader(&r, "tally"), (uint64_t[]){sums.va + 4 * SLOT * PASSES, 1}, 2), prime = enc_program(&r, pass_shader(&r, "tally"), (uint64_t[]){sums.va + 4 * SLOT * (PASSES + 1), 1}, 2), read = get(a2.va, out.va, WORDS), load = get(a2.va, junk.va, WORDS); idle_build();
   for (uint32_t n = 0; n < 2; n++) for (uint32_t i = 0; i < VALUES; i++) { const uint32_t at = (n * VALUES + i) * WORDS; for (uint32_t o = 0; o < WORDS; o++) { const uint32_t p = o * FACTOR & (WORDS - 1); ((uint32_t *)from.cpu)[at + p] = WANT(n, i, o) ^ p; } copy[n][i] = get(from.va + 4 * at, a.va, WORDS); } /* "get" stores p ^ word p as word o, p = o * FACTOR */
   for (uint32_t p = 0; p < PASSES; p++) { pass_[p] = enc_program(&r, pass_shader(&r, "tally"), (uint64_t[]){sums.va + 4 * SLOT * p, 20}, 2); for (uint32_t s = 0; s < 4; s++) look[s][p] = enc_program(&r, pass_shader(&r, "get"), (uint64_t[]){a2.va, beside.va + 4 * LINES * p, (uint64_t[]){20, 80, 300, 1000}[s] * (1 + p), (uint32_t)(FACTOR << 4) | (uint64_t)(WORDS - 1) << 32}, 4); }
   struct count c[N(v)] = {0}; struct { uint64_t cut, wrong_cut, both, wrong_both, all_old, all_new, back, back_lines, odd; } m[N(v)] = {0}; volatile uint32_t *const sum = sums.cpu; settle(&idle);
   for (uint32_t x = 0; x < LINES; x++) for (uint32_t w = 0; w < 3; w++) ((uint32_t *)a.cpu)[16 * x + w] = 1; /* before the first launch from there */ __atomic_thread_fence(__ATOMIC_SEQ_CST);
#define COUNTS(p_, va_) do { for (uint32_t x_ = 0; x_ < LINES; x_++) launch_counts(&j, p_, (va_) + 64 * x_); } while (0)
#define BESIDE(how_, s_) do { j = begin(); for (uint32_t p = 0; p < PASSES; p++) if ((how_) == FETCHES) COUNTS(&pass_[p], a2.va); else launch(&j, &look[s_][p], LINES, 1); compute_to = &q2; send_with(&j, 0, 0, 0); kick(&q2); compute_to = &q; } while (0)
   double lasts[2][4]; for (uint32_t h = 0; h < 2; h++) for (uint32_t s = 0; s < 4; s++) { lasts[h][s] = 1; for (int t = 0; t < 4; t++) { need_n = 0; struct job j; const double t0 = raw_now(); BESIDE(FETCHES + h, s); finish(); const double took = raw_now() - t0; if (took < lasts[h][s]) lasts[h][s] = took; } }
   for (const double stop = raw_now() + seconds; raw_now() < stop;) for (uint32_t i = 0; i < N(v); i++) for (uint32_t w = 0; w < v[i].weight; w++) {
      doing = v[i].name; const uint32_t b = rnd(VALUES), k = rnd(VALUES), s = rnd(4), how = v[i].beside; need_n = 0; struct job j = begin(); launch(&j, &copy[0][b], WORDS, 1); send_with(&j, 1, 1, M); kick(&q); finish(); need_n = 0;
      j = begin(); enc_barrier(&r, &j.s, M); COUNTS(&prime, a2.va); launch(&j, &load, WORDS, 1); send_with(&j, 1, 1, 0); kick(&q); finish(); need_n = 0; /* both units have the old lines */
      uint32_t start[PASSES + 1]; for (uint32_t p = 0; p <= PASSES; p++) start[p] = sum[SLOT * p]; if (how == READS) memset(beside.cpu, 0, PASSES * LINES * 4); __atomic_thread_fence(__ATOMIC_SEQ_CST);
      if (how) { BESIDE(how, s); if (rnd(8)) spin(rnd(1 + (uint32_t)(lasts[how - FETCHES][s] * 1e6))); }
      j = begin(); launch(&j, &copy[1][k], WORDS, 1); for (uint32_t x = 1; own && x < v[i].words; x++) enc_barrier(&r, &j.s, M); send_with(&j, 1, 1, own && v[i].words ? M : 0); if (v[i].cpu) { kick(&q); wait_for(kicks - 1); }
      j = begin(); for (uint32_t x = 0; !own && x < v[i].words; x++) enc_barrier(&r, &j.s, M); if (v[i].counts) COUNTS(&mine, a2.va); else launch(&j, &read, WORDS, 1); send_with(&j, 1, 1, M); kick(&q); finish(); trace_read();
      uint32_t old = 0, strange = 0; if (v[i].counts) { const uint32_t t = sum[SLOT * PASSES] - start[PASSES], n = t / 64; if (t % 64 || n > AFTER * LINES || n < BEFORE * LINES || (AFTER * LINES - n) % (AFTER - BEFORE)) strange++; else old = (AFTER * LINES - n) / (AFTER - BEFORE); }
      else for (uint32_t o = 0; o < WORDS; o++) { const uint32_t p = o * FACTOR & (WORDS - 1), x = ((uint32_t *)out.cpu)[o] ^ p; if (x == WANT(1, k, p)) continue; if (x == WANT(0, b, p)) old++; else strange++; }
      const bool wrong = old || strange; c[i].rounds[UNKNOWN]++; c[i].bad[UNKNOWN] += wrong; c[i].stale += old; c[i].strange += strange;
      if (how) {
         bool cut = false, odd = false; uint32_t fresh = 0, back = 0; for (uint32_t p = 0; p < PASSES; p++) { uint32_t n = 0; if (how == FETCHES) { const uint32_t t = sum[SLOT * p] - start[p], g = t / 64; if (t % 64 || g > AFTER * LINES || g < BEFORE * LINES || (g - BEFORE * LINES) % (AFTER - BEFORE)) { odd = true; continue; } n = (g - BEFORE * LINES) / (AFTER - BEFORE); }
            else for (uint32_t x = 0; x < LINES; x++) { const uint32_t y = ((uint32_t *)beside.cpu)[LINES * p + x] ^ (x * (FACTOR << 4) & (WORDS - 1)); n += y == AFTER; odd |= y != AFTER && y != BEFORE; }
            if (cut) back += LINES - n; cut |= n && n < LINES; fresh += n; }
         m[i].odd += odd; m[i].cut += cut; m[i].wrong_cut += cut && wrong; const bool both = fresh && fresh < PASSES * LINES; m[i].both += both; m[i].wrong_both += both && wrong; m[i].all_old += !fresh; m[i].all_new += fresh == PASSES * LINES; m[i].back += back != 0; m[i].back_lines += back;
      }
      settle(&idle);
   }
#undef BESIDE
#undef COUNTS
#undef WANT
   static char more[N(v)][640]; const char *names[N(v)]; enum role roles[N(v)];
   for (uint32_t i = 0; i < N(v); i++) { names[i] = v[i].name; roles[i] = v[i].role; snprintf(more[i], sizeof(more[0]), "\"rounds_cut\":%llu,\"wrong_of_cut\":%llu,\"rounds_queue_2_met_old_and_new\":%llu,\"wrong_of_old_and_new\":%llu,\"rounds_queue_2_all_old\":%llu,\"rounds_queue_2_all_new\":%llu,\"rounds_old_again_after_a_cut\":%llu,\"lines_old_again\":%llu,\"rounds_queue_2_odd\":%llu,",
      L(m[i].cut), L(m[i].wrong_cut), L(m[i].both), L(m[i].wrong_both), L(m[i].all_old), L(m[i].all_new), L(m[i].back), L(m[i].back_lines), L(m[i].odd)); }
   char setup[400]; snprintf(setup, sizeof(setup), "\"lines\":%u,\"passes\":%u,\"memory_word\":\"%s\",\"us_queue_2_fetches\":%.0f,\"us_queue_2_reads\":[%.0f,%.0f],%s", LINES, PASSES, own ? "at the end of the writer's packet" : "at the start of the reader's packet", lasts[0][0] * 1e6, lasts[1][0] * 1e6, lasts[1][3] * 1e6, pair_);
   per_case = more; report("R8 args met", setup, names, roles, c, N(v)); per_case = NULL;
}

#undef RENDER_
#undef PIXELS

/* ---- R8late: does a read through a second address that is under way when a render's tiles land bring the old pixels back? ---- */
static void
r8_late(double seconds, uint32_t size)
{
   /* Queue 1 (q) reads one word of every line through the second address, slowly, so that some of its reads are under way at any moment. Queue 2 (q2) writes, by a
    * render or by compute, and a packet that waits for that reads everything through the second address. Before each round the caches are emptied. */
   two_queues();
   const struct barrier_words bw = enc_barrier_words(&r); enum { OTHER_PIXELS, SAME_PIXELS, PADDING, NEAR, SPINS = 4, SPOTS = 4 }; enum { NOTHING, ONCE, TWICE };
   static const char *const near[NEAR] = {"other pixels of the same lines", "the same pixels", "memory beside the target, in the same lines"};
   static const struct { const char *name; enum role role; bool tiles, idle; uint32_t words, weight; } v[] = {{"tiles, no word", VARIANT, true, false, NOTHING, 3}, {"tiles, memory word", VARIANT, true, false, ONCE, 2}, {"tiles, memory word twice", VARIANT, true, false, TWICE, 1}, {"tiles, no word, queue 1 idle", REFERENCE, true, true, NOTHING, 1},
      {"compute, memory word", CONTROL, false, false, ONCE, 3}, {"compute, memory word twice", VARIANT, false, false, TWICE, 1}, {"compute, memory word, queue 1 idle", REFERENCE, false, true, ONCE, 1}};
   if (r.info.hal_generation >= 300) raw_refuse(&r, "a memory word at the start of a packet that reaches earlier packets, which this test needs, and"); /* compute would fail with queue 1 idle, too */
   if (size > 1024) DIE("at most 1024"); enum { W = 8, H = 1024, TALL = 16 * H }; /* PADDING: a target 8 pixels wide with 16 to the row: half of every line is target */
   enum { BEFORE, INSIDE, ACROSS, AFTER, WHENS }; struct { uint64_t rounds, wrong, words, strange, both, wrong_both, when[WHENS], wrong_when[WHENS]; } c[NEAR][N(v)] = {0}; struct raw_mem a[2], a2[2], out, again, loop, loop_out; uint32_t words[2] = {size * size, TALL}, last[2] = {0, 0};
   for (int t = 0; t < 2; t++) { a[t] = raw_alloc(&r, words[t] * 4, RAW_DATA); a2[t] = raw_alias(&r, &a[t], 0); for (uint32_t i = 0; i < words[t]; i++) ((uint32_t *)a[t].cpu)[i] = t && i % 16 >= W ? UNTOUCHED : 1; }
   /* With a time stamp owed to user space the kernel holds a later compute packet back on the CPU, unless that packet says that it does not read it: then nothing overlaps. */
   const bool stamps = r.info.feat_compat & DRM_AURORA_FEAT_COMPUTE_NO_QUERY_ACCESS; if (stamps) compute_flags = DRM_AURORA_COMPUTE_NO_QUERY_ACCESS;
   const uint32_t most = words[0] > TALL ? words[0] : TALL; out = raw_alloc(&r, most * 4, RAW_READBACK); again = raw_alloc(&r, most * 4, RAW_READBACK); loop = raw_alloc(&r, most / 4, RAW_DATA); loop_out = raw_alloc(&r, most / 4, RAW_READBACK);
   static struct built *T[2][VALUES]; struct program C[2][VALUES][W], read[2], check_[2], L_[NEAR][SPINS][SPOTS], copy[2]; idle_build();
   for (uint32_t i = 0; i < VALUES; i++) {
      T[0][i] = writer(size, 4, a[0].va, 1 + i, i % 3, 0); T[1][i] = calloc(1, sizeof(struct built)); struct pass p = pass(W, a[1].va, 4); p.target.h = H; p.target.pitch = 64; p.layers[p.layer_count++] = (struct layer){.grid = whole, .color = {1 + i, 1 + i, 1 + i, 1 + i}}; if (i & 1) p.layers[p.layer_count++] = (struct layer){.grid = {1, 0, 0, H - 32, 0, 0, 32, 32}, .fragment = "rl_slow", .color = {1 + i, 100 + rnd(3000)}}; build_pass(&r, &p, T[1][i]);
      C[0][i][0] = put(0, a[0].va, 1 + i, 1 + rnd(32)); for (uint32_t x = 0; x < W; x++) C[1][i][x] = enc_program(&r, pass_shader(&r, "put"), (uint64_t[]){a[1].va + 4 * x, 1 + i, 1 + rnd(200), 16}, 4);
   }
   for (int t = 0; t < 2; t++) read[t] = get(a2[t].va, out.va, words[t]), check_[t] = get(a2[t].va, again.va, words[t]), copy[t] = get(loop.va, loop_out.va, words[t] / 16);
   for (uint32_t g = 0; g < NEAR; g++) for (uint32_t s = 0; s < SPINS; s++) for (uint32_t o = 0; o < SPOTS; o++) { const uint32_t t = g == PADDING, at = g == OTHER_PIXELS ? 1 + 4 * o : g == SAME_PIXELS ? 4 * o : W + 2 * o; /* thread i reads the word at of line i * FACTOR */
      L_[g][s][o] = enc_program(&r, pass_shader(&r, "get"), (uint64_t[]){a2[t].va + 4 * at, loop.va, (uint64_t[]){20, 80, 300, 1000}[s] * (words[t] < 65536 ? 65536 / words[t] : 1), (uint32_t)(FACTOR << 4) | (uint64_t)(words[t] - 1) << 32}, 4); }
#define WAS(t, tiles, v_, p) ((tiles) ? (v_) : (t) ? ((p) & ~15u) ^ (v_) : (p) ^ (v_))
   bool was_tiles[2] = {true, true}; settle(&idle); uint64_t cycle = 0; const double stop = raw_now() + seconds;
   for (; raw_now() < stop; cycle++) for (uint32_t i = 0; i < N(v); i++) for (uint32_t n = 0; n < v[i].weight; n++) for (uint32_t g = 0; g < NEAR; g++) {
      doing = v[i].name; const uint32_t t = g == PADDING, w = words[t]; const bool tm = stamps && cycle & 1; uint32_t k = rnd(VALUES - 1); k += k >= last[t]; memset(ts.cpu, 0, 128); volatile uint64_t *const at = (uint64_t *)ts.cpu;
      need_n = 0; compute_to = &q2; struct job j = begin(); enc_barrier(&r, &j.s, bw.strong_memory); enc_barrier(&r, &j.s, bw.strong_memory); if (v[i].idle) launch(&j, &check_[t], w, 1); /* old words in the cache */ send_with(&j, 1, 1, v[i].idle ? 0 : bw.strong_memory); kick(&q2); finish(); need_n = 0;
      const uint32_t way = rnd(4); const uint32_t spot = rnd(SPOTS); const struct program *l = &L_[g][rnd(SPINS)][spot];
#define LOOP() do { if (!v[i].idle) { compute_to = &q; struct job x = begin(); launch(&x, l, w / 16, 1); compute_stamp = tm ? ts.va + 64 : 0; send_with(&x, 0, 0, 0); compute_stamp = 0; kick(&q); } } while (0)
      if (way) LOOP();
      if (way > 1) spin(rnd(way == 2 ? 40 : 300));
      if (v[i].tiles) { struct raw_render p = T[t][k]->packet; p.pkt.ta_prior_render = p.pkt.frag_prior_render = p.pkt.ta_prior_compute = p.pkt.frag_prior_compute = 1; if (tm) p.times = (struct drm_aurora_sub_timestamps){.frag_start_va = ts.va + 16, .frag_end_va = ts.va + 24}; raw_push_render(&q2, &p); }
      else { compute_to = &q2; j = begin(); for (uint32_t x = 0; x < (t ? W : 1); x++) launch(&j, &C[t][k][x], t ? H : w, 1); compute_stamp = tm ? ts.va + 16 : 0; send_with(&j, 1, 1, 0); compute_stamp = 0; }
      compute_to = &q2; j = begin(); for (uint32_t x = 0; x < v[i].words; x++) enc_barrier(&r, &j.s, bw.strong_memory); launch(&j, &read[t], w, 1); send_with(&j, 1, 1, bw.strong_memory); kick(&q2);
      if (!way) { spin(rnd(60)); LOOP(); }
      finish(); need_n = 0; compute_to = &q2; j = begin(); enc_barrier(&r, &j.s, bw.strong_memory); enc_barrier(&r, &j.s, bw.strong_memory); launch(&j, &check_[t], w, 1); launch(&j, &copy[t], w / 16, 1); send_with(&j, 1, 1, bw.strong_memory); kick(&q2); finish(); trace_read(); compute_to = &q;
      const uint32_t *got = out.cpu, *late = again.cpu, *lo = loop_out.cpu; uint32_t stale = 0, strange = 0, lost = 0, first = 0; bool old_ = false, new_ = false;
      for (uint32_t o = 0; o < w; o++) { const uint32_t p = o * FACTOR & (w - 1); if (t && p % 16 >= W) { lost += late[o] != (p ^ UNTOUCHED); continue; } const uint32_t want = WAS(t, v[i].tiles, 1 + k, p); if ((got[o] ^ p) != want) { if (!stale && !strange) first = p; if ((got[o] ^ p) == WAS(t, was_tiles[t], 1 + last[t], p)) stale++; else strange++; } lost += (late[o] ^ p) != want; }
      if (lost) DIE("the programs are wrong: %u words are still wrong when all is over, %s, %s", lost, v[i].name, near[g]);
      if (g == SAME_PIXELS && !v[i].idle) for (uint32_t o = 0; o < w / 16; o++) { const uint32_t from = o * FACTOR & (w / 16 - 1), p = from * (uint32_t)(FACTOR << 4) & (w - 1), x = lo[o] ^ from ^ p, n_ = WAS(t, v[i].tiles, 1 + k, p + 4 * spot), o_ = WAS(t, was_tiles[t], 1 + last[t], p + 4 * spot); new_ |= x == n_ && x != o_; old_ |= x == o_ && x != n_; }
      const bool wrong = stale || strange, both = old_ && new_; const int when = !tm || v[i].idle || !at[9] || !at[3] ? -1 : at[9] < at[2] ? BEFORE : at[9] < at[3] ? INSIDE : at[8] < at[3] ? ACROSS : AFTER; /* queue 1's reads against the write */ last[t] = k; was_tiles[t] = v[i].tiles;
      c[g][i].rounds++; c[g][i].wrong += wrong; c[g][i].words += stale; c[g][i].strange += strange; if (when >= 0) c[g][i].when[when]++, c[g][i].wrong_when[when] += wrong; c[g][i].both += both; c[g][i].wrong_both += both && wrong;
      static uint32_t shown; if (wrong && v[i].tiles && shown++ < 20) printf("{\"driver\":\"none\",\"kernel\":\"%s\",\"gpu\":\"G%u%c\",\"test\":\"R8 late failure\",\"case\":\"%s\",\"queue_1_reads\":\"%s\",\"size\":%u,\"stale_words\":%u,\"strange_words\":%u,\"first_word\":%u,\"queue_1_ran\":\"%s\"}\n", kernel, r.info.gpu_generation, r.info.gpu_variant, v[i].name, near[g], size, stale, strange, first, when < 0 ? "not timed" : (const char *[]){"before", "inside", "across the end", "after"}[when]);
   }
   for (uint32_t g = 0; g < NEAR; g++) for (uint32_t i = 0; i < N(v); i++) { const bool control = c[g][4].wrong, wrong = c[g][i].wrong;
      printf("{\"driver\":\"none\",\"kernel\":\"%s\",\"gpu\":\"G%u%c\",\"test\":\"R8 late\",\"size\":%u,\"target\":\"%s\",\"queue_1_reads\":\"%s\",\"case\":\"%s\",\"role\":\"%s\",\"cpu\":\"%s\",%s,\"rounds\":%llu,\"wrong\":%llu,\"stale_words\":%llu,\"strange_words\":%llu,\"queue_1_before\":[%llu,%llu],\"queue_1_inside\":[%llu,%llu],\"queue_1_across_the_end\":[%llu,%llu],\"queue_1_after\":[%llu,%llu],\"loop_saw_old_and_new\":%llu,\"wrong_of_those\":%llu,\"result\":\"%s\"}\n",
             kernel, r.info.gpu_generation, r.info.gpu_variant, size, g == PADDING ? "8x1024, 16 pixels to the row" : "square", near[g], v[i].name, v[i].role == CONTROL ? "control" : v[i].role == REFERENCE ? "reference" : "variant", busy ? "busy" : "idle", pair_, L(c[g][i].rounds), L(c[g][i].wrong), L(c[g][i].words), L(c[g][i].strange), L(c[g][i].wrong_when[0]), L(c[g][i].when[0]), L(c[g][i].wrong_when[1]), L(c[g][i].when[1]), L(c[g][i].wrong_when[2]), L(c[g][i].when[2]), L(c[g][i].wrong_when[3]), L(c[g][i].when[3]), L(c[g][i].both), L(c[g][i].wrong_both),
             v[i].role == CONTROL ? (wrong ? "control failed" : "control never failed") : wrong ? "fails" : control ? "passes" : "no result"); }
   fflush(stdout);
}

/* ---- R8late once more: which readers are hit, when queue 1 has to read, and is it enough to wait for queue 1? ---- */
static void
r8_readers(double seconds, uint32_t size, bool word_test)
{
   /* Queue 1 (q) reads the words 1, 5, 9 and 13 of every line through the second address. Queue 2 (q2) renders into the lines (or computes), and a reader with the waits that a driver
    * asks for, and no word unless the case says so, reads everything through the second address. Half of the renders finish one tile, the last, some 400 us after all others. */
   two_queues();
   const struct barrier_words bw = enc_barrier_words(&r); const uint32_t words = size * size, room = size - 32; const bool late_word = r.info.hal_generation >= 300; /* there a word reaches compute writes only from the end of the writer's own packet */
   enum { GET, LOAD, SAMPLE, VBUF, FBUF, READERS, SPINS = 4, SPOTS = 4 }; enum { NONE, Q1_FIRST, GPU_WAITS, CPU_WAITS, RENDER_DONE }; enum { BEFORE, INSIDE, ACROSS, AFTER, WHENS };
   static const char *const by[READERS] = {"compute", "tile load", "fragment shader, texture", "vertex shader, buffer", "fragment shader, buffer"};
   /* bare: the reader's stream does not start with the word that empties the shader cores' caches; ta: its tiling waits, too; tail: queue 1's packet reads at once and then runs on without reading */
   static const struct variant { const char *name; enum role role; bool tiles; int reader, wait; uint32_t words, weight; bool ta, bare, tail; } first_[] = {
      {"tiles, no word", CONTROL, true, GET, NONE, 0, 3}, {"tiles, memory word", VARIANT, true, GET, NONE, 1, 1}, {"tiles, no word", VARIANT, true, LOAD, NONE, 0, 2}, {"tiles, no word", VARIANT, true, SAMPLE, NONE, 0, 2}, {"tiles, no word", VARIANT, true, VBUF, NONE, 0, 2, true}, {"tiles, no word", VARIANT, true, FBUF, NONE, 0, 2},
      {"compute, no word", CONTROL, false, LOAD, NONE, 0, 1}, {"compute, no word", CONTROL, false, SAMPLE, NONE, 0, 1}, {"compute, no word", CONTROL, false, VBUF, NONE, 0, 1, true}, {"compute, no word", CONTROL, false, FBUF, NONE, 0, 1}, {"compute, memory word", CONTROL, false, GET, NONE, 1, 1},
      {"tiles, no word, queue 1 done before the render", VARIANT, true, GET, Q1_FIRST, 0, 2}, {"tiles, no word, the reader's kick waits for queue 1", VARIANT, true, GET, GPU_WAITS, 0, 2}, {"tiles, no word, the CPU waits for queue 1", VARIANT, true, GET, CPU_WAITS, 0, 1}, {"tiles, no word, the CPU waits for the render only", VARIANT, true, GET, RENDER_DONE, 0, 1}},
   second_[] = {
      {"tiles, no word", CONTROL, true, GET, NONE, 0, 2}, {"tiles, no word, queue 1 reads first and then runs on", VARIANT, true, GET, NONE, 0, 3, .tail = true},
#define FOUR(g) {"tiles, cache word, fragments wait", VARIANT, true, g, NONE, 0, 1}, {"tiles, cache word, tiling waits", VARIANT, true, g, NONE, 0, 2, .ta = true}, {"tiles, no cache word, fragments wait", VARIANT, true, g, NONE, 0, 1, .bare = true}, {"tiles, no cache word, tiling waits", VARIANT, true, g, NONE, 0, 2, .ta = true, .bare = true}
      FOUR(LOAD), FOUR(SAMPLE), FOUR(FBUF), {"tiles, cache word, tiling waits", VARIANT, true, VBUF, NONE, 0, 2, .ta = true}, {"tiles, no cache word, tiling waits", VARIANT, true, VBUF, NONE, 0, 2, .ta = true, .bare = true},
#undef FOUR
      {"compute, no word", CONTROL, false, VBUF, NONE, 0, 1, .ta = true}, {"compute, no word", CONTROL, false, FBUF, NONE, 0, 1},
      {"compute, memory word at the end of its packet", VARIANT, false, LOAD, NONE, 1, 1}, {"compute, memory word at the end of its packet", VARIANT, false, SAMPLE, NONE, 1, 1}, {"compute, memory word at the end of its packet", VARIANT, false, VBUF, NONE, 1, 1, .ta = true}, {"compute, memory word at the end of its packet", VARIANT, false, FBUF, NONE, 1, 1}};
   const struct variant *const v = word_test ? second_ : first_; enum { MOST = N(second_) > N(first_) ? N(second_) : N(first_) }; const uint32_t cases = word_test ? N(second_) : N(first_);
   struct { uint64_t rounds, wrong, words, strange, lost, plain, wrong_plain, when[WHENS], wrong_when[WHENS], early, wrong_early, early_tile, done, wrong_done, over, wrong_over; } c[MOST] = {0};
   struct raw_mem a = raw_alloc(&r, words * 4, RAW_DATA), a2 = raw_alias(&r, &a, 0), out = raw_alloc(&r, (words > VERTICES ? words : VERTICES) * 4, RAW_READBACK), again = raw_alloc(&r, words * 4, RAW_READBACK), loop = raw_alloc(&r, words / 4, RAW_DATA), x32 = raw_alloc(&r, 4096, RAW_DATA), idle_mem = raw_alloc(&r, 4096, RAW_DATA);
   for (uint32_t i = 0; i < words; i++) ((uint32_t *)a.cpu)[i] = 1;
   const bool stamps = r.info.feat_compat & DRM_AURORA_FEAT_COMPUTE_NO_QUERY_ACCESS; if (stamps) compute_flags = DRM_AURORA_COMPUTE_NO_QUERY_ACCESS; /* see r8_late */
   idle_build(); settle(&idle); double took[2] = {1e9, 1e9}; static struct built *T[VALUES], *R[2][READERS]; struct program C[VALUES], L_[SPINS][SPOTS], tail_;
#define SLOW(b, value, n) do { struct pass p = pass(size, a.va, 4); p.layers[p.layer_count++] = (struct layer){.grid = whole, .color = {value, value, value, value}}; if ((n) > 0) p.layers[p.layer_count++] = (struct layer){.grid = {1, 0, room, room, 0, 0, 32, 32}, .fragment = "rl_slow", .color = {value, n}}; b = calloc(1, sizeof(*b)); build_pass(&r, &p, b); } while (0)
   for (uint32_t i = 0; i < 2; i++) { struct built *b; SLOW(b, 1, i ? 1000 : 1); for (int n = 0; n < 5; n++) { push(&q2, b, 1, 1, 0); kick(&q2); finish(); const struct times t = stamp(0); const double d = us(t.t[2], t.t[3]); if (d < took[i]) took[i] = d; } }
   const double each = (took[1] - took[0]) / 1000; const uint32_t slow = each > 0.02 ? 400 / each : 20000; fprintf(stderr, "a render takes %.1f us, %.1f with the slow triangle, which now runs %u times\n", took[0], took[1], slow);
   for (uint32_t i = 0; i < VALUES; i++) { SLOW(T[i], 1 + i, i & 1 ? slow : 0); C[i] = put(0, a.va, 1 + i, 1 + rnd(32)); }
#undef SLOW
   const struct target from = pass(size, a2.va, 4).target; const struct program read = get(a2.va, out.va, words), check_ = get(a2.va, again.va, words);
   for (int bare = 0; bare < 2; bare++) {
      R[bare][LOAD] = loader(size, out.va, &from, 0); R[bare][SAMPLE] = reader(size, out.va, &from, 0, 0, 0); R[bare][VBUF] = vertices(x32.va, "rl_vget", (uint32_t[]){a2.va, a2.va >> 32, out.va, out.va >> 32, FACTOR, words - 1}, 6, VERTICES, 0);
      struct pass f = pass(size, out.va, 4); f.layers[f.layer_count++] = (struct layer){.grid = whole, .fragment = "rl_fget", .color = {0, 0, a2.va, a2.va >> 32}, .width = size}; R[bare][FBUF] = calloc(1, sizeof(struct built)); build_pass(&r, &f, R[bare][FBUF]);
      if (bare) for (int g = LOAD; g < READERS; g++) { struct stream *const s = &R[1][g]->stream.cmd; if (r.agx3) *(uint32_t *)s->cpu &= ~8u; else memmove(s->cpu, (uint32_t *)s->cpu + 1, s->len - 4); } /* without that bit the M1's word says nothing, so there the word goes */
   }
   for (uint32_t s = 0; s < SPINS; s++) for (uint32_t o = 0; o < SPOTS; o++) L_[s][o] = enc_program(&r, pass_shader(&r, "get"), (uint64_t[]){a2.va + 4 * (1 + 4 * o), loop.va, (uint64_t[]){20, 80, 300, 1000}[s] * (words < 65536 ? 65536 / words : 1), (uint32_t)(FACTOR << 4) | (uint64_t)(words - 1) << 32}, 4);
   tail_ = enc_program(&r, pass_shader(&r, "get"), (uint64_t[]){idle_mem.va, idle_mem.va + 2048, 3000, (uint64_t)255 << 32}, 4); double tail_took = 0; /* 256 threads that spin */
   for (int n = 0; n < 3; n++) { memset(ts.cpu, 0, 128); need_n = 0; compute_to = &q; struct job x = begin(); launch(&x, &tail_, 256, 1); compute_stamp = stamps ? ts.va + 64 : 0; send_with(&x, 1, 1, 0); compute_stamp = 0; kick(&q); finish(); need_n = 0; tail_took = us(((uint64_t *)ts.cpu)[8], ((uint64_t *)ts.cpu)[9]); }
   const uint32_t tail_spins = tail_took > 1 ? 3000 * 900 / tail_took : 3000; tail_ = enc_program(&r, pass_shader(&r, "get"), (uint64_t[]){idle_mem.va, idle_mem.va + 2048, tail_spins, (uint64_t)255 << 32}, 4); fprintf(stderr, "3000 turns of the tail take %.0f us, it now runs %u\n", tail_took, tail_spins);
   uint32_t last = 0; bool was_tiles = true; const double stop = raw_now() + seconds;
   while (raw_now() < stop) for (uint32_t i = 0; i < cases; i++) for (uint32_t n = 0; n < v[i].weight; n++) {
      if (v[i].bare && late_word) continue; /* not on the M5: a render that read old command memory for want of this word has hung a chip of that family */
      doing = v[i].name; const int by_ = v[i].reader, wait = v[i].wait; const bool tm = stamps && (v[i].tiles || by_ == GET) && rnd(4); /* a render waits on the CPU for a compute packet with a time stamp, and then nothing can go wrong */ uint32_t k = rnd(VALUES - 1); k += k >= last; memset(ts.cpu, 0, 128); memset(out.cpu, 0xff, out.size); volatile uint64_t *const at = (uint64_t *)ts.cpu;
      need_n = 0; compute_to = &q2; struct job j = begin(); enc_barrier(&r, &j.s, bw.strong_memory); enc_barrier(&r, &j.s, bw.strong_memory); send_with(&j, 1, 1, bw.strong_memory); kick(&q2); finish(); need_n = 0; /* the caches are empty now */
      const uint32_t way = v[i].tail ? 1 : wait == NONE ? rnd(4) : 1 + rnd(3); const struct program *l = &L_[v[i].tail ? 0 : rnd(SPINS)][rnd(SPOTS)];
#define Q1() do { compute_to = &q; struct job x = begin(); launch(&x, l, words / 16, 1); if (v[i].tail) launch(&x, &tail_, 256, 1); compute_stamp = tm ? ts.va + 64 : 0; send_with(&x, 0, 1, 0); compute_stamp = 0; kick(&q); } while (0)
      if (way) Q1();
      if (wait == Q1_FIRST) wait_for(0); else if (way > 1) spin(rnd(way == 2 ? 40 : 300));
      if (v[i].tiles) { struct raw_render p = T[k]->packet; p.pkt.ta_prior_render = p.pkt.frag_prior_render = p.pkt.ta_prior_compute = p.pkt.frag_prior_compute = 1; if (tm) p.times = (struct drm_aurora_sub_timestamps){.frag_start_va = ts.va + 16, .frag_end_va = ts.va + 24}; raw_push_render(&q2, &p); }
      else { compute_to = &q2; j = begin(); launch(&j, &C[k], words, 1); compute_stamp = tm ? ts.va + 16 : 0; send_with(&j, 1, 1, v[i].words && (late_word || by_ != GET) ? bw.strong_memory : 0); compute_stamp = 0; }
      if (wait > Q1_FIRST) kick(&q2);
      if (wait == CPU_WAITS) wait_for(0); else if (wait == RENDER_DONE) wait_for(1);
      if (by_ == GET) { compute_to = &q2; j = begin(); if (v[i].words && (v[i].tiles || !late_word)) enc_barrier(&r, &j.s, bw.strong_memory); launch(&j, &read, words, 1); compute_stamp = tm ? ts.va + 96 : 0; send_with(&j, 1, 1, bw.strong_memory); compute_stamp = 0; }
      else { struct raw_render p = R[v[i].bare][by_]->packet; p.pkt.frag_prior_render = p.pkt.frag_prior_compute = 1; p.pkt.ta_prior_render = p.pkt.ta_prior_compute = v[i].ta; if (tm) p.times = (struct drm_aurora_sub_timestamps){.frag_start_va = ts.va + 96, .frag_end_va = ts.va + 104}; raw_push_render(&q2, &p); }
      if (wait == GPU_WAITS) kick_after(&q2, 0); else kick(&q2);
      if (!way) { spin(rnd(60)); Q1(); }
#undef Q1
      finish(); need_n = 0; compute_to = &q2; j = begin(); enc_barrier(&r, &j.s, bw.strong_memory); enc_barrier(&r, &j.s, bw.strong_memory); launch(&j, &check_, words, 1); send_with(&j, 1, 1, bw.strong_memory); kick(&q2); finish(); trace_read(); compute_to = &q;
      const uint32_t *got = out.cpu, *end = again.cpu; uint32_t stale = 0, strange = 0, lost = 0, first = 0, tile = 0; const bool permuted = by_ == GET || by_ == VBUF, plain = by_ == LOAD || by_ == SAMPLE;
      for (uint32_t o = 0; o < (by_ == VBUF ? VERTICES : words); o++) { const uint32_t p = permuted ? o * FACTOR & (words - 1) : o, g = plain ? got[o] : got[o] ^ p, want = WAS(0, v[i].tiles, 1 + k, p); if (g == want) continue; if (!stale && !strange) first = p; if (g == WAS(0, was_tiles, 1 + last, p)) stale++; else strange++; tile += p % size >= room && p / size >= room; }
      for (uint32_t o = 0; o < words; o++) { const uint32_t p = o * FACTOR & (words - 1); lost += (end[o] ^ p) != WAS(0, v[i].tiles, 1 + k, p); }
      if (lost && !late_word) DIE("the programs are wrong: %u words are still wrong when all is over, %s, %s", lost, v[i].name, by[by_]);
      last = k; was_tiles = v[i].tiles; const bool wrong = stale || strange, timed_ = tm && at[2] && at[3] && at[8] && at[9];
      const int when = !timed_ ? -1 : at[9] < at[2] ? BEFORE : at[9] < at[3] ? INSIDE : at[8] < at[3] ? ACROSS : AFTER; /* queue 1's reads against the write */
      const bool early = timed_ && v[i].tiles && k & 1 && us(at[2], at[3]) > 200 && at[9] < at[2] + (at[3] - at[2]) / 2, done = timed_ && at[12] && at[9] < at[12], over = timed_ && v[i].tail && k & 1 && at[9] > at[3] && us(at[8], at[3]) > 200; /* early: queue 1 was through long before the slow tile was stored; over: it began to read long before and still ran */
      c[i].rounds++; c[i].wrong += wrong; c[i].words += stale; c[i].strange += strange; c[i].lost += lost != 0; if (!tm) c[i].plain++, c[i].wrong_plain += wrong; if (when >= 0) c[i].when[when]++, c[i].wrong_when[when] += wrong;
      if (early) c[i].early++, c[i].wrong_early += wrong, c[i].early_tile += tile != 0;
      if (over) c[i].over++, c[i].wrong_over += tile != 0;
      if (done) c[i].done++, c[i].wrong_done += wrong;
      static uint32_t shown[MOST]; if (wrong && v[i].tiles && shown[i]++ < 4) printf("{\"driver\":\"none\",\"kernel\":\"%s\",\"gpu\":\"G%u%c\",\"test\":\"R8 readers failure\",\"case\":\"%s\",\"reader\":\"%s\",\"size\":%u,\"stale_words\":%u,\"strange_words\":%u,\"wrong_in_the_last_tile\":%u,\"first_word\":%u,\"slow_tile\":%s,\"queue_1_us\":[%.1f,%.1f],\"render_us\":%.1f}\n",
         kernel, r.info.gpu_generation, r.info.gpu_variant, v[i].name, by[by_], size, stale, strange, tile, first, k & 1 ? "true" : "false", timed_ ? us(at[2], at[8]) : 0, timed_ ? us(at[2], at[9]) : 0, timed_ ? us(at[2], at[3]) : 0);
   }
   for (uint32_t i = 0; i < cases; i++) { const bool wrong = c[i].wrong, seen_ = c[0].wrong; if (!c[i].rounds) continue;
      printf("{\"driver\":\"none\",\"kernel\":\"%s\",\"gpu\":\"G%u%c\",\"test\":\"%s\",\"size\":%u,\"case\":\"%s\",\"reader\":\"%s\",\"role\":\"%s\",\"cpu\":\"%s\",%s,\"rounds\":%llu,\"wrong\":%llu,\"stale_words\":%llu,\"strange_words\":%llu,\"rounds_not_right_at_the_end\":%llu,\"not_timed\":[%llu,%llu],\"queue_1_before\":[%llu,%llu],\"queue_1_inside\":[%llu,%llu],\"queue_1_across_the_end\":[%llu,%llu],\"queue_1_after\":[%llu,%llu],\"queue_1_done_long_before_the_slow_tile\":[%llu,%llu],\"old_words_in_the_slow_tile_then\":%llu,\"queue_1_done_before_the_reader\":[%llu,%llu],\"reads_long_before_the_slow_tile_packet_still_running\":[%llu,%llu],\"result\":\"%s\"}\n",
             kernel, r.info.gpu_generation, r.info.gpu_variant, word_test ? "R8 cache word" : "R8 readers", size, v[i].name, by[v[i].reader], v[i].role == CONTROL ? "control" : "variant", busy ? "busy" : "idle", pair_, L(c[i].rounds), L(c[i].wrong), L(c[i].words), L(c[i].strange), L(c[i].lost), L(c[i].wrong_plain), L(c[i].plain), L(c[i].wrong_when[0]), L(c[i].when[0]), L(c[i].wrong_when[1]), L(c[i].when[1]), L(c[i].wrong_when[2]), L(c[i].when[2]), L(c[i].wrong_when[3]), L(c[i].when[3]), L(c[i].wrong_early), L(c[i].early), L(c[i].early_tile), L(c[i].wrong_done), L(c[i].done), L(c[i].wrong_over), L(c[i].over),
             v[i].role == CONTROL ? (wrong ? "control failed" : "control never failed") : wrong ? "fails" : seen_ ? "passes" : "no result"); }
   fflush(stdout);
}

/* ---- R8held: the witness for a clean R8late: did queue 1 really hold old lines when the write landed? ---- */
enum held_mode { HELD, SPARSE, STORED, FIRST_READS, SMALL, PACKET_BETWEEN };
static void
r8_held(double seconds, uint32_t size, enum held_mode mode)
{
   /* Queue 1's packet reads one word of every line through the second address at once, spins, and then reads the same words again. Both results are kept. A line is armed if the first
    * read got the old word although the packet started after the write had (so the read lies between the write's start and its landing), and the write was over before the second read.
    * Old words of the reader in armed lines are late fills. "Too early" is the same with first reads before the render starts: they do no harm on the M1.
    * R8sparse and R8stores put one memory with two addresses through what a driver may send: compute or a fragment shader writes through the first address, compute or a fragment shader reads
    * through the second, with every place a memory word can have. Queue 1 also reads at many moments in between, or is idle: old words then are no late fills. A compute packet with a time stamp makes
    * the kernel wait on the CPU before a render, so most rounds have none; "queue 1 read old" and "still old" say by value alone that it held old lines.
    * R8early: the first reads are over before the writer's tiling starts. R8small: a pause of `pause` us in front of the write, in its packet, lets the reader's tiling run ahead of it.
    * R8between: may the reader's stream lack the cache word? A compute packet that waits for nothing spins until the render is over, and the reader's tiling waits for that packet, on the GPU: for a render the M1's kernel would wait itself. A round counts if the
    * kernel had handed the reader to the GPU before the render ended, its tiling began after that, and queue 1 still found old lines when the reader was over: those lines were in a cache all the time. */
   two_queues();
   const struct barrier_words bw = enc_barrier_words(&r); const uint32_t words = size * size, lines = words / 16, room = size / 2; const bool late_word = r.info.hal_generation >= 300; enum { GET, LOAD, SAMPLE, FBUF, READERS, SPOTS = 4 }; enum { TILES, COMPUTE, STORES }; enum { APART, ONE_PACKET, WORD_PACKET, CPU_WAITS, BETWEEN }; enum { MANY = 1 << 20 };
   static const char *const by[READERS] = {"compute", "tile load", "fragment shader, texture", "fragment shader, buffer"};
   /* tail, head: memory words behind the write, in front of a compute reader; ta: the reader's tiling waits, too; idle: queue 1 does nothing; first: read through the address that was written */
   static const struct variant { const char *name; int writer, reader; uint32_t weight; bool early; int how; uint32_t tail, head; bool ta, idle, first, bare /* the writer's stream lacks the cache word */, few /* queue 1 holds its packet open with 64 threads */, split /* the reader is sent after queue 1's packet */, twice /* the reader's stream has two cache words */, steady /* queue 1 never stops reading for a millisecond */; uint32_t pause; } held_[] = {{"tiles, no word", TILES, GET, 3}, {"tiles, no word, queue 1 reads too early", TILES, GET, 1, true}, {"tiles, no word", TILES, LOAD, 1}, {"tiles, no word", TILES, SAMPLE, 1}, {"tiles, no word", TILES, FBUF, 1}, {"compute, one memory word", COMPUTE, GET, 2}},
   sparse_[] = {
      {"compute, no word, tiling and fragments wait", COMPUTE, FBUF, 1, .ta = true}, {"compute, memory word, fragments wait", COMPUTE, FBUF, 3, .tail = 1}, {"compute, memory word, tiling and fragments wait", COMPUTE, FBUF, 5, .tail = 1, .ta = true}, {"compute, memory word twice, fragments wait", COMPUTE, FBUF, 1, .tail = 2},
      {"compute, memory word, fragments wait, queue 1 idle", COMPUTE, FBUF, 1, .tail = 1, .idle = true}, {"compute, memory word, tiling and fragments wait, queue 1 idle", COMPUTE, FBUF, 1, .tail = 1, .ta = true, .idle = true},
      {"one packet: write, read", COMPUTE, GET, 1, .how = ONE_PACKET}, {"one packet: write, memory word, read", COMPUTE, GET, 5, .how = ONE_PACKET, .tail = 1}, {"one packet: write, memory word twice, read", COMPUTE, GET, 2, .how = ONE_PACKET, .tail = 2}, {"one packet: write, memory word, read, queue 1 idle", COMPUTE, GET, 1, .how = ONE_PACKET, .tail = 1, .idle = true}},
   stores_[] = {
#define THREE(g, w) {"stores, no word", STORES, g, 1, .ta = w, .idle = true}, {"stores, packet with a memory word", STORES, g, 2, .how = WORD_PACKET, .ta = w, .idle = true}, {"stores, packet with a memory word, queue 1 busy", STORES, g, 2, .how = WORD_PACKET, .ta = w}, {"stores, the CPU waits, no word", STORES, g, 1, .how = CPU_WAITS, .ta = w, .idle = true}
      THREE(GET, true), {"stores, memory word at the reader's start", STORES, GET, 2, .head = 1, .ta = true, .idle = true}, {"stores, memory word at the reader's start, queue 1 busy", STORES, GET, 2, .head = 1, .ta = true}, {"stores, memory word twice at the reader's start", STORES, GET, 1, .head = 2, .ta = true, .idle = true},
      {"stores, the CPU waits, memory word at the reader's start", STORES, GET, 2, .how = CPU_WAITS, .head = 1, .ta = true, .idle = true}, {"stores, no word, read through the first address", STORES, GET, 1, .ta = true, .idle = true, .first = true},
      THREE(FBUF, false), THREE(FBUF, true), {"stores, no word, read through the first address", STORES, FBUF, 1, .idle = true, .first = true}};
#undef THREE
   static const struct variant early_[] = {
#define BOTH(g, w) {"tiles, no word", TILES, g, w}, {"tiles, no word, queue 1 reads before the render", TILES, g, w, true}
      BOTH(LOAD, 1), BOTH(SAMPLE, 1), BOTH(FBUF, 2), BOTH(GET, 1),
#undef BOTH
#define BARE(g) {"tiles without the cache word", TILES, g, 1, .bare = true}, {"tiles without the cache word, queue 1 reads before the render", TILES, g, 2, true, .bare = true}
      BARE(FBUF), BARE(GET),
#undef BARE
      {"tiles, no word, 64 threads hold queue 1's packet open", TILES, GET, 2, .few = true}, {"tiles, no word, the reader is sent after queue 1", TILES, GET, 2, .split = true}, {"tiles, no word, 64 threads, the reader is sent after queue 1", TILES, GET, 2, .few = true, .split = true}},
   small_[] = {
#define PAUSE(us, w) {"compute, memory word, fragments wait", COMPUTE, FBUF, w, .tail = 1, .pause = us}
      PAUSE(0, 4), PAUSE(20, 2), PAUSE(40, 2), PAUSE(100, 2), PAUSE(300, 2), {"compute, memory word, fragments wait, queue 1 reads all the time", COMPUTE, FBUF, 6, .tail = 1, .steady = true}, {"compute, memory word, fragments wait, queue 1 reads all the time", COMPUTE, FBUF, 3, .tail = 1, .steady = true, .pause = 100},
      {"compute, memory word, tiling and fragments wait, queue 1 reads all the time", COMPUTE, FBUF, 6, .tail = 1, .ta = true, .steady = true}, {"compute, no word, tiling and fragments wait, queue 1 idle", COMPUTE, FBUF, 1, .ta = true, .idle = true}, {"compute, memory word, tiling and fragments wait", COMPUTE, FBUF, 3, .tail = 1, .ta = true, .pause = 300}, {"compute, memory word, fragments wait, queue 1 idle", COMPUTE, FBUF, 1, .tail = 1, .idle = true, .pause = 300},
#undef PAUSE
      {"stores, no word", STORES, FBUF, 1, .ta = true, .idle = true}, {"stores, no word, the reader has two cache words", STORES, FBUF, 2, .ta = true, .idle = true, .twice = true}, {"stores, packet with a memory word", STORES, FBUF, 1, .how = WORD_PACKET, .ta = true, .idle = true}};
   static const struct variant between_[] = {
#define FOUR(g) {"tiles, the fragments wait", TILES, g, 1}, {"tiles, the reader waits for the packet between", TILES, g, 1, .how = BETWEEN, .ta = true, .pause = 900}, {"tiles, the reader waits for the packet between and lacks the cache word", TILES, g, 2, .how = BETWEEN, .ta = true, .bare = true, .pause = 900}, {"tiles, the reader waits for a shorter packet between and lacks the cache word", TILES, g, 2, .how = BETWEEN, .ta = true, .bare = true, .pause = 400}
      FOUR(LOAD), FOUR(SAMPLE), FOUR(FBUF), {"tiles, the reader waits for the packet between, no memory word", TILES, GET, 2, .how = BETWEEN, .pause = 900}, {"tiles, the reader waits for a shorter packet between, no memory word", TILES, GET, 2, .how = BETWEEN, .pause = 400}, {"tiles, the reader waits for the packet between, one memory word", TILES, GET, 1, .how = BETWEEN, .pause = 900, .head = 1}};
#undef FOUR
   static const struct { const struct variant *v; uint32_t n; const char *name; } table[] = {{held_, N(held_), "R8 held lines"}, {sparse_, N(sparse_), "R8 sparse"}, {stores_, N(stores_), "R8 stores"}, {early_, N(early_), "R8 early"}, {small_, N(small_), "R8 small"}, {between_, N(between_), "R8 between"}};
   const bool tiling_stamp = mode == FIRST_READS || mode == PACKET_BETWEEN || getenv("RL_TILING_STAMP"), more = mode == SPARSE || mode == STORED || mode == SMALL; const struct variant *const v = table[mode].v; enum { MOST = N(stores_) }; const uint32_t cases = table[mode].n; _Static_assert(N(early_) <= MOST && N(between_) <= MOST && N(small_) <= MOST, "more cases than room");
   struct { uint64_t handed, after_end, kept_on, wrong_on, lines_on, stale_on, rounds, wrong, stale, strange, held, wrong_held, inside, wrong_inside, armed, kept, fresh, stale_in, stale_out, plain, wrong_plain, read_old, wrong_old, still_old, why[5], wrong_why[5], gaps[8], wrong_gaps[8]; double least, after, runs; } c[MOST] = {0}; uint8_t *const armed = calloc(lines, 1);
   struct raw_mem a = raw_alloc(&r, words * 4, RAW_DATA), a2 = raw_alias(&r, &a, 0), out = raw_alloc(&r, words * 4, RAW_READBACK), again = raw_alloc(&r, words * 4, RAW_READBACK), first = raw_alloc(&r, lines * 4, RAW_READBACK), second = raw_alloc(&r, lines * 4, RAW_READBACK), junk = raw_alloc(&r, mode == SMALL ? MANY * 4 : lines * 4, RAW_DATA), ta_ = raw_alloc(&r, words * 4, RAW_DATA);
   if (!(r.info.feat_compat & DRM_AURORA_FEAT_COMPUTE_NO_QUERY_ACCESS)) raw_refuse(&r, "a compute packet that does not read time stamps, which this test needs, and");
   if (mode != HELD && mode != FIRST_READS && late_word || mode == PACKET_BETWEEN && r.info.hal_generation != 100) DIE("only R8held and R8early are for chips after the M4: they want their memory word in the writer's packet, or none is known to help. R8between is for the M1: elsewhere R8word answers it");
   compute_flags = DRM_AURORA_COMPUTE_NO_QUERY_ACCESS; for (uint32_t i = 0; i < words; i++) ((uint32_t *)a.cpu)[i] = 1;
   idle_build(); settle(&idle); struct built *T[VALUES], *Tb[VALUES], *R[READERS], *Rb[READERS] = {0}, *S[VALUES], *R1st, *Rtwice; struct program C[VALUES], Q[SPOTS][2], Between[3][SPOTS], Steady[SPOTS]; uint32_t steady = 0, threads_ = 0; volatile uint64_t *const at = (uint64_t *)ts.cpu;
#define SLOW(b, value, n) do { struct pass p = pass(size, a.va, 4); p.layers[p.layer_count++] = (struct layer){.grid = whole, .color = {value, value, value, value}}; if ((n) > 0) p.layers[p.layer_count++] = (struct layer){.grid = {1, 0, room, room, 0, 0, room, room}, .fragment = "rl_slow", .color = {value, n}}; b = calloc(1, sizeof(*b)); build_pass(&r, &p, b); } while (0)
   double took[2] = {1e9, 1e9}; for (uint32_t i = 0; i < 2; i++) { struct built *b; SLOW(b, 1, i ? 1000 : 1); for (int n = 0; n < 5; n++) { push(&q2, b, 1, 1, 0); kick(&q2); finish(); const struct times t = stamp(0); const double d = us(t.t[2], t.t[3]); if (d < took[i]) took[i] = d; } }
   const double each = (took[1] - took[0]) / 1000; const uint32_t slow = each > 0.02 ? 600 / each : 10000;
   for (uint32_t i = 0; i < VALUES; i++) { SLOW(T[i], 1 + i, i & 1 ? slow : slow / 3 + 1); C[i] = put(0, a.va, 1 + i, 1 + rnd(mode == SMALL ? 4 : 32));
      if (mode == FIRST_READS && !late_word) { SLOW(Tb[i], 1 + i, i & 1 ? slow : slow / 3 + 1); struct stream *const x = &Tb[i]->stream.cmd; if (r.agx3) *(uint32_t *)x->cpu &= ~8u; else memmove(x->cpu, (uint32_t *)x->cpu + 1, x->len - 4); } } /* as in R8word */
#undef SLOW
   for (uint32_t i = 0; i < VALUES && more; i++) { S[i] = calloc(1, sizeof(*S[i])); struct pass p = pass(size, ta_.va, 4); p.layers[p.layer_count++] = (struct layer){.grid = whole, .fragment = "rl_fput", .color = {1 + i, 1 << rnd(6), a.va, a.va >> 32}, .width = size}; build_pass(&r, &p, S[i]); }
   const struct target from = pass(size, a2.va, 4).target; const struct program read = get(a2.va, out.va, words), read1 = get(a.va, out.va, words), check_ = get(a2.va, again.va, words); R[LOAD] = loader(size, out.va, &from, 0); R[SAMPLE] = reader(size, out.va, &from, 0, 0, 0);
   struct pass f = pass(size, out.va, 4); f.layers[f.layer_count++] = (struct layer){.grid = whole, .fragment = "rl_fget", .color = {0, 0, a2.va, a2.va >> 32}, .width = size}; R[FBUF] = calloc(1, sizeof(struct built)); build_pass(&r, &f, R[FBUF]); f.layers[0].color[2] = a.va; f.layers[0].color[3] = a.va >> 32; R1st = calloc(1, sizeof(struct built)); build_pass(&r, &f, R1st);
   f.layers[0].color[2] = a2.va; f.layers[0].color[3] = a2.va >> 32; Rtwice = calloc(1, sizeof(struct built)); build_pass(&r, &f, Rtwice); { struct stream *const x = &Rtwice->stream.cmd; if (x->len + 4 > x->cap) DIE("no room for a second word"); memmove((uint32_t *)x->cpu + 1, x->cpu, x->len); }
   if (mode == PACKET_BETWEEN) { if (!traced) DIE("R8between needs the kernel's events on file descriptor 3"); f.layers[0].color[2] = a2.va; f.layers[0].color[3] = a2.va >> 32; Rb[LOAD] = loader(size, out.va, &from, 0); Rb[SAMPLE] = reader(size, out.va, &from, 0, 0, 0); Rb[FBUF] = calloc(1, sizeof(struct built)); build_pass(&r, &f, Rb[FBUF]);
      for (int g = LOAD; g < READERS; g++) { struct stream *const x = &Rb[g]->stream.cmd; if (r.agx3) *(uint32_t *)x->cpu &= ~8u; else memmove(x->cpu, (uint32_t *)x->cpu + 1, x->len - 4); } }
   uint32_t spins = 3000; double floor_ = 1e9, whole_ = 1e9; /* no second read is sooner than floor_ us after its packet's start: 0.9 of the shortest run of 64 threads alone. All of them may not fit at once and take longer */
#define PUSH_Q1(o, first_, lines_, then_) do { compute_to = &q; struct job x = begin(); if (first_) launch(&x, &Q[o][0], lines_, 1); if (steady) launch(&x, &Steady[o], steady, 1); else if (first_ && more) for (int b_ = 0; b_ < 3; b_++) launch(&x, &Between[b_][o], lines_, 1); if (then_) launch(&x, &Q[o][1], then_, 1); compute_stamp = tm ? ts.va + 64 : 0; send_with(&x, 0, 1, 0); compute_stamp = 0; kick(&q); } while (0)
   bool tm = true; for (int step = 0; step < 2; step++) {
      for (uint32_t o = 0; o < SPOTS; o++) for (int l = 0; l < 2; l++) Q[o][l] = enc_program(&r, pass_shader(&r, "get"), (uint64_t[]){a2.va + 4 * (1 + 4 * o), l ? second.va : first.va, l ? spins : 1, (uint32_t)(FACTOR << 4) | (uint64_t)(words - 1) << 32}, 4);
      for (uint32_t b = 0; b < 3; b++) for (uint32_t o = 0; o < SPOTS; o++) Between[b][o] = enc_program(&r, pass_shader(&r, "get"), (uint64_t[]){a2.va + 4 * (1 + 4 * o), junk.va, spins / (uint32_t[]){16, 6, 2}[b] + 1, (uint32_t)(FACTOR << 4) | (uint64_t)(words - 1) << 32}, 4);
      floor_ = whole_ = 1e9; for (int n = 0; n < 80; n++) { memset(ts.cpu, 0, 128); need_n = 0; const uint32_t all_ = n & 1 ? lines : 64; PUSH_Q1(0, n & 1, all_, all_); finish(); const double d = us(at[8], at[9]); double *const least = n & 1 ? &whole_ : &floor_; if (d > 0 && d < *least) *least = d; }
      if (!step) spins = spins * 2000 / floor_; if (floor_ > 1e6 || spins > 1000000) DIE("queue 1's packet has no useful length: %.0f us, %u turns", floor_, spins);
   }
   double reads = 0; for (int n = 0; n < 40 && mode == FIRST_READS; n++) { need_n = 0; compute_to = &q2; struct job j = begin(); enc_barrier(&r, &j.s, bw.strong_memory); enc_barrier(&r, &j.s, bw.strong_memory); send_with(&j, 1, 1, bw.strong_memory); kick(&q2); finish(); memset(ts.cpu, 0, 128); need_n = 0; PUSH_Q1(0, true, lines, 0); finish(); const double d = us(at[8], at[9]); if (n > 3 && d > reads) reads = d; } /* the longest that the first reads took, all lines, with empty caches */
   if (mode == SMALL) { /* reads of the lines by ever new threads, for about a millisecond */
      for (uint32_t o = 0; o < SPOTS; o++) Steady[o] = enc_program(&r, pass_shader(&r, "get"), (uint64_t[]){a2.va + 4 * (1 + 4 * o), junk.va, 4, (uint32_t)(FACTOR << 4) | (uint64_t)(words - 1) << 32}, 4);
      double d = 1e9; for (int n = 0; n < 8; n++) { memset(ts.cpu, 0, 128); need_n = 0; steady = MANY / 8; compute_to = &q; struct job x = begin(); launch(&x, &Steady[0], steady, 1); compute_stamp = ts.va + 64; send_with(&x, 0, 1, 0); compute_stamp = 0; kick(&q); finish(); const double t = us(at[8], at[9]); if (t > 0 && t < d) d = t; }
      const double n = 1000 / d * steady; threads_ = n > MANY ? MANY : (uint32_t)n & ~63u; steady = 0; fprintf(stderr, "%u threads read for %.0f us\n", threads_, d * threads_ / (MANY / 8)); }
   struct program Pause[MOST]; for (uint32_t i = 0; i < cases; i++) Pause[i] = put(0, junk.va, 1, v[i].pause * spins / floor_ + 1); /* 64 threads, as in floor_ */
   if (reads) fprintf(stderr, "queue 1's first reads take at most %.0f us\n", reads);
   fprintf(stderr, "a render takes %.1f us, its slow triangle runs %u times; queue 1's packet spins %u turns and takes at least %.0f us, %.0f with all threads\n", took[0], slow, spins, floor_, whole_); floor_ *= 0.9;
   double delay[MOST], sum[MOST][2] = {0}; uint64_t sums[MOST] = {0}; for (uint32_t i = 0; i < MOST; i++) delay[i] = 100; uint32_t last = 0; int was = TILES; const double stop = raw_now() + seconds;
   const uint32_t only = getenv("RL_CASES") ? strtoul(getenv("RL_CASES"), NULL, 0) : ~0u; /* a bit for each case */
   const uint32_t sent_after = getenv("RL_GAP") ? strtoul(getenv("RL_GAP"), NULL, 0) : 0; /* the render follows queue 1's early packet by up to so many us, by chance, instead of 400 */
   static const double edge[7] = {-100, 0, 10, 20, 50, 100, 300};
   while (raw_now() < stop) for (uint32_t i = 0; i < cases; i++) for (uint32_t n = 0; n < v[i].weight; n++) {
      if (!(only >> i & 1) || v[i].bare && late_word) continue; /* a render without the cache word has hung a chip after the M4 */
      doing = v[i].name; steady = v[i].steady ? threads_ : 0; const int w = v[i].writer, by_ = v[i].reader, how = v[i].how; const bool idle_ = v[i].idle; tm = !more || (mode != SMALL && how != ONE_PACKET && (w == COMPUTE && by_ != GET ? !rnd(4) : rnd(2)));
      const uint32_t tail = more ? v[i].tail : w == COMPUTE && late_word, head = more || how == BETWEEN ? v[i].head : w == COMPUTE && !late_word, way = more ? rnd(4) : 0; uint32_t k = rnd(VALUES - 1); k += k >= last; const uint32_t o = rnd(SPOTS); memset(ts.cpu, 0, 128); memset(out.cpu, 0xff, out.size); for (uint32_t x = 0; x < lines; x++) ((uint32_t *)first.cpu)[x] = ((uint32_t *)second.cpu)[x] = UNTOUCHED;
      need_n = 0; compute_to = &q2; struct job j = begin(); enc_barrier(&r, &j.s, bw.strong_memory); enc_barrier(&r, &j.s, bw.strong_memory); send_with(&j, 1, 1, bw.strong_memory); kick(&q2); finish(); need_n = 0; /* the caches are empty now */
      const uint32_t then = v[i].few ? 64 : lines; if (v[i].early) { PUSH_Q1(o, true, lines, then); spin(sent_after ? rnd(sent_after) : 400); } else if (way && !idle_) { PUSH_Q1(o, true, lines, then); if (way > 1) spin(rnd(way == 2 ? 40 : 300)); } const uint32_t *const got1 = first.cpu, *const got2 = second.cpu;
      if (w != COMPUTE) { struct raw_render p = (w != TILES ? S : v[i].bare && how != BETWEEN ? Tb : T)[k]->packet; p.pkt.ta_prior_render = p.pkt.frag_prior_render = p.pkt.ta_prior_compute = p.pkt.frag_prior_compute = 1; if (tm) p.times = (struct drm_aurora_sub_timestamps){.ta_start_va = tiling_stamp ? ts.va : 0, .ta_end_va = tiling_stamp ? ts.va + 8 : 0, .frag_start_va = ts.va + 16, .frag_end_va = ts.va + 24}; raw_push_render(&q2, &p); }
      else { compute_to = &q2; j = begin(); if (v[i].pause) { launch(&j, &Pause[i], 64, 1); enc_barrier(&r, &j.s, bw.weak); } launch(&j, &C[k], words, 1); for (uint32_t b = 0; b < tail; b++) enc_barrier(&r, &j.s, bw.strong_memory); if (how == ONE_PACKET) launch(&j, &read, words, 1); compute_stamp = tm ? ts.va + 16 : 0; send_with(&j, 1, 1, how == ONE_PACKET ? bw.strong_memory : 0); compute_stamp = 0; }
      if (how == BETWEEN) { compute_to = &q2; j = begin(); launch(&j, &Pause[i], 64, 1); send_with(&j, 0, 0, 0); } else if (how == WORD_PACKET) { compute_to = &q2; j = begin(); send_with(&j, 1, 1, bw.strong_memory); } else if (how == CPU_WAITS) { kick(&q2); wait_for(kicks - 1); }
      if (v[i].split) { kick(&q2); spin(delay[i]); PUSH_Q1(o, true, lines, then); }
      if (how == ONE_PACKET) {} else if (by_ == GET) { compute_to = &q2; j = begin(); for (uint32_t b = 0; b < head; b++) enc_barrier(&r, &j.s, bw.strong_memory); launch(&j, v[i].first ? &read1 : &read, words, 1); compute_stamp = tm ? ts.va + 96 : 0; send_with(&j, how != BETWEEN, 1, bw.strong_memory); compute_stamp = 0; }
      else { struct raw_render p = (v[i].first ? R1st : v[i].twice ? Rtwice : how == BETWEEN && v[i].bare ? Rb[by_] : R[by_])->packet; p.pkt.frag_prior_render = how != BETWEEN; p.pkt.frag_prior_compute = 1; p.pkt.ta_prior_render = v[i].ta && how != BETWEEN; p.pkt.ta_prior_compute = v[i].ta; if (tm) p.times = (struct drm_aurora_sub_timestamps){.ta_start_va = how == BETWEEN ? ts.va + 80 : 0, .ta_end_va = how == BETWEEN ? ts.va + 88 : 0, .frag_start_va = ts.va + 96, .frag_end_va = ts.va + 104}; raw_push_render(&q2, &p); }
      kick(&q2); if (!v[i].early && !way && !idle_ && !v[i].split) { spin(tm || !rnd(2) ? delay[i] : rnd(200)); PUSH_Q1(o, true, lines, then); }
      finish(); need_n = 0; compute_to = &q2; j = begin(); enc_barrier(&r, &j.s, bw.strong_memory); enc_barrier(&r, &j.s, bw.strong_memory); launch(&j, &check_, words, 1); send_with(&j, 1, 1, bw.strong_memory); kick(&q2); finish(); trace_read(); compute_to = &q;
      if (at[2] && at[3] && at[8] && !way) { const double late = us(at[2], at[8]), lasts = us(at[2], at[3]); sum[i][0] += late; sum[i][1] += lasts; sums[i]++; delay[i] += (lasts * rnd(80) / 100 - late) * 0.3; delay[i] = delay[i] < 0 ? 0 : delay[i] > 3000 ? 3000 : delay[i]; } /* aims at the first 80% of the write */
      const bool timely = at[8] && at[9] && at[2] && at[3] && (v[i].early ? at[0] && us(at[8], at[0]) > reads : at[8] >= at[2]) && us(at[8], at[3]) < floor_; uint32_t lines_ = 0, kept = 0, fresh = 0, olds = 0, still = 0;
      for (uint32_t x = 0; x < lines; x++) { const uint32_t row = x * (uint32_t)(FACTOR << 4) & (words - 1), p = row + 1 + 4 * o, before = WAS(0, was == TILES, 1 + last, p), after = WAS(0, w == TILES, 1 + k, p);
         olds += before != after && (got1[x] ^ row) == before; still += before != after && (got2[x] ^ row) == before; const bool on = timely && before != after && (got1[x] ^ row) == before; armed[row / 16] = on; lines_ += on; kept += on && (got2[x] ^ row) == before; fresh += on && (got2[x] ^ row) == after; }
      const uint32_t *got = out.cpu, *end = again.cpu; uint32_t stale = 0, strange = 0, lost = 0, in = 0; const bool permuted = by_ == GET, plain = by_ == LOAD || by_ == SAMPLE;
      for (uint32_t x = 0; x < words; x++) { const uint32_t p = permuted ? x * FACTOR & (words - 1) : x, g = plain ? got[x] : got[x] ^ p; if (g != WAS(0, w == TILES, 1 + k, p)) { if (g == WAS(0, was == TILES, 1 + last, p)) stale++, in += armed[p / 16]; else strange++; } const uint32_t e = x * FACTOR & (words - 1); lost += (end[x] ^ e) != WAS(0, w == TILES, 1 + k, e); }
      if (lost) DIE("%u words are still wrong when all is over, %s, %s", lost, v[i].name, by[by_]);
      const uint32_t last_ = last; const bool was_ = was == TILES; last = k; was = w;
      const bool wrong = stale || strange, inside = at[13] && at[13] < at[9];
      c[i].rounds++; c[i].wrong += wrong; c[i].stale += stale; c[i].strange += strange; if (!tm) c[i].plain++, c[i].wrong_plain += wrong; c[i].read_old += olds != 0; c[i].wrong_old += olds && wrong; c[i].still_old += still != 0;
      if (v[i].early) { /* why a round does not count, and the times of each wrong one, from the start of queue 1's packet */
         const int why = !at[0] || !at[2] || !at[3] || !at[8] || !at[9] ? 0 : us(at[8], at[0]) <= reads ? 1 : us(at[8], at[3]) >= floor_ ? 2 : !lines_ ? 3 : 4; c[i].why[why]++; c[i].wrong_why[why] += wrong; if (why == 1 || why == 4) { const double gap = us(at[8], at[0]); int b = 0; while (b < 7 && gap >= edge[b]) b++; c[i].gaps[b]++; c[i].wrong_gaps[b] += wrong; if (why == 4 && (!c[i].least || gap < c[i].least)) c[i].least = gap; } static uint32_t shown; uint32_t low = words, high = 0;
         for (uint32_t x = 0; x < words; x++) { const uint32_t p = permuted ? x * FACTOR & (words - 1) : x; if ((plain ? got[x] : got[x] ^ p) != WAS(0, w == TILES, 1 + k, p)) low = p < low ? p : low, high = p > high ? p : high; }
#define T_(x) (at[x] ? us(at[8], at[x]) : 0)
         if (wrong && shown++ < 100) printf("{\"driver\":\"none\",\"kernel\":\"%s\",\"gpu\":\"G%u%c\",\"test\":\"R8 early failure\",\"case\":\"%s\",\"reader\":\"%s\",\"size\":%u,\"round_is\":%d,\"stale_words\":%u,\"strange_words\":%u,\"first_word\":%u,\"last_word\":%u,\"slow\":%s,\"queue_1_first_reads_old\":%u,\"second_reads_old\":%u,\"lines\":%u,\"first_reads_take_at_most_us\":%.1f,\"queue_1_us\":[0,%.1f],\"tiling_us\":[%.1f,%.1f],\"fragments_us\":[%.1f,%.1f],\"reader_us\":[%.1f,%.1f]}\n",
            kernel, r.info.gpu_generation, r.info.gpu_variant, v[i].name, by[by_], size, why, stale, strange, low, high, k & 1 ? "true" : "false", olds, still, lines, reads, T_(9), T_(0), T_(1), T_(2), T_(3), T_(12), T_(13));
#undef T_
      }
      if (how == BETWEEN) { /* handed[1] is the reader, if it is a render. A compute reader starts after the render by its own time stamp: it is the control for old lines that are still there at that time */
         const bool queued = by_ == GET || qid_n == 2 && at[3] && handed[0] && handed[0] < at[3] && handed[1] >= handed[0] && handed[1] < at[3], after = at[3] && at[by_ == GET ? 12 : 10] >= at[3]; c[i].handed += queued; c[i].after_end += after;
         if (queued && after && kept && at[13] && us(at[8], at[13]) < floor_) { uint32_t old_ = 0, back = FACTOR; while (back * FACTOR != 1) back *= 2 - back * FACTOR; /* the word that thread x read is x * FACTOR */ for (uint32_t x = 0; x < lines; x++) { const uint32_t row = x * (uint32_t)(FACTOR << 4) & (words - 1), l = row / 16; if (!armed[l] || (got2[x] ^ row) != WAS(0, was_, 1 + last_, row + 1 + 4 * o)) continue; for (uint32_t p = row; p < row + 16; p++) old_ += (plain ? got[p] : got[by_ == GET ? p * back & (words - 1) : p] ^ p) == WAS(0, was_, 1 + last_, p); }
            c[i].kept_on++; c[i].wrong_on += wrong; c[i].lines_on += kept; c[i].stale_on += old_; } }
      if (!lines_) continue;
      c[i].held++; c[i].wrong_held += wrong; if (at[12] && at[13]) c[i].after += us(at[3], at[12]), c[i].runs += us(at[12], at[13]); c[i].inside += inside; c[i].wrong_inside += inside && wrong; c[i].armed += lines_; c[i].kept += kept; c[i].fresh += fresh; c[i].stale_in += in; c[i].stale_out += stale - in;
   }
#undef PUSH_Q1
   for (uint32_t i = 0; more && i < cases; i++) if (c[i].rounds) printf("{\"driver\":\"none\",\"kernel\":\"%s\",\"gpu\":\"G%u%c\",\"test\":\"%s\",\"size\":%u,\"case\":\"%s\",\"reader\":\"%s\",\"pause_us\":%u,\"tiling_waits\":%s,\"queue_1\":\"%s\",%s,\"rounds\":%llu,\"wrong\":%llu,\"stale_words\":%llu,\"strange_words\":%llu,\"without_time_stamps\":[%llu,%llu],\"queue_1_read_old\":[%llu,%llu],\"queue_1_still_old_at_its_end\":%llu,\"with_armed_lines\":[%llu,%llu],\"old_words_in_armed_lines\":%llu,\"old_words_elsewhere_then\":%llu}\n",
      kernel, r.info.gpu_generation, r.info.gpu_variant, table[mode].name, size, v[i].name, by[v[i].reader], v[i].pause, v[i].reader == GET ? "null" : v[i].ta ? "true" : "false", v[i].idle ? "idle" : "reads", pair_, L(c[i].rounds), L(c[i].wrong), L(c[i].stale), L(c[i].strange), L(c[i].wrong_plain), L(c[i].plain), L(c[i].wrong_old), L(c[i].read_old), L(c[i].still_old), L(c[i].wrong_held), L(c[i].held), L(c[i].stale_in), L(c[i].stale_out));
#define FIVE(x) L(c[i].x[0]), L(c[i].x[1]), L(c[i].x[2]), L(c[i].x[3]), L(c[i].x[4])
   for (uint32_t i = 0; !more && i < cases; i++) if (c[i].rounds) printf("{\"driver\":\"none\",\"kernel\":\"%s\",\"gpu\":\"G%u%c\",\"test\":\"%s\",\"size\":%u,\"case\":\"%s\",\"reader\":\"%s\",\"cpu\":\"%s\",%s,\"rounds\":%llu,\"wrong\":%llu,\"stale_words\":%llu,\"strange_words\":%llu,\"rounds_with_armed_lines\":%llu,\"wrong_of_those\":%llu,\"reader_done_while_queue_1_ran\":[%llu,%llu],\"armed_lines\":%llu,\"second_reads_old\":%llu,\"second_reads_new\":%llu,\"old_words_in_armed_lines\":%llu,\"old_words_elsewhere\":%llu,\"queue_1_spins_at_least_us\":%.0f,\"queue_1_starts_after_the_write_us\":%.0f,\"write_us\":%.0f,\"tiling_stamp\":%s,\"early_rounds\":\"no stamp, reads not over before tiling, write not over before the second reads, no old line, counted\",\"early\":[%llu,%llu,%llu,%llu,%llu],\"wrong_early\":[%llu,%llu,%llu,%llu,%llu],\"gap_edges_us\":[-100,0,10,20,50,100,300],\"gaps\":[%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu],\"wrong_by_gap\":[%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu],\"least_gap_counted_us\":%.1f,\"first_reads_take_at_most_us\":%.1f,\"sent_within_us\":%u,\"reader_starts_after_the_write_us\":%.1f,\"reader_us\":%.1f}\n",
      kernel, r.info.gpu_generation, r.info.gpu_variant, table[mode].name, size, v[i].name, by[v[i].reader], busy ? "busy" : "idle", pair_, L(c[i].rounds), L(c[i].wrong), L(c[i].stale), L(c[i].strange), L(c[i].held), L(c[i].wrong_held), L(c[i].wrong_inside), L(c[i].inside), L(c[i].armed), L(c[i].kept), L(c[i].fresh), L(c[i].stale_in), L(c[i].stale_out), floor_, sums[i] ? sum[i][0] / sums[i] : 0, sums[i] ? sum[i][1] / sums[i] : 0, tiling_stamp ? "true" : "false", FIVE(why), FIVE(wrong_why), FIVE(gaps), L(c[i].gaps[5]), L(c[i].gaps[6]), L(c[i].gaps[7]), FIVE(wrong_gaps), L(c[i].wrong_gaps[5]), L(c[i].wrong_gaps[6]), L(c[i].wrong_gaps[7]), c[i].least, reads, sent_after, c[i].held ? c[i].after / c[i].held : 0, c[i].held ? c[i].runs / c[i].held : 0);
   for (uint32_t i = 0; mode == PACKET_BETWEEN && i < cases; i++) if (v[i].how == BETWEEN) printf("{\"driver\":\"none\",\"kernel\":\"%s\",\"gpu\":\"G%u%c\",\"test\":\"R8 between, what counts\",\"size\":%u,\"case\":\"%s\",\"reader\":\"%s\",\"rounds\":%llu,\"wrong\":%llu,\"reader_handed_to_the_gpu_before_the_render_ended\":%llu,\"reader_tiled_after_the_render_ended\":%llu,\"both_and_lines_still_old_after_the_reader\":%llu,\"wrong_of_those\":%llu,\"such_lines\":%llu,\"old_words_in_them\":%llu}\n",
      kernel, r.info.gpu_generation, r.info.gpu_variant, size, v[i].name, by[v[i].reader], L(c[i].rounds), L(c[i].wrong), L(c[i].handed), L(c[i].after_end), L(c[i].kept_on), L(c[i].wrong_on), L(c[i].lines_on), L(c[i].stale_on));
   fflush(stdout);
}

/* ---- R1last: is a wait for the last render of a queue also one for those before it? ---- */
static void
r1_last(double seconds, uint32_t size)
{
   /* A stores a value in every pixel, one tile of it 400 us late, or its vertex shaders write a buffer for as long. B, a kick of its own, is tiny, has nothing to do with A and names no wait. The reader is let go by B's end
    * and looks at what A wrote, the late part first. Controls: a store of a tiny packet on another queue instead of B; the moment when B's shader has run; no wait at all. */
   enum { PIXELS, BUFFER, KINDS }; enum { CPU, OTHER_QUEUE, OWN, OWN_OTHER }; /* who reads: the CPU, compute on q2, B's own fragments, those of a B on q2 */ enum { LAST, RUNS, OTHER_PACKET, AT_ONCE, FIRST }; /* what lets it go */
   static const struct { const char *name; enum role role; int kind, who, after; uint32_t weight; bool chain; } v[] = {
      {"the CPU waits for the last render", VARIANT, PIXELS, CPU, LAST, 4}, {"the CPU goes by a store of the last render's shader", CONTROL, PIXELS, CPU, RUNS, 2}, {"the CPU goes by a store of a tiny packet on another queue", CONTROL, PIXELS, CPU, OTHER_PACKET, 1}, {"the CPU waits for the first render", REFERENCE, PIXELS, CPU, FIRST, 1},
      {"the CPU waits for the last of three, which waits for the second", VARIANT, PIXELS, CPU, LAST, 2, true}, {"compute on another queue waits for the last render", VARIANT, PIXELS, OTHER_QUEUE, LAST, 4}, {"compute on another queue waits for the last of three, which waits for the second", VARIANT, PIXELS, OTHER_QUEUE, LAST, 2, true},
      {"compute on another queue, no wait", CONTROL, PIXELS, OTHER_QUEUE, AT_ONCE, 1},
      {"the last render's own fragments", VARIANT, BUFFER, OWN, LAST, 4}, {"the fragments of a render on another queue, no wait", CONTROL, BUFFER, OWN_OTHER, AT_ONCE, 1}, {"the CPU waits for the last render", VARIANT, BUFFER, CPU, LAST, 2}, {"the CPU goes by a store of a tiny packet on another queue", CONTROL, BUFFER, CPU, OTHER_PACKET, 1},
      {"the CPU waits for the first render", REFERENCE, BUFFER, CPU, FIRST, 1}, {"compute on another queue waits for the last render", VARIANT, BUFFER, OTHER_QUEUE, LAST, 2}, {"compute on another queue, no wait", CONTROL, BUFFER, OTHER_QUEUE, AT_ONCE, 1}};
   enum { TILE = 32 * 32, MARK = 0x4000 }; const uint32_t words[KINDS] = {size * size, VERTICES}, strong = enc_barrier_words(&r).strong_memory; struct raw_mem a = raw_alloc(&r, words[0] * 4, RAW_READBACK), vb = raw_alloc(&r, SLOTS * 8, RAW_READBACK), out = raw_alloc(&r, (words[0] > SLOTS * 2 ? words[0] : SLOTS * 2) * 4, RAW_READBACK);
   struct raw_mem bt = raw_alloc(&r, TILE * 4, RAW_READBACK), mark = raw_alloc(&r, TILE * 4, RAW_READBACK), xm = raw_alloc(&r, TILE * 4, RAW_DATA), junk = raw_alloc(&r, 4096, RAW_DATA); struct built *A[KINDS][VALUES], B[KINDS], X; idle_build(); settle(&idle);
   struct { uint64_t rounds[3], wrong[3], words, strange, waits, still, open, timed[3], tiled_first[3], ended_first[3]; double gap[3]; } c[N(v)] = {0}; for (uint32_t i = 0; i < N(v); i++) for (int w = 0; w < 3; w++) c[i].gap[w] = 1e9;
#define SLOW(b, value, n) do { struct pass p = pass(size, a.va, 4); p.layers[p.layer_count++] = (struct layer){.grid = whole, .color = {value, value, value, value}}; p.layers[p.layer_count++] = (struct layer){.grid = {1, 0, size - 32, size - 32, 0, 0, 32, 32}, .fragment = "rl_slow", .color = {value, n}}; b = calloc(1, sizeof(*b)); build_pass(&r, &p, b); } while (0)
   uint32_t slow_[KINDS]; for (int g = 0; g < KINDS; g++) { double took[2] = {1e9, 1e9}; for (int s = 0; s < 2; s++) { struct built *b; if (g) b = vput(xm.va, vb.va, 1, s ? 1000 : 1, VERTICES); else SLOW(b, 1, s ? 1000 : 1); for (int n = 0; n < 5; n++) { push(&q, b, 1, 1, 0); kick(&q); finish(); trace_read(); const struct times t = stamp(0); const double d = us(t.t[g ? 0 : 2], t.t[g ? 1 : 3]); if (d < took[s]) took[s] = d; } }
      const double each = (took[1] - took[0]) / 1000; slow_[g] = each > 0.02 ? 400 / each : 20000; fprintf(stderr, "R1last: %s take %.1f us, %.1f with 1000 turns, now %u turns\n", g ? "vertex shaders" : "fragments", took[0], took[1], slow_[g]); }
   for (uint32_t i = 0; i < VALUES; i++) { const uint32_t n0 = slow_[0] / 4 + rnd(slow_[0]), n1 = slow_[1] / 4 + rnd(slow_[1]) + 1; SLOW(A[0][i], 1 + i, n0); A[1][i] = vput(xm.va, vb.va, 1 + i, n1, VERTICES); }
#undef SLOW
   struct pass p = pass(32, bt.va, 4); const uint64_t late = vb.va + 4 * (VERTICES - TILE); p.layers[p.layer_count++] = (struct layer){.grid = whole, .fragment = "rl_fput", .color = {MARK, 1, mark.va, mark.va >> 32}, .width = 32}; build_pass(&r, &p, &B[PIXELS]);
   p.layers[0] = (struct layer){.grid = whole, .fragment = "rl_fget", .color = {0, 0, late, late >> 32}, .width = 32}; build_pass(&r, &p, &B[BUFFER]); struct pass xp = pass(32, junk.va, 4); build_pass(&r, &xp, &X);
   const struct program read[KINDS] = {get(a.va, out.va, words[0]), get(vb.va, out.va, SLOTS * 2)}, tiny = put(0, mark.va, MARK, 1); static uint32_t copy[1 << 20]; if (words[0] > N(copy)) DIE("too large"); uint32_t last[KINDS] = {0, 0}; uint64_t cycle = 0; volatile uint32_t *const seen_mark = mark.cpu;
   compute_flags = r.info.feat_compat & DRM_AURORA_FEAT_COMPUTE_NO_QUERY_ACCESS ? DRM_AURORA_COMPUTE_NO_QUERY_ACCESS : 0; /* or the kernel waits on the CPU for the time stamps */
   for (int g = 0; g < KINDS; g++) { push(&q, A[g][0], 1, 1, -1); kick(&q); finish(); trace_read(); } settle(&idle);
   for (const double stop = raw_now() + seconds; raw_now() < stop; cycle++) for (uint32_t i = 0; i < N(v); i++) for (uint32_t n = 0; n < v[i].weight; n++) {
      doing = v[i].name; const int g = v[i].kind, who = v[i].who, after = v[i].after; uint32_t k = rnd(VALUES - 1); k += k >= last[g]; const uint32_t before = last[g]; last[g] = k; const bool tm = cycle & 1; need_n = 0; seen_mark[0] = 0; memset(bt.cpu, 0, bt.size);
      push(&q, A[g][k], 0, 0, tm ? 0 : -1); kick(&q); uint32_t go = 0; /* the kick that lets the reader go */
      if (after == OTHER_PACKET) { compute_to = &q2; struct job j = begin(); launch(&j, &tiny, 64, 1); send_with(&j, 0, 1, strong); compute_to = &q; kick(&q2); }
      if (v[i].chain) { push(&q, &X, 0, 0, -1); kick(&q); }
      if (after == OTHER_PACKET) { const double end = raw_now() + 2; while (!seen_mark[0]) if (raw_now() > end) DIE("the store never came"); } /* B would write the same mark */
      struct raw_queue *const to = who == OWN_OTHER ? &q2 : &q; if (after != OTHER_PACKET) push(to, &B[g], 0, v[i].chain, tm ? 1 : -1); if (after == LAST) go = kicks; if (after != OTHER_PACKET) kick(to);
      const uint32_t w = words[g]; uint32_t bad = 0, strange = 0;
#define LOOK(got, want, was) do { const uint32_t got_ = got; if (got_ != (want)) { bad++; strange += got_ != (was); } } while (0)
      if (who == CPU) {
         c[i].waits++; c[i].still += !finished(0); if (after == RUNS || after == OTHER_PACKET) { const double end = raw_now() + 2; while (!seen_mark[0]) if (raw_now() > end) DIE("the store never came"); } else wait_for(go);
         c[i].open += !finished(0); __atomic_thread_fence(__ATOMIC_SEQ_CST); const uint32_t *const from = g ? vb.cpu : a.cpu, part = g ? TILE : 32 * size; memcpy(copy + w - part, from + w - part, part * 4); memcpy(copy, from, (w - part) * 4);
         for (uint32_t o = 0; o < w; o++) LOOK(copy[o], g ? o ^ (1 + k) : 1 + k, g ? o ^ (1 + before) : 1 + before);
      } else if (who == OTHER_QUEUE) {
         compute_to = &q2; struct job j = begin(); const uint32_t all = g ? SLOTS * 2 : w; launch(&j, &read[g], all, 1); send_with(&j, 0, 1, strong); compute_to = &q; if (after == LAST) kick_after(&q2, go); else kick(&q2);
         c[i].waits++; c[i].still += !finished(0);
      }
      finish(); trace_read(); const struct times ta = stamp(0), tb = stamp(1); const int where = after == OTHER_PACKET ? UNKNOWN : qid_n != 2u + v[i].chain ? UNKNOWN : qids[0] == qids[qid_n - 1] ? SAME : OTHER;
      if (who == OTHER_QUEUE) for (uint32_t o = 0, all = g ? SLOTS * 2 : w; o < all; o++) { const uint32_t at = o * FACTOR & (all - 1); if (at < w) LOOK(((uint32_t *)out.cpu)[o] ^ at, g ? at ^ (1 + k) : 1 + k, g ? at ^ (1 + before) : 1 + before); }
      if (who >= OWN) for (uint32_t o = 0; o < TILE; o++) { const uint32_t at = VERTICES - TILE + o; LOOK(((uint32_t *)bt.cpu)[o] ^ o, at ^ (1 + k), at ^ (1 + before)); }
#undef LOOK
      c[i].rounds[where]++; c[i].wrong[where] += bad != 0; c[i].words += bad; c[i].strange += strange;
      if (tm && after != OTHER_PACKET) { c[i].timed[where]++; c[i].tiled_first[where] += tb.t[1] < ta.t[1]; c[i].ended_first[where] += tb.t[3] < ta.t[3]; const double d = us(ta.t[3], tb.t[3]); if (d < c[i].gap[where]) c[i].gap[where] = d; }
      const uint32_t *const now = g ? vb.cpu : a.cpu; for (uint32_t o = 0; o < w; o += 97) if (now[o] != (g ? o ^ (1 + k) : 1 + k)) DIE("the programs are wrong: word %u is %x when all is over, %s", o, now[o], v[i].name);
      settle(&idle);
   }
   for (uint32_t i = 0; i < N(v); i++) { bool failed = false; for (uint32_t x = 0; x < N(v); x++) if (v[x].role == CONTROL && v[x].kind == v[i].kind && v[x].who == (v[i].who == OWN ? OTHER_QUEUE : v[i].who)) /* tiling runs in order between queues, too, so a render on another queue is no control for OWN */ failed |= c[x].wrong[0] + c[x].wrong[1] + c[x].wrong[2] != 0;
      const uint64_t bad = c[i].wrong[0] + c[i].wrong[1] + c[i].wrong[2];
#define THREE(x) L(c[i].x[SAME]), L(c[i].x[OTHER]), L(c[i].x[UNKNOWN])
#define GAP(w) (c[i].timed[w] ? c[i].gap[w] : 0)
      printf("{\"driver\":\"none\",\"kernel\":\"%s\",\"gpu\":\"G%u%c\",\"test\":\"R1 last\",\"size\":%u,\"slow_part\":\"%s\",\"case\":\"%s\",\"role\":\"%s\",\"cpu\":\"%s\",\"pairs\":\"same, other, unknown\",\"rounds\":[%llu,%llu,%llu],\"wrong\":[%llu,%llu,%llu],\"wrong_words\":%llu,\"not_old_either\":%llu,\"first_still_ran_when_the_wait_began\":[%llu,%llu],\"first_not_reported_when_the_wait_ended\":%llu,"
             "\"timed\":[%llu,%llu,%llu],\"last_tiled_before_the_first\":[%llu,%llu,%llu],\"last_ended_before_the_first\":[%llu,%llu,%llu],\"least_end_gap_us\":[%.2f,%.2f,%.2f],\"result\":\"%s\"}\n",
             kernel, r.info.gpu_generation, r.info.gpu_variant, size, v[i].kind ? "vertex shaders" : "fragments", v[i].name, v[i].role == CONTROL ? "control" : v[i].role == REFERENCE ? "reference" : "variant", busy ? "busy" : "idle", THREE(rounds), THREE(wrong), L(c[i].words), L(c[i].strange), L(c[i].still), L(c[i].waits), L(c[i].open),
             THREE(timed), THREE(tiled_first), THREE(ended_first), GAP(SAME), GAP(OTHER), GAP(UNKNOWN), v[i].role == CONTROL ? (bad ? "control failed" : "control never failed") : bad ? "fails" : failed ? "passes" : "no result"); }
#undef THREE
#undef GAP
   fflush(stdout);
}

/* ---- R4tiling: compute reads what A's vertex shaders wrote, once A's tiling half is over and while its fragments still run ---- */
static void
r4_tiling(double seconds)
{
   const struct barrier_words bw = enc_barrier_words(&r); enum how_ { TILED, EARLY, WHOLE }; const struct { const char *name; enum role role; bool alias; uint32_t head; enum how_ how; } v[] = {{"same address, no word", VARIANT}, {"second address, no word", CONTROL, true},
      {"second address, weak", VARIANT, true, bw.weak}, {"second address, strong", VARIANT, true, bw.strong}, {"second address, memory", VARIANT, true, bw.strong_memory}, {"same address, does not wait for the tiling half", CONTROL, false, 0, EARLY}, {"second address, memory, after the whole render", REFERENCE, true, bw.strong_memory, WHOLE}};
   enum { SIZE = 256 }; struct raw_mem b = raw_alloc(&r, SLOTS * 8, RAW_DATA), b2 = raw_alias(&r, &b, 0), out = raw_alloc(&r, SLOTS * 4, RAW_READBACK), junk = raw_alloc(&r, SLOTS * 4, RAW_DATA), t = raw_alloc(&r, SIZE * SIZE * 4, RAW_DATA);
   const struct program read[2] = {get(b.va, out.va, SLOTS), get(b2.va, out.va, SLOTS)}, warm[2] = {get(b.va, junk.va, SLOTS), get(b2.va, junk.va, SLOTS)}; struct built *A[VALUES]; struct count c[N(v)] = {0}; uint32_t spins = 1000, last = 0; uint64_t late = 0; double whole = 0; idle_build();
   for (uint32_t i = 0; i < VALUES; i++) for (;; spins *= 2) { /* until the fragments take 3 ms; far from the watchdog's two seconds */
      A[i] = calloc(1, sizeof(*A[i])); struct pass p = pass(SIZE, t.va, 4); struct layer l = {.vertex = "rl_vput", .vertex_uniform_count = 4, .vertices = VERTICES}; memcpy(l.vertex_uniforms, (uint32_t[]){b.va, b.va >> 32, 1 + i, 30 + rnd(300)}, 16); p.layers[p.layer_count++] = l;
      p.layers[p.layer_count++] = (struct layer){.grid = {1, 0, 0, 0, 0, 0, SIZE, SIZE}, .fragment = "rl_slow", .color = {1, spins}}; build_pass(&r, &p, A[i]); if (i) break;
      whole = alone(A[i]); if (whole > 3e-3 || spins > 500000) break;
   }
   push(&q, A[0], 1, 1, -1); kick(&q); finish(); settle(&idle);
   for (const double stop = raw_now() + seconds; raw_now() < stop;) for (uint32_t i = 0; i < N(v); i++) {
      doing = v[i].name; uint32_t k = rnd(VALUES - 1); k += k >= last; const struct content now = {true, 1 + k}, old = {true, 1 + last}; last = k; need_n = 0; volatile uint64_t *const at = (uint64_t *)ts.cpu; /* 1, 3: tiling and fragments ended; 8, 9: compute */
      struct job j = begin(); launch(&j, &warm[v[i].alias], SLOTS, 1); send_with(&j, 1, 1, 0); memset(ts.cpu, 0, 128); /* fills the caches with the old words right before A */
      struct raw_render p = A[k]->packet; p.pkt.ta_prior_render = p.pkt.frag_prior_render = p.pkt.ta_prior_compute = p.pkt.frag_prior_compute = 1; p.times = (struct drm_aurora_sub_timestamps){.ta_start_va = ts.va, .ta_end_va = ts.va + 8, .frag_start_va = ts.va + 16, .frag_end_va = ts.va + 24}; raw_push_render(&q, &p); kick(&q); if (v[i].how == WHOLE) wait_for(0); else if (v[i].how == TILED) spin(rnd(1 + (uint32_t)(whole * 1e6)));
      j = begin(); if (v[i].head) enc_barrier(&r, &j.s, v[i].head); launch(&j, &read[v[i].alias], SLOTS, 1); compute_stamp = ts.va + 64; send_with(&j, 0, 1, bw.strong_memory); compute_stamp = 0; kick(&q); finish(); trace_read();
      const bool during = at[9] && at[9] < at[3] && (v[i].how == EARLY || at[1] && at[1] <= at[8]); if (!during && v[i].how != WHOLE) { late++; continue; }
      c[i].timed++; c[i].end_early += during; judge(&c[i], UNKNOWN, out.cpu, SLOTS, SLOTS, PERMUTED, 0, now, old);
   }
   const char *names[N(v)]; enum role roles[N(v)]; for (uint32_t i = 0; i < N(v); i++) names[i] = v[i].name, roles[i] = v[i].role;
   char setup[96]; snprintf(setup, sizeof(setup), "\"read_as\":\"buffer in a compute shader\",\"rounds_not_counted\":%llu", L(late)); report("R4 tiling", setup, names, roles, c, N(v));
   if (late) fprintf(stderr, "%llu rounds not counted: compute did not run between the end of tiling and the end of the render\n", L(late));
}

/* ---- R9: the end of a render as other work sees it ---- */
static void
r9(double seconds, uint32_t size)
{
   static const char *const read_as[] = {"target as a buffer", "target as a texture", "buffer written by vertex shaders"}; enum how_ { ONE, SYNC, HOST, EARLY, EARLY2 };
   static const struct { const char *name; enum role role; enum how_ how; } v[] = {{"same queue, wait", VARIANT, ONE}, {"another queue, waits for the sync object", VARIANT, SYNC}, {"another queue, the CPU waits first", REFERENCE, HOST},
      {"same queue, no wait", CONTROL, EARLY}, {"another queue, no wait", CONTROL, EARLY2}};
   const uint32_t words = size * size, strong = enc_barrier_words(&r).strong_memory; struct raw_mem a = raw_alloc(&r, words * 4, RAW_DATA), out = raw_alloc(&r, words * 4 > SLOTS * 4 ? words * 4 : SLOTS * 4, RAW_READBACK), xm = raw_alloc(&r, 4096, RAW_DATA), vb = raw_alloc(&r, SLOTS * 8, RAW_DATA);
   struct built *A[3][VALUES]; struct count c[3][N(v)] = {0}; idle_build(); for (uint32_t i = 0; i < VALUES; i++) A[0][i] = A[1][i] = writer(size, 4, a.va, 1 + i, i & 3, 0), A[2][i] = vput(xm.va, vb.va, 1 + i, 30 + rnd(1000), VERTICES);
   const struct program read[3] = {get(a.va, out.va, words), fetch(size, a.va, out.va), get(vb.va, out.va, SLOTS)}; uint32_t last[2] = {0, 0}; push(&q, A[0][0], 1, 1, -1); push(&q, A[2][0], 1, 1, -1); kick(&q); finish(); settle(&idle);
   for (const double stop = raw_now() + seconds; raw_now() < stop;) for (uint32_t s = 0; s < 3; s++) for (uint32_t i = 0; i < N(v); i++) {
      doing = v[i].name; const uint32_t before = last[s == 2], n = s == 2 ? SLOTS : words; uint32_t k = rnd(VALUES - 1); k += k >= before; last[s == 2] = k; const enum how_ how = v[i].how; struct raw_queue *to = how == ONE || how == EARLY ? &q : &q2;
      push(&q, A[s][k], 1, 1, -1); kick(&q); if (how == HOST) wait_for(0);
      need_n = 0; struct job j = begin(); launch(&j, &read[s], s == 1 ? size : n, s == 1 ? size : 1); enc_barrier(&r, &j.s, strong); enc_end(&r, &j.s); cs_used += j.s.len; /* no word in front: it would give the stores time. The case where the CPU waits tells a cached old value from a late store */
      raw_push(to, &(struct raw_compute){.stream = j.s.va, .stream_end = j.s.va + j.s.len, .prior_render = how == ONE, .prior_compute = 1, .programs = &need[j.first], .program_count = need_n - j.first});
      if (how == SYNC) kick_after(to, 0); else kick(to);
      finish(); trace_read(); judge(&c[s][i], UNKNOWN, out.cpu, n, n, s == 1 ? DIRECT : PERMUTED, 0, (struct content){s == 2, 1 + k}, (struct content){s == 2, 1 + before});
   }
   const char *names[N(v)]; enum role roles[N(v)]; for (uint32_t i = 0; i < N(v); i++) names[i] = v[i].name, roles[i] = v[i].role;
   for (uint32_t s = 0; s < 3; s++) { char setup[96]; snprintf(setup, sizeof(setup), "\"size\":%u,\"read_as\":\"%s\"", size, read_as[s]); report("R9", setup, names, roles, c[s], N(v)); }
}

/* ---- R10: vertex work, fragments and compute read a buffer that fragment shaders stored to. The early end of a render may come before such stores have
 * arrived, and how early depends on what else uses the memory: run it "busy". ---- */
static void
r10(double seconds, uint32_t size)
{
   enum { BY_VERTEX, BY_FRAGMENT, BY_COMPUTE, READERS }; static const char *const read_as[READERS] = {"buffer in a vertex shader", "buffer in a fragment shader", "buffer in a compute shader"};
   static const struct { const char *name; uint32_t reader; enum role role; uint32_t ta, frag; bool alias, two; } v[] = {
      {"tiling waits", BY_VERTEX, VARIANT, 1, 1}, {"fragment waits", BY_VERTEX, CONTROL, 0, 1}, {"no wait", BY_VERTEX, CONTROL, 0, 0}, {"tiling waits, second address", BY_VERTEX, CONTROL, 1, 1, true},
      {"fragment waits", BY_FRAGMENT, VARIANT, 0, 1}, {"tiling waits", BY_FRAGMENT, VARIANT, 1, 1}, {"no wait", BY_FRAGMENT, CONTROL, 0, 0}, {"tiling waits, second address", BY_FRAGMENT, CONTROL, 1, 1, true},
      {"compute waits", BY_COMPUTE, VARIANT, 1, 1}, {"no wait", BY_COMPUTE, CONTROL, 0, 0}, {"compute waits, second address", BY_COMPUTE, CONTROL, 1, 1, true}, {"another queue, waits for the sync object", BY_COMPUTE, VARIANT, 1, 1, false, true}, {"another queue, no wait", BY_COMPUTE, CONTROL, 0, 0, false, true}};
   if (size > 256) size = 256; const uint32_t words = size * size; struct raw_mem a = raw_alloc(&r, words * 4, RAW_DATA), a2 = raw_alias(&r, &a, 0), out = raw_alloc(&r, words * 4 > VERTICES * 4 ? words * 4 : VERTICES * 4, RAW_READBACK), junk = raw_alloc(&r, out.size, RAW_DATA);
   struct raw_mem ta_ = raw_alloc(&r, words * 4, RAW_DATA), tw = raw_alloc(&r, 4096, RAW_DATA), tb = raw_alloc(&r, 4096, RAW_DATA); /* targets in buffers of their own: the kernel orders renders that share one */
   struct built *A[VALUES], *R[2][2][2]; struct program C[2][2]; struct count c[N(v)] = {0}; idle_build(); fill(&a, words);
   for (uint32_t i = 0; i < VALUES; i++) { A[i] = calloc(1, sizeof(*A[i])); struct pass p = pass(size, ta_.va, 4); p.layers[p.layer_count++] = (struct layer){.grid = whole, .fragment = "rl_fput", .color = {1 + i, 1 << rnd(6), a.va, a.va >> 32}, .width = size}; build_pass(&r, &p, A[i]); }
   for (int w = 0; w < 2; w++) for (int i = 0; i < 2; i++) { /* w: the read that fills the caches with the old words */
      const uint64_t at = i ? a2.va : a.va, to = w ? junk.va : out.va; C[w][i] = get(at, to, words); R[w][BY_VERTEX][i] = vertices(w ? tw.va : tb.va, "rl_vget", (uint32_t[]){at, at >> 32, to, to >> 32, FACTOR, words - 1}, 6, VERTICES, 0);
      struct pass p = pass(size, to, 4); p.layers[p.layer_count++] = (struct layer){.grid = whole, .fragment = "rl_fget", .color = {0, 0, at, at >> 32}, .width = size}; R[w][BY_FRAGMENT][i] = calloc(1, sizeof(struct built)); build_pass(&r, &p, R[w][BY_FRAGMENT][i]);
   }
   uint32_t last = 0; push(&q, A[0], 1, 1, -1); kick(&q); finish(); settle(&idle);
   for (const double stop = raw_now() + seconds; raw_now() < stop;) for (uint32_t i = 0; i < N(v); i++) {
      doing = v[i].name; uint32_t k = rnd(VALUES - 1); k += k >= last; const uint32_t g = v[i].reader, before = last; last = k; need_n = 0; struct raw_queue *const to = v[i].two ? &q2 : &q;
      if (g == BY_COMPUTE) { compute_to = to; struct job j = begin(); launch(&j, &C[1][v[i].alias], words, 1); send(&j, 1, 1); compute_to = &q; if (v[i].two) { kick(to); wait_for(0); } } else push(&q, R[1][g][v[i].alias], 1, 1, -1);
      struct raw_render p = A[k]->packet; p.pkt.ta_prior_render = p.pkt.frag_prior_render = p.pkt.ta_prior_compute = p.pkt.frag_prior_compute = 1; raw_push_render(&q, &p); if (v[i].two || rnd(2)) kick(&q); /* the reader now comes in the same kick or in one of its own */
      if (g == BY_COMPUTE) { compute_to = to; struct job j = begin(); launch(&j, &C[0][v[i].alias], words, 1); send(&j, v[i].two ? 0 : v[i].ta, 1); compute_to = &q; } else push(&q, R[0][g][v[i].alias], v[i].ta, v[i].frag, -1);
      if (v[i].two && v[i].ta) kick_after(to, 1); else kick(to);
      finish(); trace_read(); const int where = g == BY_COMPUTE || qid_n != 3 ? UNKNOWN : qids[1] == qids[2] ? SAME : OTHER;
      if (judge(&c[i], where, out.cpu, g == BY_VERTEX ? VERTICES : words, words, g == BY_FRAGMENT ? DIRECT : PERMUTED, 0, (struct content){g != BY_FRAGMENT, 1 + k}, (struct content){g != BY_FRAGMENT, 1 + before}) && v[i].role != CONTROL)
         failure("R10", read_as[g], size, c[i].rounds[where], where, 0, out.cpu, g == BY_FRAGMENT ? words : 1, 1 + k);
      settle(&idle);
   }
   for (uint32_t g = 0; g < READERS; g++) {
      const char *names[N(v)]; enum role roles[N(v)]; struct count mine[N(v)]; uint32_t n = 0; static const char *const test[READERS] = {"R10 vertex", "R10 fragment", "R10 compute"}; for (uint32_t i = 0; i < N(v); i++) if (v[i].reader == g) names[n] = v[i].name, roles[n] = v[i].role, mine[n++] = c[i];
      char setup[96]; snprintf(setup, sizeof(setup), "\"size\":%u,\"read_as\":\"%s\"", size, read_as[g]); report(test[g], setup, names, roles, mine, n);
   }
}

/* ---- C7render: the CPU looks as soon as a compute packet is reported done, while a long render still runs on the same queue or another ---- */
static void
c7_render(double seconds, uint32_t kb, bool flush) /* kb written in 4 packets */
{
   enum { SIZE = 1024 }; /* large enough that the render outlasts the compute packets */
   const struct barrier_words bw = enc_barrier_words(&r); static const struct { const char *name; uint32_t prot, gem; } map[] = {{"uncached", 0, 0}, {"cached, CPU cached", DRM_AURORA_VM_PROT_CACHED, DRM_AURORA_GEM_WRITEBACK}}; enum { PACKETS = 4, MOST = 1 << 18 }; const uint32_t WORDS = kb * 256 / PACKETS; if (WORDS > MOST) DIE("bad size");
   const struct { const char *name; enum role role; uint32_t tail; bool alone; } v[] = {{"compare without waiting", CONTROL, bw.strong_memory}, {"write", CONTROL, 0}, {"write weak", VARIANT, bw.weak}, {"write strong", VARIANT, bw.strong}, {"write memory", VARIANT, bw.strong_memory},
      {"write strong, then a packet with only the memory word", VARIANT, bw.strong, true}}; /* as a driver does that flushes before the CPU reads */
   const uint32_t n = N(v) - !flush;
   const uint32_t stores = r.agx3 ? 2 : 1; struct raw_mem t = raw_alloc(&r, SIZE * SIZE * 4, RAW_DATA); struct built *A = NULL;
   for (uint32_t spins = 1000; spins <= 1024000; spins *= 2) { /* until the render takes 3 ms; far from the watchdog's two seconds */
      A = calloc(1, sizeof(*A)); struct pass p = pass(SIZE, t.va, 4); p.layers[p.layer_count++] = (struct layer){.grid = {1, 0, 0, 0, 0, 0, 256, 256}, .fragment = "rl_slow", .color = {1, spins}}; build_pass(&r, &p, A);
      if (alone(A) > 3e-3) break;
   }
   static uint32_t copy[MOST];
   for (uint32_t m = 0; m < N(map); m++) {
      struct raw_mem b = raw_alloc_mapped(&r, PACKETS * WORDS * 4, map[m].prot, map[m].gem); fill(&b, WORDS);
      for (uint32_t s = 0; s < stores; s++) {
         struct program write[VALUES][PACKETS]; for (uint32_t i = 0; i < VALUES; i++) for (uint32_t j = 0; j < PACKETS; j++) write[i][j] = put(s, b.va + j * WORDS * 4, 1 + i, 1);
         for (uint32_t where = 0; where < 2; where++) {
            struct count c[N(v)] = {0}; uint32_t next = 0; uint64_t beside = 0, all = 0;
            for (const double stop = raw_now() + seconds / N(map) / stores / 2; raw_now() < stop;) for (uint32_t i = 0; i < n; i++) {
               const uint32_t k = next++ % VALUES; uint32_t bad = 0, strange = 0; need_n = 0; doing = v[i].name; struct raw_queue *other = where ? &q2 : &q;
               push(other, A, 1, 1, -1);
               kick(other); if (rnd(2)) spin(rnd(100));
               for (uint32_t j = 0; j < PACKETS; j++) { struct job w = begin(); launch(&w, &write[k][j], WORDS, 1); send_with(&w, 0, j != 0, v[i].tail); }
               if (v[i].alone) { struct job w = begin(); send_with(&w, 0, 1, bw.strong_memory); }
               kick(&q); const uint32_t mine = kicks - 1; if (v[i].role != CONTROL || !v[i].tail) { wait_for(mine); all++; beside += !finished(mine - 1); }
               for (uint32_t j = PACKETS; j-- > 0;) { __atomic_thread_fence(__ATOMIC_SEQ_CST); memcpy(copy, (uint32_t *)b.cpu + j * WORDS, WORDS * 4); for (uint32_t w = 0; w < WORDS; w++) { const uint32_t x = copy[w] ^ w; bad += x != 1 + k; strange += x - 1 >= VALUES; } }
               finish(); trace_read();
               c[i].rounds[UNKNOWN]++; c[i].bad[UNKNOWN] += bad != 0; c[i].strange += strange; c[i].stale += bad - (strange < bad ? strange : bad);
            }
            const char *names[N(v)]; enum role roles[N(v)]; for (uint32_t i = 0; i < N(v); i++) names[i] = v[i].name, roles[i] = v[i].role;
            char setup[200]; snprintf(setup, sizeof(setup), "\"mapping\":\"%s\",\"store\":\"%s\",\"packets\":%u,\"kb\":%u,\"beside\":\"%s\",\"render_still_ran\":%.2f", map[m].name, s ? "coherent" : "plain", PACKETS, kb, where ? "render on another queue" : "render on the same queue", (double)beside / all); report("C7 render", setup, names, roles, c, n);
         }
      }
   }
}

int
main(int argc, char **argv)
{
   struct utsname u; uname(&u); snprintf(kernel, sizeof(kernel), "%.*s", (int)strspn(u.release, "0123456789."), u.release); /* the rest may be a name somebody gave the build */
   bool allow_overflow = false;
   while (argc > 3 && (!strcmp(argv[argc - 1], "busy") || !strcmp(argv[argc - 1], "allow-overflow"))) {
      if (!strcmp(argv[argc - 1], "allow-overflow")) { allow_overflow = true; argc--; continue; }
      busy = true; argc--; const long cpus = sysconf(_SC_NPROCESSORS_ONLN); hammer_half = ((size_t)LOAD_MB << 20) / 2 / cpus; if (hammer_half > 32 << 20) hammer_half = 32 << 20;
      for (long n = cpus; n > 0; n--) { pthread_t t; void *mine = malloc(2 * hammer_half); if (!mine || pthread_create(&t, NULL, hammer, mine)) DIE("no thread or no memory to keep the CPUs busy"); }
   }
   if (argc < 3) DIE("usage: litmus_render <test> <seconds> [size] [seed]");
   const double seconds = atof(argv[2]); const uint32_t size = argc > 3 ? atoi(argv[3]) : 256; if (argc > 4) seed = strtoull(argv[4], NULL, 0) * 0x9E3779B97F4A7C15ull | 1;
   if (size < (!strncmp(argv[1], "C7render", 8) ? 16 : !strcmp(argv[1], "R8small") ? 32 : 64) || size > 4096 || size & (size - 1)) DIE("bad size");
   const int fl = fcntl(3, F_GETFL); traced = fl >= 0; if (traced) fcntl(3, F_SETFL, fl | O_NONBLOCK);
   raw_open(&r); raw_queue_open(&r, &q);
   raw_queue_open(&r, &q2); second_space(); ts = raw_alloc(&r, 4096, RAW_READBACK); ts2 = raw_alloc(&r2, 4096, RAW_READBACK); cs = raw_alloc(&r, 1 << 20, RAW_DATA);
   for (uint32_t i = 0; i < KICKS; i++) { struct drm_syncobj_create s = {0}; if (io(DRM_IOCTL_SYNCOBJ_CREATE, &s)) DIE("SYNCOBJ_CREATE"); sync_[i] = s.handle; }
   if (!strcmp(argv[1], "R1")) r1(seconds, size, argc > 5 ? atoi(argv[5]) : 4); else if (!strcmp(argv[1], "R1chain")) r1_chain(seconds, size, argc > 5 ? atoi(argv[5]) : 4); else if (!strcmp(argv[1], "R3")) r3(seconds); else if (!strcmp(argv[1], "R4")) r4(seconds, size); else if (!strcmp(argv[1], "R5")) r5(seconds, size); else if (!strcmp(argv[1], "R6")) r6(seconds, size, false); else if (!strcmp(argv[1], "R6image")) r6(seconds, size, true); else if (!strcmp(argv[1], "R10")) r10(seconds, size); else if (!strcmp(argv[1], "R6halves")) return r6_halves(seconds, size); else if (!strncmp(argv[1], "R6more", 6)) r6_more(seconds, size, argv[1] + 6);
   else if (!strcmp(argv[1], "R1tile")) r1_tile(seconds, size); else if (!strcmp(argv[1], "R8cure")) r8_cure(seconds); else if (!strcmp(argv[1], "R8curestores")) r8_cure_stores(seconds, false); else if (!strcmp(argv[1], "R8curekit")) r8_cure_stores(seconds, true); else if (!strcmp(argv[1], "R8curetime")) r8_cure_time(seconds); else if (!strcmp(argv[1], "R8curewho")) r8_cure_who(seconds); else if (!strcmp(argv[1], "R8overwrite")) r8_overwrite(seconds); else if (!strcmp(argv[1], "R8second")) r8_second(seconds, false); else if (!strcmp(argv[1], "R8swap")) r8_second(seconds, true); else if (!strcmp(argv[1], "R8queues")) r8_queues(seconds, argc > 4 ? atoi(argv[4]) % 3 : 0); else if (!strcmp(argv[1], "R8rare")) r8_rare(seconds); else if (!strcmp(argv[1], "R8names")) r8_names(seconds); else if (!strcmp(argv[1], "R8sizes")) r8_sizes(seconds); else if (!strcmp(argv[1], "R8argsmet")) r8_args_met(seconds); else if (!strcmp(argv[1], "R8more")) r8_more(seconds, size); else if (!strcmp(argv[1], "R8latestore")) r8_late_store(seconds); else if (!strcmp(argv[1], "R8args")) r8_args(seconds); else if (!strcmp(argv[1], "R8line")) r8_line(seconds); else if (!strcmp(argv[1], "R8late")) r8_late(seconds, size); else if (!strcmp(argv[1], "R8readers")) r8_readers(seconds, size, false); else if (!strcmp(argv[1], "R8word")) r8_readers(seconds, size, true); else if (!strcmp(argv[1], "R8held")) r8_held(seconds, size, HELD); else if (!strcmp(argv[1], "R8sparse")) r8_held(seconds, size, SPARSE); else if (!strcmp(argv[1], "R8stores")) r8_held(seconds, size, STORED); else if (!strcmp(argv[1], "R8early")) r8_held(seconds, size, FIRST_READS); else if (!strcmp(argv[1], "R8small")) r8_held(seconds, size, SMALL); else if (!strcmp(argv[1], "R8between")) r8_held(seconds, size, PACKET_BETWEEN); else if (!strcmp(argv[1], "R1last")) r1_last(seconds, size); else if (!strcmp(argv[1], "R7")) r7(seconds, size); else if (!strcmp(argv[1], "R8")) r8(seconds, size, false); else if (!strcmp(argv[1], "R8other")) r8(seconds, size, true); else if (!strcmp(argv[1], "R4tiling")) r4_tiling(seconds); else if (!strcmp(argv[1], "R9")) r9(seconds, size);
   else if (!strncmp(argv[1], "R2", 2)) {
      /* Filling tiler memory stopped an M1 (G13) until reboot (LITMUS-RENDER.md). Never run by default,
       * and hard-refuse on pre-G16 (G13/G14/G15), G18+, or multi-die chips even when opted in. */
      const bool chip_ok = r.info.gpu_generation >= 16 && r.info.gpu_generation <= 17 && r.info.hal_generation >= 200 && r.info.hal_generation < 400 && r.info.num_dies == 1;
      const bool opted_in = allow_overflow || getenv("RL_OVERFLOW") != NULL;
      if (!chip_ok || !opted_in) {
         const char *why = !chip_ok ? "R2 tiler-overflow test is disabled on pre-G16 (G13/G14/G15), G18+, and multi-die chips for firmware safety; single-die G16-G17 only"
                                    : "R2 tiler-overflow test requires explicit opt-in (--with-r2, allow-overflow, or RL_OVERFLOW=1)";
         printf("{\"driver\":\"none\",\"kernel\":\"%s\",\"gpu\":\"G%u%c\",\"test\":\"%s\",\"tiler_memory_ran_out\":false,\"result\":\"skipped for safety\",\"why\":\"%s\"}\n",
                kernel, r.info.gpu_generation, r.info.gpu_variant, !strcmp(argv[1], "R2") ? "R2" : "R2 probe", why);
         fflush(stdout);
         raw_refuse(&r, why);
      }
      uint32_t limit = argc > 5 ? atoi(argv[5]) : 256;
      if (allow_overflow && (!limit || limit > 256)) limit = 256;
      double tiling; idle_build(); side = raw_alloc(&r, size * size * 4, RAW_READBACK); side_t = pass(size, side.va, 4).target;
      if (!strcmp(argv[1], "R2")) overflow(seconds, size, limit, allow_overflow);
      else { struct raw_mem a = raw_alloc(&r, size * size * 4, RAW_DATA), out = raw_alloc(&r, size * size * 4, RAW_READBACK); enough(size, limit, &a, &out, &tiling, true, allow_overflow, raw_now() + (seconds > 0 ? seconds : 10)); }
   }
   else if (!strcmp(argv[1], "C4texture")) texture("C4 texture", seconds, false); else if (!strcmp(argv[1], "C2texture")) texture("C2 texture", seconds, true); else if (!strcmp(argv[1], "C7render") || !strcmp(argv[1], "C7renderflush")) c7_render(seconds, argc > 3 ? size : 256, argv[1][8]); else DIE("unknown test %s", argv[1]);
   return 0;
}
