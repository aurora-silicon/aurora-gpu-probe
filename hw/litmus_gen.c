/* Runs the schedules that tla/gpu/gen/litmus.py makes up, with random timing, and counts what every read returned.
 *
 * usage: litmus_gen <seconds> <seed> < schedules       litmus_gen check       litmus_gen read < schedules (can they all run? Needs no GPU)       litmus_gen cost       litmus_gen fills <seconds> <seed>       litmus_gen driver (is the GPU's driver one that this knows? Runs nothing)
 * fills: a few schedules that are built in, in short passes with a verdict for each, for the question whether a read that is on its way
 * puts old words back into a cache that a barrier has just emptied (LATE_FILLS in tla/gpu/ASSUMPTIONS.md). Compute only.
 *
 * litmus.py explains the text form. J and K are U and L through the second address. P, Q and Z are R with one word of every 64, 128 and 256 bytes. One letter more is for schedules written by hand: N reads the odd words of a location through the
 * second address. In a schedule with an N the writes and all other reads touch the even words only, so N shares cache lines with them and nothing else.
 * S and D are W and F through the second address. "0= Cx m Cx" ends a schedule with one: when all fences are signalled the CPU looks at each location, 1 ms later sends a packet with the memory word, waits for it and
 * looks again. Which store is on top may show only there.
 * E is N through the first address.
 * v, u, f, l, j, k and d are V to D without the word at the start of their stream that empties the shader cores' caches. Not for the M5: such a render has hung a chip of that family.
 * "Lx!": this render is sent right behind the packet with the H, before the CPU writes. It waits as its "+" says, so its fragment half may wait for that packet while its tiling half has long run. "by_tiling" counts each outcome three times:
 * tries in which nobody can say when the tiling half started, in which it surely started before the CPU's write, and, with a Y, also while that was surely still reading. For this the GPU's clock is compared with the kernel's.
 * Y is an R that lasts: more threads than the GPU holds read the same words again and again for 0.4 ms or more. What is compared is what the last of them saw.
 * BIG=1 in the environment: most rounds without renders take 1 MB, the size at which the M1's weak word now and then fails behind a write of the GPU's.
 * "Ex*", "Rx*", "Nx*", "Ax*": the packet reads there again and again until it ends, 3 ms or more: 48 small launches side by side, each a little later than the one before, that read one word of every 64 bytes. An H must stand next behind it and end the packet, and has no
 * launch of its own then. So as long as the fence of the packet is open there are more of these reads to come. What is compared is what the last of them saw. Reads of the packets behind it start up to three such steps late, so that some of them fall between a word there and the read behind it.
 * "Lx*", "Ux*": a render that reads x and then goes on for 3 ms or more. L: three layers over the whole target, none of which hides the one below: read, spin, read again; what is compared is what the last one saw, and when it reads is not known, at the
 * start or behind the spinning. U: a draw that reads, and one whose vertex shaders spin. "0 Wx" stands next behind it: the CPU writes 0.5 to 0.9 ms after the render was sent. By the stamp of the half that reads, that must have begun 0.2 ms before the write at least, and the fence of
 * the render must still be open behind it, or the round does not count ("late"). The last compute packet that reads and does not wait for the render writes a mark, as beside an H ("apart"). What ended before the CPU wrote never left a copy, so this is the only way to ask what a render has fetched.
 * "Lx%": as "Lx*", but only half of one tile spins, so all others have read x and are done long before the CPU writes, and one more layer lies below that reads the first words of x, side by side in every tile (p = x + y), so that nearly every tile has read the same few lines. With "Lx*" about half of the tiles
 * began behind the write, on the M4, and each line was read in one tile only.
 * In a schedule with an X, F and D touch the even words only, as W does: one triangle, a pixel wide, for every other column.
 * M is a launch that lasts as long as the one of an H, with few threads, and does nothing else: "2 My w Rx ; 1 Rx Hx" has a reader whose packet runs before the other one fetches.
 * X is an H that writes whole lines, the words that N and E read as well as the others. O is a C that looks at those words. A schedule with an X may also have C, and I, which writes them, too.
 * H is a write of the CPU's while its packet runs, at this place: a launch that lasts 3 ms or more, and the CPU writes 0.3 to 0.6 ms after it has sent the packet. If more of the packet follows, the launch has more threads than the GPU
 * holds at once, so that what follows starts late even without a word; if not, it has few, and other packets can run beside it. A round in which the CPU was done only after half of the 3 ms does not count ("late"). What stands before
 * the H has run by then, unless its packet had to wait; a read there that finds the new words says so. "0<1 Wx" is a write of the CPU's behind the fence of packet 1.
 * If later packets that do not wait for the one with the H read something, the last of them writes a mark behind its reads, and a memory word, which could help another reader behind it. When the CPU sees the mark, the fence of the packet with the H must still be open, or the round does not count ("apart").
 * Not in a packet with an M: that one is asked whether it hands on the old copy that it has found ("1 Rx Hx ; 2 Rx My ; 0<1 Cx ; 1<3 Rx"), and the word would remove it. Its own read says whether it did find one.
 * There the mark is written by the last packet that reads and does not wait for that one, and the one with the M must still run when the mark is seen, or the round does not count: so the old copy could still be there when the last one read. Not if that is a render.
 * One round of one schedule: a first packet writes the old contents and loads them into the caches
 * through both addresses, then come the packets of the schedule, several copies of it at a time, each copy in memory of its own.
 * Sizes, delays inside the launches, delays between submissions, the kind of store and the order of the schedules are drawn anew each round.
 *
 * Who waits when a packet names one of the other queue? Often the kernel, on the CPU, and that alone brings out what the first packet wrote: such a try is clean whatever the GPU needs. The kernel does so if the
 * first packet is over when the second is sent; on the M4 also always if the first is a render; on the M5 Max if the first is compute without the VISIBLE_COMPLETION flag. It does, too, if a compute packet of
 * the M4 names a render of its own queue, which no schedule here does, and while another address space wants the GPU, which we cannot see. So half of those rounds start behind a packet that lasts, and "by_wait"
 * counts each outcome twice: tries in which the kernel surely waited, and tries in which the GPU could. "who waits" says for a pair that must go wrong if the GPU waits how often it did.
 *
 * Every write of a round has its own value, so each word read names the write it came from. The values change from round to round: a word
 * from an earlier round is counted as "strange". It would mean that the old contents did not arrive, or that our own way of reading the
 * results is wrong, and says nothing about the schedule. Nothing is added to the packets of the schedule: a later launch copies what
 * the reads stored to where the CPU looks. */
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <linux/sync_file.h>
#include <sys/ioctl.h>
#include <sys/utsname.h>
#include <unistd.h>
#include "render_pass.h"
#include "raw_litmus.h"

#define N(a) (sizeof(a) / sizeof((a)[0]))
#define DIE(...) do { fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); exit(1); } while (0)
enum { COPIES = 4, PACKETS = 4, CPU = 2, OPS = 12, READS = 12, EPOCHS = 4, IDS = 8, MOST = 256 << 10 /* words */, OUTCOMES = 128, FACTOR = 1664525, PROGRAMS = 1 << 16 };
static struct raw r; static struct raw_queue opened[6], *q[2] /* two of them */; static struct barrier_words bw; static char kernel[65];
static struct raw_mem cs, data[2][2] /* [mapping][address] */, args, args2 /* the same at a second address */, out, final, trash; static uint32_t cs_used, epoch;
static uint64_t seed = 1; static uint32_t rnd(uint32_t n) { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return (seed >> 20) % n; }
static uint32_t slot_bytes = 256 << 10; static bool big;
static void idle(double us) { const double t = raw_now() + us * 1e-6; while (raw_now() < t); }

/* ---- schedules ---- */
struct op { char what, loc; bool again; /* "*" */ uint8_t id; /* writes: 1 to 7; reads: their place in the outcome */ };
struct packet { uint32_t queue /* CPU: the last one */, waits /* bits: packets of other queues; a packet of the CPU: not sent before it is over */, n; bool own, early /* "!" */, bare /* a small letter */, polls; /* CPU: a mark, not the fence */ struct op op[OPS]; };
struct schedule {
   char text[160]; uint32_t n, reads, writes, counts, texels, renders, cpu; /* bits: reads that are G or B, that are T; packets that are renders, that are the CPU's */ uint32_t midway /* the packet that has an H, from 1 */, beside /* one that must read while another one runs: */, against /* the one with the H, or one with an M behind it */; uint32_t drags /* the render with a "*" or "%", from 1 */, drag_kind /* 0 U, 1 L, 2 "%" */; bool again /* a compute packet has a "*" */, queues, host, crosses /* a wait between queues */, half /* has an N or X */, lines /* has an X */, lasts /* has an M */, reads_long /* has a Y */, early, ended; struct packet p[PACKETS], end /* "0=", not counted in n */;
   uint64_t tries, strange; struct { uint8_t mask[READS]; uint64_t count, old[READS] /* words from the oldest write seen */; char how[112]; uint64_t by[3][5]; /* with a CPU: how much it looked at (nothing, 16 words, all) and the five sizes */ uint64_t wait[2]; /* with a wait between queues: the CPU's, or perhaps the GPU's */ uint64_t tiling[3]; /* with a "!": see the top */ } seen[OUTCOMES]; uint32_t kinds; uint64_t more, late /* rounds in which the CPU wrote too late */, apart /* in which the two did not run at once */;
};
static bool
parse(const char *line, struct schedule *s)
{
   *s = (struct schedule){0}; snprintf(s->text, sizeof(s->text), "%.*s", (int)strcspn(line, "#\n"), line); size_t len = strlen(s->text); while (len && s->text[len - 1] == ' ') s->text[--len] = 0;
   if (!len) return false;
   char copy[160]; memcpy(copy, s->text, sizeof(copy)); struct packet *p = NULL; bool head = true, launch = true, second = false, looks = false; uint32_t words = 0;
   for (char *t = strtok(copy, " "); t; t = strtok(NULL, " ")) {
      if (*t == ';') { if (!launch) DIE("a packet without a launch in %s", s->text); head = true; continue; }
      if (head) {
         if (s->ended) DIE("0= is the end: %s", s->text);
         if (!strcmp(t, "0=")) { p = &s->end; p->queue = CPU; s->ended = true; head = launch = false; continue; }
         if (s->n == PACKETS || *t < '0' || *t > '2') DIE("cannot read %s", s->text);
         p = &s->p[s->n++]; p->queue = *t == '0' ? CPU : *t - '1'; s->queues |= *t == '2'; s->host |= *t == '0'; s->cpu |= (*t++ == '0') << (s->n - 1); if (*t == '+') p->own = true, t++;
         p->polls = p->queue == CPU && *t == '^'; for (; *t; t += 2) { if (t[0] != (p->polls ? '^' : '<') || t[1] < '1' || t[1] - '0' >= (int)s->n) DIE("bad wait in %s", s->text); p->waits |= 1u << (t[1] - '1'); }
         head = launch = false; continue;
      }
      if (!s->ended && s->renders >> (s->n - 1) & 1) DIE("a render does one thing only: %s", s->text);
      if (p->n == OPS) DIE("too long: %s", s->text);
      struct op *o = &p->op[p->n++]; o->what = t[0]; o->loc = t[1];
      if (strchr("vufljkd", t[0]) && t[1] && p->queue != CPU) p->bare = true, t[0] = o->what = t[0] - 'a' + 'A';
      if (strchr("VUFLJKD", t[0]) && t[1] && t[2] == '!') { p->early = s->early = true; t[2] = 0; if (!s->midway || (s->midway + 1 != s->n && !p[-1].early)) DIE("! is for renders next behind the packet with the H: %s", s->text); }
      if (strchr("UL", t[0]) && t[1] && (t[2] == '*' || (t[2] == '%' && t[0] == 'L')) && !t[3] && !p->bare && p->queue == 0) { if (s->drags) DIE("one * only: %s", s->text); s->drags = s->n; s->drag_kind = t[2] == '%' ? 2 : t[0] == 'L'; t[2] = 0; }
      if (strchr("RENA", t[0]) && t[1] && t[2] == '*' && !t[3] && p->queue != CPU) { if (s->again) DIE("one * only: %s", s->text); o->again = s->again = true; t[2] = 0; }
      if (strchr("wsm", t[0]) && !t[1]) { if (s->ended && (t[0] != 'm' || words++)) DIE("one m at the end: %s", s->text); continue; }
      const bool d = t[1] == 'x' || t[1] == 'y', a = t[1] == 'a' || t[1] == 'b'; launch = true;
      if (!(p->queue == CPU ? (t[0] == 'C' && (d || (a && s->ended))) || (t[0] == 'O' && d) || (t[0] == 'W' && !s->ended && (d || a)) : t[0] == 'W' || t[0] == 'S' || t[0] == 'H' ? d || a : strchr("RATINEUVFLJKPQZDXMY", t[0]) ? d : strchr("GB", t[0]) && a) || t[2]) DIE("cannot read %s in %s", t, s->text);
      if (strchr("VUFLJKD", t[0])) { if (p->n > 1) DIE("a render does one thing only: %s", s->text); s->renders |= 1u << (s->n - 1); }
      s->half |= t[0] == 'N' || t[0] == 'E' || t[0] == 'X' || t[0] == 'O'; s->lines |= t[0] == 'X'; looks |= t[0] == 'O' || t[0] == 'C' || t[0] == 'I' /* writes the neighbours, too */; second |= t[0] == 'S' || t[0] == 'D';
      if (p->queue == CPU && !s->ended && p->n > 1 && (t[0] == 'W' || p->op[0].what == 'W')) DIE("the CPU writes one location, or it looks: %s", s->text);
      if (t[0] == 'H' || t[0] == 'X') { if (s->midway) DIE("one H or X only: %s", s->text); s->midway = s->n; s->host = true; }
      if (t[0] == 'M') { s->lasts = true; continue; }
      if (t[0] == 'Y') { if (s->reads_long) DIE("one Y only: %s", s->text); s->reads_long = true; }
      if (strchr("WVFISDHX", t[0])) o->id = ++s->writes; else { s->counts |= (t[0] == 'G' || t[0] == 'B') << s->reads; s->texels |= (t[0] == 'T') << s->reads; o->id = s->reads++; }
   }
   bool whole = false; /* a render that would touch the odd words, too */ for (uint32_t i = 0; i < s->n; i++) whole |= s->renders >> i & 1 && !strchr("FD", s->p[i].op[0].what);
   if (!launch || head || ((s->lasts || s->reads_long) && !s->midway) || s->reads > READS || s->writes >= IDS || (s->half && (whole || s->texels || (looks && !s->lines) || s->reads_long)) || s->ended != words || (second && !s->ended)) DIE("cannot run %s", s->text);
   if (s->drags && (s->midway || s->again || s->drags == s->n || s->p[s->drags].queue != CPU || s->p[s->drags].op[0].what != 'W' || s->p[s->drags].waits)) DIE("behind a render with a * comes \"0 Wx\", and there is no H: %s", s->text);
   if (s->again) { bool fits = !s->renders; for (uint32_t i = 0; i < s->n; i++) for (uint32_t k = 0; k < s->p[i].n; k++) if (s->p[i].op[k].again) fits &= k + 2 == s->p[i].n && s->p[i].op[k + 1].what == 'H'; if (!fits) DIE("behind a * comes an H, and no more in that packet; no renders: %s", s->text); }
   /* A render that waited for another queue has hung an M4, also by way of a compute packet of its own queue. */
   for (uint32_t i = 0; i < s->n; i++) if (s->renders && s->p[i].queue == 0 ? s->p[i].waits & ~s->cpu : s->renders >> i & 1) DIE("cannot run %s", s->text);
   const uint32_t a = s->midway - 1; uint32_t behind = s->midway ? 1u << a : 0; /* packets that wait for the one with the H, perhaps by way of another */
   if (s->midway && strchr("HX", s->p[a].op[s->p[a].n - 1].what)) for (uint32_t i = s->midway; i < s->n; i++) {
      const struct packet *const b = &s->p[i]; bool waits = b->waits & behind; for (uint32_t j = a; j < i; j++) waits |= b->own && b->queue == s->p[j].queue && behind >> j & 1;
      bool lasts = false; for (uint32_t k = 0; k < b->n; k++) lasts |= b->op[k].what == 'M';
      behind |= (uint32_t)waits << i; if (lasts || waits || b->queue == CPU || s->renders >> i & 1) continue;
      for (uint32_t k = 0; k < b->n; k++) if (strchr("RATGNEBPQZY", b->op[k].what)) s->beside = i + 1;
   }
   s->against = s->midway; for (uint32_t i = s->midway; s->midway && i < s->n; i++) for (uint32_t k = 0; k < s->p[i].n; k++) if (s->p[i].op[k].what == 'M') for (uint32_t j = i + 1; j < s->n; j++) {
      const struct packet *const b = &s->p[j]; if (b->queue == CPU || s->renders >> j & 1 || b->waits >> i & 1 || (b->own && b->queue == s->p[i].queue)) continue;
      for (uint32_t l = 0; l < b->n; l++) if (strchr("RATGNEBPQZ", b->op[l].what)) s->beside = j + 1, s->against = i + 1;
   }
   for (uint32_t i = s->drags; s->drags && i < s->n; i++) { /* what reads beside a render that goes on */
      const struct packet *const b = &s->p[i]; if (b->queue == CPU || s->renders >> i & 1 || b->waits >> (s->drags - 1) & 1 || (b->own && b->queue == 0)) continue;
      for (uint32_t k = 0; k < b->n; k++) if (strchr("RATGNEBPQZ", b->op[k].what)) s->beside = i + 1, s->against = s->drags;
   }
   for (uint32_t i = 0; i < s->n; i++) s->crosses |= s->p[i].queue != CPU && s->p[i].waits & ~s->cpu;
   for (uint32_t i = 0; i < s->n; i++) if (s->p[i].queue == CPU && s->p[i].waits & s->cpu) DIE("the CPU does not wait for itself: %s", s->text);
   return true;
}

/* ---- building packets, as in litmus.c ---- */
static struct program
prog(const char *name, uint32_t n, const uint64_t *u) /* each distinct program is built once */
{
   static struct { const char *name; uint64_t u[4]; struct program p; } seen[PROGRAMS]; uint64_t key[4] = {0}; memcpy(key, u, n * 8);
   uint64_t h = (uintptr_t)name; for (int i = 0; i < 4; i++) h = (h ^ key[i]) * 0x9E3779B97F4A7C15ull, h ^= h >> 29;
   uint32_t i = h % PROGRAMS; static uint32_t used;
   for (; seen[i].name; i = (i + 1) % PROGRAMS) if (seen[i].name == name && !memcmp(seen[i].u, key, sizeof(key))) return seen[i].p;
   const struct asm_shader *a = asm_shader(&r, name); if (!a) DIE("no shader %s", name);
   if (++used > PROGRAMS / 2) DIE("too many programs");
   seen[i].name = name; memcpy(seen[i].u, key, sizeof(key)); return seen[i].p = enc_program(&r, &a->s, u, n);
}
static const char PUT[] = "put", PUT_COHERENT[] = "put_coherent", GET[] = "get", TALLY[] = "tally", EMPTY[] = "empty", IMAGE_GET[] = "rl_ctex" /* out[pixel] = texel */, IMAGE_PUT[] = "rl_cimg" /* texel p = p ^ value */;
static struct program
image_prog(const char *name, uint32_t side, uint64_t image, uint32_t u0, uint32_t u1) /* a shader that reads or writes these words as a linear image */
{
   static struct { const char *name; uint32_t side, u0, u1; uint64_t image; struct program p; } seen[8192]; static uint32_t used; uint32_t i = (uint32_t)((image / 4096 * 31 + u0 * 1021 + u1 * 7 + side) * 2654435761u) % N(seen);
   for (; seen[i].name; i = (i + 1) % N(seen)) if (seen[i].name == name && seen[i].side == side && seen[i].image == image && seen[i].u0 == u0 && seen[i].u1 == u1) return seen[i].p;
   if (used == N(seen) / 2) DIE("too many image programs");
   static struct raw_mem d; if (used % 128 == 0) d = raw_alloc(&r, 128 * 128, RAW_DATA);
   const struct target t = {.va = image, .w = side, .h = side, .pitch = side * 4, .bytes = 4}; const uint32_t at = used++ % 128 * 128; uint32_t w[8];
   (name == IMAGE_PUT ? enc_store_descriptor : enc_texture_descriptor)(&r, w, &t); memcpy((char *)d.cpu + at, w, 32); enc_sampler_descriptor(&r, w); memcpy((char *)d.cpu + at + 64, w, 32);
   seen[i].name = name; seen[i].side = side; seen[i].image = image; seen[i].u0 = u0; seen[i].u1 = u1;
   return seen[i].p = enc_texture_program(&r, &asm_shader(&r, name)->s, (uint32_t[]){u0, u1, side, 0}, d.va + at, d.va + at + 64);
}
static struct stream s; static struct drm_aurora_compute_program res[6]; static uint32_t res_n;
static void begin(void) { s = (struct stream){.cpu = (uint8_t *)cs.cpu + cs_used, .va = cs.va + cs_used, .cap = cs.size - cs_used}; res_n = 0; }
static void
launch_grid(struct program p, uint32_t x, uint32_t y, uint32_t local_x, uint32_t local_y, uint64_t indirect)
{
   struct drm_aurora_compute_program need;
   struct launch l = launch_defaults(&r, (uint32_t[]){x, y, 1}, (uint32_t[]){local_x, local_y, 1}); l.indirect_va = indirect; enc_launch(&r, &s, &p, &l);
   if (!enc_resources(&r, &p, &l, &need)) return;
   for (uint32_t i = 0; i < res_n; i++) if (!memcmp(&res[i], &need, sizeof(need))) return;
   if (res_n == N(res)) DIE("too many program kinds");
   res[res_n++] = need;
}
static void
launch(const char *name, uint32_t threads, uint64_t indirect, uint32_t n, const uint64_t *u)
{
   launch_grid(prog(name, n, u), indirect ? 0 /* unknown */ : threads, 1, threads < 64 ? threads : 64, 1, indirect);
}
static uint32_t side_of(uint32_t words) { uint32_t s = 1; while (s * s < words) s *= 2; return s; }
static void texels(uint64_t from, uint32_t words, uint64_t to) { const uint32_t side = side_of(words); launch_grid(image_prog(IMAGE_GET, side, from, to, to >> 32), side, side, 8, 8, 0); }
static void put_texels(uint64_t to, uint32_t words, uint32_t value, uint32_t spin) { const uint32_t side = side_of(words); launch_grid(image_prog(IMAGE_PUT, side, to, value, spin), side, side, 8, 8, 0); }
#define LAUNCH(name, threads, indirect, ...) launch(name, threads, indirect, N(((uint64_t[]){__VA_ARGS__})), (uint64_t[]){__VA_ARGS__})
static void put(const char *kind, uint64_t to, uint32_t threads, uint32_t value, uint32_t spin, uint32_t stride) { LAUNCH(kind, threads, 0, to, value, spin, stride); }
static void get_some(uint64_t from, uint32_t words, uint32_t step, uint64_t to, uint32_t spin, uint32_t factor) { LAUNCH(GET, words / step, 0, from, to, spin, factor * step | (uint64_t)(words - 1) << 32); }
static void get(uint64_t from, uint32_t words, uint64_t to, uint32_t spin, uint32_t factor) { get_some(from, words, 1, to, spin, factor); }
static void word(uint32_t w) { enc_barrier(&r, &s, w); }
static void
end(struct raw_queue *to, bool wait, bool after_render, uint32_t flags)
{
   enc_end(&r, &s); cs_used += (s.len + 63) & ~63u;
   struct raw_compute c = {.stream = s.va, .stream_end = s.va + s.len, .prior_compute = wait, .prior_render = after_render, .programs = res, .program_count = res_n, .flags = flags}; raw_push(to, &c);
}

/* ---- renders: one draw whose vertex shaders write or read a location, and nothing lands on the screen, or one triangle over the target with a fragment for each word. As in litmus_render.c ---- */
static const char VPUT[] = "rl_vput", VGET[] = "rl_vget", FPUT[] = "rl_fput", FGET[] = "rl_fget";
static struct built *
drawn(const char *shader, bool bare, uint32_t words, uint64_t from, uint64_t to, uint32_t value, uint32_t spin, bool half /* even words only */, uint32_t drags /* 1: "*", 2: "%"; value is the spin, too */) /* vertices: half as many again as words; fragments: a target of their own, as the kernel puts renders with one target in order, or the results as target */
{
   static struct { const char *shader; bool bare, half; uint32_t drags, words, value; uint64_t from, to; struct built b; } *seen[4096]; static uint32_t used;
   for (uint32_t i = 0; i < used; i++) if (seen[i]->shader == shader && seen[i]->bare == bare && seen[i]->words == words && seen[i]->value == value && seen[i]->from == from && seen[i]->to == to && seen[i]->half == half && seen[i]->drags == drags) return &seen[i]->b;
   if (used == N(seen)) DIE("too many renders");
   seen[used] = calloc(1, sizeof(*seen[0])); seen[used]->shader = shader; seen[used]->bare = bare; seen[used]->words = words; seen[used]->value = value; seen[used]->from = from; seen[used]->to = to; seen[used]->half = half; seen[used]->drags = drags;
   const bool pixels = shader == FPUT || shader == FGET; const uint32_t side = pixels ? side_of(words) : 32;
   struct pass p = {.target = {shader == FGET ? to : raw_alloc(&r, side * side * 4, RAW_DATA).va, side, side, side * 4, 4}, .tiles = {32, 32, 1, 4}, .layer_count = 1}; struct layer *l = &p.layers[0];
   if (pixels) *l = (struct layer){.grid = {1, 0, 0, 0, 0, 0, 1e5f, 1e5f}, .fragment = shader, .color = {value, spin, from, from >> 32}, .width = side}; else l->vertex = shader, l->vertices = words * 3 / 2;
   if (pixels) ; else if (to) { const uint32_t u[6] = {from, from >> 32, to, to >> 32, FACTOR, words - 1}; memcpy(l->vertex_uniforms, u, sizeof(u)); l->vertex_uniform_count = 6; }
   else { const uint32_t u[4] = {from, from >> 32, value, spin}; memcpy(l->vertex_uniforms, u, sizeof(u)); l->vertex_uniform_count = 4; }
   if (half) l->grid = (struct grid){side / 2, __builtin_ctz(side / 2), 0, 0, 2, 0, 1, 4 * side}; /* at the last row still 3/4 of a pixel wide, so every second column is covered and no other */
   if (drags == 2) { p.layers[0].width = 1; p.layers[1] = *l; p.layers[1].width = side; p.layers[2] = (struct layer){.grid = {1, 0, side - 32, side - 32, 0, 0, 30, 30}, .fragment = "rl_slow", .color = {value, spin}}; p.layers[3] = p.layers[1]; p.layer_count = 4; for (int i = 0; i < 4; i++) p.layers[i].pass_type = 1; }
   else if (drags && pixels) { p.layers[2] = *l; p.layers[1] = (struct layer){.grid = l->grid, .fragment = "rl_slow", .color = {value, spin}}; p.layer_count = 3; for (int i = 0; i < 3; i++) p.layers[i].pass_type = 1; }
   else if (drags) { p.layers[1] = (struct layer){.vertex = VPUT, .vertices = l->vertices, .vertex_uniforms = {trash.va, trash.va >> 32, value, spin}, .vertex_uniform_count = 4}; p.layer_count = 2; }
   build_pass(&r, &p, &seen[used]->b);
   if (bare) { /* as in litmus_render.c: without that bit the M1's word says nothing, so there the word goes */
      if (r.info.gpu_generation >= 17) raw_refuse(&r, "a render without the word that empties the caches");
      struct stream *const c = &seen[used]->b.stream.cmd; if (!c->len) ; else if (r.agx3) *(uint32_t *)c->cpu &= ~8u; else memmove(c->cpu, (uint32_t *)c->cpu + 1, c->len - 4);
   }
   return &seen[used++]->b;
}
static void
render(const struct built *b, bool wait, bool pixels, uint64_t started, bool fragments /* the start of which half */) /* the half that does something waits for the last compute packet and for the last render */
{
   struct raw_render p = b->packet; p.pkt.ta_prior_compute = p.pkt.ta_prior_render = wait && !pixels; p.pkt.frag_prior_compute = p.pkt.frag_prior_render = wait && pixels; *(fragments ? &p.times.frag_start_va : &p.times.ta_start_va) = started; raw_push_render(q[0], &p);
}

/* ---- submissions: each has a sync object, so that others can wait for exactly this one ---- */
static uint32_t sync_[COPIES * (PACKETS + 1) + 1], kicks;
static int io(unsigned long req, void *arg) { int e; do e = ioctl(r.fd, req, arg); while (e && (errno == EINTR || errno == EAGAIN)); return e; }
static void
check(int e)
{
   if (!e && raw_ok(&r)) return;
   printf("{\"driver\":\"none\",\"kernel\":\"%s\",\"gpu\":\"G%u%c\",\"test\":\"gpu lost\",\"error\":%d,\"vm_status\":%u,\"vm_error\":%d}\n", kernel, r.info.gpu_generation, r.info.gpu_variant, e, r.status->status, r.status->error);
   fflush(stdout); DIE("GPU work failed: %d, status %u error %d", e, r.status->status, r.status->error);
}
static uint32_t
kick(struct raw_queue *to, const uint32_t *after, uint32_t n)
{
   struct drm_aurora_sync y[PACKETS + 2]; if (n > PACKETS + 1 || kicks == N(sync_)) DIE("too many submissions");
   for (uint32_t i = 0; i < n; i++) y[i] = (struct drm_aurora_sync){.sync_type = DRM_AURORA_SYNC_SYNCOBJ, .handle = sync_[after[i]]}; /* waits come first */
   y[n] = (struct drm_aurora_sync){.sync_type = DRM_AURORA_SYNC_SYNCOBJ, .handle = sync_[kicks]}; __atomic_thread_fence(__ATOMIC_SEQ_CST);
   struct drm_aurora_kick k = {.queue_id = to->id, .prod_bytes = to->prod, .in_sync_count = n, .out_sync_count = 1, .syncs_ptr = (uintptr_t)y};
   if (io(DRM_IOCTL_AURORA_KICK, &k)) check(-errno);
   return kicks++;
}
static void
finish(void)
{
   struct drm_syncobj_wait w = {.handles = (uintptr_t)sync_, .count_handles = kicks, .flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, .timeout_nsec = (int64_t)((raw_now() + 10) * 1e9)};
   check(io(DRM_IOCTL_SYNCOBJ_WAIT, &w) ? -errno : 0);
   for (uint32_t i = 0; i < kicks; i++) { /* work thrown away by a GPU recovery leaves the address space alive; only its fence tells */
      struct drm_syncobj_handle h = {.handle = sync_[i], .flags = DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE, .fd = -1}; struct sync_file_info f = {0};
      if (io(DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &h) || ioctl(h.fd, SYNC_IOC_FILE_INFO, &f)) DIE("cannot read a fence: %s", strerror(errno));
      close(h.fd); if (f.status != 1) check(f.status ? f.status : -EIO);
   }
   struct drm_syncobj_array a = {.handles = (uintptr_t)sync_, .count_handles = kicks}; io(DRM_IOCTL_SYNCOBJ_RESET, &a); kicks = 0; cs_used = 0; __atomic_thread_fence(__ATOMIC_SEQ_CST);
}

/* ---- one round ---- */
static uint32_t cpu_saw[READS][MOST], cpu_words[READS] /* how many it looked at */;
static uint32_t end_saw[COPIES][READS][MOST];
static uint32_t apart(char what) { return what == 'P' ? 16 : what == 'Q' ? 32 : what == 'Z' ? 64 : 1; } /* words from one that is read to the next */
static bool signalled(uint32_t k) { struct drm_syncobj_wait w = {.handles = (uintptr_t)&sync_[k], .count_handles = 1}; return !io(DRM_IOCTL_SYNCOBJ_WAIT, &w); }
static bool over(uint32_t k) { struct drm_syncobj_wait w = {.handles = (uintptr_t)&sync_[k], .count_handles = 1, .timeout_nsec = 1 /* long ago; the dry program knows this question by it */}; return !io(DRM_IOCTL_SYNCOBJ_WAIT, &w); }
static uint32_t lasting = 1 << 8; /* how often the packet that holds up queue 1 loops */
static void hold(void) { begin(); put(PUT, trash.va, 64, 1, lasting, 1); end(q[0], true, false, 0); kick(q[0], NULL, 0); }
static void hold_long(void) { for (; lasting < 1 << 20; lasting *= 2) { double least = 1; for (int i = 0; i < 3; i++) { const double from = raw_now(); hold(); finish(); const double took = raw_now() - from; if (took < least) least = took; } if (least > 800e-6) return; } }
/* For H: a launch that lasts twice as long as the CPU may take to write, with threads for the whole GPU or with few. */
static bool at_once; /* the dry program: launches run when they are encoded, so the CPU writes then */
static const double LONG = 3e-3; static uint32_t long_spin[2];
static void last_long(bool all) { const uint32_t n = r.info.num_cores_total * (all ? 16384 : 256); put(PUT, trash.va, n < 1 << 20 ? n : 1 << 20, 1, long_spin[all], 0); }
static void
find_long(bool all)
{
   for (long_spin[all] = 16; !at_once; long_spin[all] += long_spin[all] / 2) {
      double least = 1; for (int i = 0; i < 5; i++) { begin(); last_long(all); word(bw.strong_memory); end(q[0], true, false, 0); const double from = raw_now(); kick(q[0], NULL, 0); finish(); const double took = raw_now() - from; if (took < least) least = took; }
      if (least > LONG) return;
      if (least < LONG / 8) long_spin[all] *= 4;
      if (long_spin[all] > 4000000) DIE("no launch lasts %.0f ms", LONG * 1e3);
   }
}
static const uint32_t sizes[] = {1 << 10, 4 << 10, 16 << 10, 64 << 10, MOST}; /* words; the last only if BIG */
/* For Y: as many threads as there is room for in a buffer of its own, so that they read all the time. */
static struct raw_mem long_out, stamps; static uint32_t read_spin = 1; static double reads_last; static bool clock_ok;
static void read_long(uint64_t from, uint32_t words) { LAUNCH(GET, long_out.size / 4, 0, from, long_out.va, read_spin, FACTOR | (uint64_t)(words - 1) << 32); }
static uint64_t gpu_now(void) { struct drm_aurora_get_time t = {0}; return io(DRM_IOCTL_AURORA_GET_TIME, &t) ? 0 : t.gpu_timestamp; }
static double stamped(uint32_t words, bool *inside) /* how long one Y lasts, in seconds; and does the packet lie between two looks at the clock? */
{
   volatile uint64_t *const at = stamps.cpu; at[0] = at[1] = 0; const uint64_t from = gpu_now(); begin(); read_long(data[0][0].va, words); enc_end(&r, &s); cs_used += (s.len + 63) & ~63u;
   raw_push(q[0], &(struct raw_compute){.stream = s.va, .stream_end = s.va + s.len, .prior_compute = 1, .programs = res, .program_count = res_n, .start_va = stamps.va, .end_va = stamps.va + 8}); kick(q[0], NULL, 0); finish();
   *inside = from && from <= at[0] && at[0] < at[1] && at[1] <= gpu_now(); return (at[1] - at[0]) * r.ns_per_tick * 1e-9;
}
static void
find_long_read(void)
{
   while (!at_once) {
      bool all = true; reads_last = 1; for (int i = 0; i < 6; i++) { bool inside; const double took = stamped(sizes[1 + i % 2], &inside); all &= inside; if (took < reads_last) reads_last = took; }
      clock_ok = all; if (!all || reads_last > 400e-6 || read_spin > 100000) break; /* without a clock nothing is claimed */
      read_spin = read_spin * 3 / 2 + 1;
   }
   fprintf(stderr, "a long read lasts %.0f us, %u turns; the GPU's clock %s\n", reads_last * 1e6, read_spin, clock_ok ? "can be compared" : "CANNOT be compared with the kernel's");
}
/* For "*": the delay between one launch and the next, so that the last reads 3 ms after the first or later. */
enum { STEPS = 48, SPARSE = 16 /* words */ }; static uint32_t step = 1;
static void read_again(uint64_t from, uint32_t words, uint64_t to, uint32_t factor) { for (uint32_t i = 1; i <= STEPS; i++) get_some(from, words, SPARSE, i == STEPS ? to : trash.va, i * step, factor); }
static void
find_step(void)
{
   while (!at_once) {
      double least = 1; for (int i = 0; i < 5; i++) { begin(); read_again(data[0][0].va, sizes[i % 2], trash.va, FACTOR); word(bw.strong_memory); end(q[0], true, false, 0); const double from = raw_now(); kick(q[0], NULL, 0); finish(); const double took = raw_now() - from; if (took < least) least = took; }
      if (least > LONG) { fprintf(stderr, "reads that go on last %.1f ms, %u turns from one to the next\n", least * 1e3, step); return; }
      step = least < LONG / 8 ? step * 4 : step * 5 / 4 + 1; if (step > 1 << 16) DIE("no reads last %.0f ms", LONG * 1e3);
   }
}
/* For "*" behind a render: how long it spins, so that it lasts 3 ms or more; by drag_kind. */
static uint32_t drag_spin[3] = {1, 1, 1};
static void
find_drag(uint32_t kind)
{
   while (!at_once) {
      struct built *const b = drawn(kind ? FGET : VGET, false, sizes[1], data[0][0].va, out.va, drag_spin[kind], drag_spin[kind], false, 1 + (kind == 2));
      double least = 1; for (int i = 0; i < 5; i++) { render(b, true, kind, 0, false); const double from = raw_now(); kick(q[0], NULL, 0); finish(); const double took = raw_now() - from; if (took < least) least = took; }
      if (least > LONG) { fprintf(stderr, "a render whose %s goes on lasts %.1f ms, %u turns\n", (const char *[]){"tiling half", "fragment half", "one tile"}[kind], least * 1e3, drag_spin[kind]); return; }
      drag_spin[kind] = least < LONG / 8 ? drag_spin[kind] * 4 : drag_spin[kind] * 5 / 4 + 1; if (drag_spin[kind] > 1 << 22) DIE("no render lasts %.0f ms", LONG * 1e3);
   }
}
static const uint32_t spins[] = {1, 12, 100};
static bool checking; static uint32_t drop; /* for "check": leave out this barrier letter */
static uint64_t slot(uint32_t copy, uint32_t k) { return (uint64_t)(copy * READS + k) * slot_bytes; }
static uint32_t count_of(uint32_t id) { return 1 + (epoch % EPOCHS) * IDS + id; } /* also what the writes put: value, or workgroups */
static uint32_t base_of(void) { return (1 + epoch % 13) << 16; }
static void
old_contents(const struct schedule *c, uint32_t m, uint32_t j, uint32_t words, const char *kind, uint32_t flags) /* a packet that writes them and reads them back, so that caches hold them */
{
   const uint64_t at_data[2] = {data[m][0].va + (uint64_t)j * 2 * slot_bytes, data[m][1].va + (uint64_t)j * 2 * slot_bytes}, at_args = args.va + j * 4096; bool any[2] = {false};
   for (uint32_t i = 0; i < c->n; i++) for (uint32_t k = 0; k < c->p[i].n; k++) any[c->p[i].op[k].loc == 'x' || c->p[i].op[k].loc == 'y'] = true;
   begin();
   if (any[1]) for (int l = 0; l < 2; l++) put(kind, at_data[0] + l * slot_bytes, words, count_of(0), 1, 1);
   if (any[0]) { for (int l = 0; l < 2; l++) put(PUT, at_args + l * 1024, 1, count_of(0), 1, 0); for (uint32_t k = 0; k < c->reads; k++) if (c->counts >> k & 1) put(PUT, out.va + slot(j, k), 1, base_of(), 1, 0); }
   word(bw.strong_memory);
   if (any[1]) for (int l = 0; l < 2; l++) for (int a = 0; a < 2; a++) get(at_data[a] + l * slot_bytes, words, trash.va, 1, FACTOR);
   if (c->texels) for (int l = 0; l < 2; l++) texels(at_data[0] + l * slot_bytes, words, trash.va);
   if (any[0]) for (int l = 0; l < 4; l++) LAUNCH(TALLY, 64, (l & 2 ? args2.va + j * 4096 : at_args) + (l & 1) * 1024, trash.va + slot_bytes, 1);
   word(bw.strong_memory); end(q[0], true, false, flags);
}
static void
cpu_write(const struct schedule *c, const struct op *o, uint32_t m, uint32_t j, uint32_t words) /* the same words as put */
{
   static uint32_t text[MOST]; const uint32_t v = count_of(o->id);
   if (o->loc < 'x') *(volatile uint32_t *)((char *)args.cpu + j * 4096 + (o->loc == 'b') * 1024) = v;
   else {
      volatile uint32_t *const to = (uint32_t *)((char *)data[m][0].cpu + (uint64_t)j * 2 * slot_bytes + (o->loc == 'y') * slot_bytes);
      if (c->half && o->what != 'X') for (uint32_t w = 0; w < words; w += 2) to[w] = w ^ v; else { for (uint32_t w = 0; w < words; w++) text[w] = w ^ v; memcpy((void *)to, text, words * 4); }
   }
   __atomic_thread_fence(__ATOMIC_SEQ_CST);
}
static double host_due; static uint64_t host_wrote; /* for the "0 Wx" behind a render that goes on: when, and what the GPU's clock said just before */
static void
look(const struct schedule *c, uint32_t i, uint32_t some, uint32_t m, uint32_t j, uint32_t words, const volatile uint32_t *mark, const uint32_t *done) /* packet i, one of the CPU's */
{
   const struct packet *p = &c->p[i]; const uint32_t on = p->waits ? __builtin_ctz(p->waits) : 0; const double stop = raw_now() + 3;
   if (host_due) { while (raw_now() < host_due) ; host_due = 0; host_wrote = gpu_now(); } else if (!p->waits && rnd(2)) idle(rnd(200));
   while (p->waits && !(p->polls ? mark[on * 16] : signalled(done[on]))) if (raw_now() > stop) { finish(); DIE("the CPU waited in vain: %s", c->text); }
   __atomic_thread_fence(__ATOMIC_SEQ_CST); if (p->op[0].what == 'W') { cpu_write(c, &p->op[0], m, j, words); return; }
   for (uint32_t k = 0; k < p->n; k++) { const volatile uint32_t *from = (const uint32_t *)((const char *)data[m][0].cpu + (uint64_t)j * 2 * slot_bytes + (p->op[k].loc == 'y') * slot_bytes); cpu_words[p->op[k].id] = some < words ? some : words; for (uint32_t w = 0; w < words && w < some; w++) cpu_saw[p->op[k].id][w] = from[w]; }
}
static void
look_last(const struct schedule *c, uint32_t m, uint32_t copies, uint32_t words, bool again) /* "0=": what is before its m, or behind it */
{
   bool behind = false; __atomic_thread_fence(__ATOMIC_SEQ_CST);
   for (uint32_t k = 0; k < c->end.n; k++) {
      const struct op *o = &c->end.op[k]; if (o->what == 'm') { behind = true; continue; }
      if (behind != again) continue;
      for (uint32_t j = 0; j < copies; j++) {
         const bool counts = o->loc < 'x'; const volatile uint32_t *from = (const uint32_t *)(counts ? (const char *)args.cpu + j * 4096 + (o->loc == 'b') * 1024 : (const char *)data[m][0].cpu + (uint64_t)j * 2 * slot_bytes + (o->loc == 'y') * slot_bytes);
         for (uint32_t w = 0; w < (counts ? 1 : words); w++) end_saw[j][o->id][w] = from[w];
      }
   }
}
static bool
joined(const struct schedule *c, uint32_t i) /* Before an H: is this packet sent in one kick with the next one? Else it is over by the time that one is sent, and what it fetched may be gone with it. Not if anybody waits for it. */
{
   if (i + 1 >= c->midway || c->p[i].waits || c->p[i + 1].waits || !c->p[i + 1].own || c->p[i].queue != c->p[i + 1].queue || c->renders) return false;
   for (uint32_t k = i + 1; k < c->n; k++) if (c->p[k].waits >> i & 1) return false;
   return true;
}
static char read_of(const struct schedule *c, uint32_t id) { for (uint32_t i = 0; i < c->n; i++) for (uint32_t k = 0; k < c->p[i].n; k++) if (!strchr("wsmWVFISDHXM", c->p[i].op[k].what) && c->p[i].op[k].id == id) return c->p[i].op[k].what; return 0; }
static uint64_t
write_midway(const struct schedule *c, uint32_t m, uint32_t j, uint32_t words, double due) /* the write of an H or X, at its time. Returns what the GPU's clock said just before, if anybody asks */
{
   const struct packet *const p = &c->p[c->midway - 1]; while (raw_now() < due) ;
   const uint64_t now = c->early ? gpu_now() : 0;
   for (uint32_t k = 0; k < p->n; k++) if (p->op[k].what == 'H' || p->op[k].what == 'X') cpu_write(c, &p->op[k], m, j, words);
   return now;
}
static void
round_(struct schedule *c)
{
   const uint32_t m = rnd(2), store = r.agx3 ? rnd(2) : 0, words = c->again ? sizes[m] : c->renders ? sizes[1 + m] : big && rnd(8) ? MOST : sizes[rnd(8) ? rnd(3) : 3], copies = 1 + rnd(c->host ? 1 : c->renders ? 2 : COPIES), split = c->queues || c->host || rnd(3) == 0, gap = rnd(4) ? 0 : rnd(60); epoch++;
   const bool flag = c->queues && r.info.feat_compat & DRM_AURORA_FEAT_COMPUTE_VISIBLE_COMPLETION && rnd(4);
   const bool stamp = (c->early || c->drags) && clock_ok && r.info.feat_compat & DRM_AURORA_FEAT_COMPUTE_NO_QUERY_ACCESS; /* else the kernel holds later compute packets back for the sake of the stamp */
   const uint32_t flags = (flag ? DRM_AURORA_COMPUTE_VISIBLE_COMPLETION : 0) | (stamp ? DRM_AURORA_COMPUTE_NO_QUERY_ACCESS : 0);
   const uint32_t some = checking || !c->cpu ? ~0u : (uint32_t[]){0, 16, ~0u}[rnd(3)]; /* a CPU that looks at everything gives the writes time to arrive before it sends the next packet. If it only waits and does not look, its place in the outcome is 0 */
   const char *const kind = store ? PUT_COHERENT : PUT; uint32_t spin[PACKETS][OPS], ahead[PACKETS][OPS] = {{0}}; char how[112]; int at = snprintf(how, sizeof(how), "%u words, %s %s, %u copies%s%s%s, gap %u, spin", words, m ? r.uncached_only ? "uncached, not cached as asked" : "cached" : "uncached", store ? "coherent" : "plain", copies, split ? ", split" : "", flag ? ", flag" : "", c->cpu && some < words ? some ? ", the CPU looks at 16" : ", the CPU does not look" : "", gap);
   /* Short delays before most launches, now and then a long one: a slow writer before a quick reader and the other way round. */
   for (uint32_t i = 0; i < c->n; i++) for (uint32_t j = 0; j < c->p[i].n; j++) if (!strchr("wsmHXM", c->p[i].op[j].what)) { spin[i][j] = c->again && c->midway <= i && !at_once ? 1 + rnd(3) * step + rnd(step) : spins[rnd(3) ? rnd(2) : words > 4096 ? 1 : 2]; if (at < (int)sizeof(how)) at += snprintf(how + at, sizeof(how) - at, " %u", spin[i][j]); }
   /* Launches that do nothing, ahead of a launch or barrier: they give the ones before it time and touch no memory. */
   if (!rnd(3)) { const uint32_t i = rnd(c->n), k = rnd(c->p[i].n), n = 1 + rnd(60); ahead[i][k] = n; if (at < (int)sizeof(how)) snprintf(how + at, sizeof(how) - at, ", %u idle before %u.%u", n, i + 1, k + 1); }
   /* With renders, or with a CPU that looks, the CPU waits for the old contents: tiling work that names no wait could otherwise overtake them. */
   const bool settled = c->renders || c->host; if (settled) { for (uint32_t j = 0; j < copies; j++) old_contents(c, m, j, words, kind, 0); kick(q[0], NULL, 0); finish(); }
   const bool held = c->crosses && !c->midway && rnd(2); bool gpu[COPIES], late = false, missed = false; int tiling = 0; double sent_h = 0, due = 0; uint64_t written = 0, clock_sent = 0; volatile uint64_t *const tiled = stamps.cpu; if (c->early || c->drags) tiled[0] = 0; host_due = 0; host_wrote = 0; if (held) hold(); /* so that the first packet is not over when the second is sent */
   for (uint32_t j = 0; j < copies; j++) {
      bool leads = held && settled; gpu[j] = c->crosses; /* the first packet of queue 1 waits for the long one; else the old contents do */
      const uint64_t at_data[2] = {data[m][0].va + (uint64_t)j * 2 * slot_bytes, data[m][1].va + (uint64_t)j * 2 * slot_bytes}, at_args = args.va + j * 4096; uint32_t done[PACKETS], first; bool started[2] = {true, settled}; volatile uint32_t *const mark = (uint32_t *)args.cpu + (j * 4096 + 2048) / 4; const uint64_t at_mark = at_args + 2048; uint32_t marks = 0, looked = 0;
      for (uint32_t i = 0; i < c->n; i++) if (c->p[i].polls) marks |= c->p[i].waits, mark[__builtin_ctz(c->p[i].waits) * 16] = 0;
      if (c->beside) marks |= 1u << (c->beside - 1), mark[(c->beside - 1) * 16] = 0;
      if (!settled) old_contents(c, m, j, words, kind, flags);
      first = split && !settled ? kick(q[0], NULL, 0) : 0;
      for (uint32_t i = 0; i < c->n; i++) {
         const struct packet *p = &c->p[i]; const bool draw = c->renders >> i & 1; if (due && !p->early) { written = write_midway(c, m, j, words, due); late |= raw_now() - sent_h > LONG / 2; due = 0; }
         if (p->queue == CPU) continue;
         for (uint32_t k = 0; k < i; k++) if (c->cpu & p->waits & ~looked & 1u << k) { look(c, k, some, m, j, words, mark, done); looked |= 1u << k; if (c->drags == k && !at_once) late |= over(done[k - 1]); }
         const bool own = p->own || (leads && !p->queue); leads &= p->queue != 0; begin();
         if (draw) { /* few different ones, as each is built once and kept: the delay goes with the value */
            const struct op *o = &p->op[0]; const uint64_t at = at_data[o->what == 'J' || o->what == 'K' || o->what == 'D'] + (o->loc == 'y') * slot_bytes; const uint32_t v = count_of(o->id);
            const bool pixels = o->what == 'F' || o->what == 'D' || o->what == 'L' || o->what == 'K', drags = c->drags == i + 1; const uint32_t spin_on = drags ? drag_spin[c->drag_kind] : 0;
            render(o->what == 'V' ? drawn(VPUT, p->bare, words, at, 0, v, (uint32_t[]){30, 300, 1500}[v % 3], false, 0) : o->what == 'F' || o->what == 'D' ? drawn(FPUT, p->bare, words, at, 0, v, (uint32_t[]){1, 8, 60}[v % 3], c->half, 0) : drawn(pixels ? FGET : VGET, p->bare, words, at, out.va + slot(j, o->id), spin_on, spin_on, false, drags ? 1 + (c->drag_kind == 2) : 0), own, pixels, stamp && (drags || (p->early && !p[-1].early)) ? stamps.va : 0, drags && pixels);
         } else for (uint32_t k = 0; k < p->n; k++) {
            const struct op *o = &p->op[k]; const uint32_t l = o->loc == 'y' || o->loc == 'b';
            if (drop && o->what == (char)drop) continue;
            for (uint32_t e = 0; e < ahead[i][k]; e++) launch(EMPTY, 64, 0, 0, (uint64_t[]){0});
            switch (o->what) {
            case 'w': word(bw.weak); break;
            case 's': word(bw.strong); break;
            case 'm': word(bw.strong_memory); break;
            case 'W': case 'S': if (o->loc >= 'x') put(kind, at_data[o->what == 'S'] + l * slot_bytes, c->half ? words / 2 : words, count_of(o->id), spin[i][k], 1 + c->half); else put(kind, (o->what == 'S' ? args2.va + j * 4096 : at_args) + l * 1024, 1, count_of(o->id), spin[i][k], 0); break;
            case 'H': case 'X': if (!k || !p->op[k - 1].again) last_long(k + 1 < p->n); if (at_once) cpu_write(c, o, m, j, words); break;
            case 'M': last_long(false); break;
            case 'Y': read_long(at_data[0] + l * slot_bytes, words); break;
            case 'T': texels(at_data[0] + l * slot_bytes, words, out.va + slot(j, o->id)); break;
            case 'I': put_texels(at_data[0] + l * slot_bytes, words, count_of(o->id), spins[count_of(o->id) % 3]); break;
            case 'G': case 'B': LAUNCH(TALLY, 64, (o->what == 'B' ? args2.va + j * 4096 : at_args) + l * 1024, out.va + slot(j, o->id), spin[i][k]); break;
            case 'P': case 'Q': case 'Z': get_some(at_data[0] + l * slot_bytes, words, apart(o->what), out.va + slot(j, o->id), spin[i][k], FACTOR); break;
            default: if (o->again) { read_again(at_data[o->what == 'A' || o->what == 'N'] + l * slot_bytes + 4 * (o->what == 'N' || o->what == 'E'), words, out.va + slot(j, o->id), FACTOR << c->half); break; }
               get(at_data[o->what == 'A' || o->what == 'N'] + l * slot_bytes + 4 * (o->what == 'N' || o->what == 'E'), words, out.va + slot(j, o->id), spin[i][k], FACTOR << c->half);
            }
         }
         if (c->beside == i + 1) word(bw.strong_memory); /* its reads are over, so this word can do nothing for them */
         if (marks >> i & 1) put(PUT, at_mark + i * 64, 1, 1, 1, 0), word(bw.strong_memory); /* the last word of the packet is before it */
         if (!draw) end(q[p->queue], own || r.info.hal_generation >= 300, p->own && c->renders && p->queue == 0, flags); /* the kernel makes packets of an M5 ring wait in any case, and never elsewhere */
         if (split && joined(c, i)) { started[p->queue] = true; continue; }
         if (split) {
            uint32_t after[PACKETS + 1], n = 0; if (!started[p->queue]) after[n++] = first; /* the old contents come from queue 1 */
            for (uint32_t k = 0; k < i; k++) if (p->waits & ~c->cpu & 1u << k) after[n++] = done[k];
            if (gap && !p->early) idle(gap);
            if (c->early && c->midway == i + 1) clock_sent = gpu_now();
            const double sent = raw_now(); done[i] = kick(q[p->queue], after, n);
            for (uint32_t k = 0; k < i; k++) if (p->waits & ~c->cpu & 1u << k) gpu[j] &= !over(done[k]) && (c->renders >> k & 1 ? r.info.gpu_generation != 16 : flag || r.info.hal_generation < 300);
            if (c->drags == i + 1 && !at_once) host_due = sent + (500 + rnd(400)) * 1e-6;
            if (c->midway == i + 1 && !at_once) sent_h = sent, due = raw_now() + (300 + rnd(300)) * 1e-6 + (c->reads_long ? reads_last : 0);
         }
         started[p->queue] = true;
      }
      if (due) { written = write_midway(c, m, j, words, due); late |= raw_now() - sent_h > LONG / 2; }
      for (uint32_t i = 0; i < c->n; i++) if (c->cpu & ~looked & 1u << i) look(c, i, some, m, j, words, mark, done); /* everything is on its way */
      if (c->beside && !at_once) {
         const uint32_t b = c->beside - 1; while (!mark[b * 16] && !over(done[c->against - 1])) ;
         missed |= !mark[b * 16] || over(done[c->against - 1]);
      }
   }
   if (!split) kick(q[0], NULL, 0);
   finish(); if (stamp && tiled[0] && written && tiled[0] < written) tiling = c->reads_long && (tiled[0] - clock_sent) * r.ns_per_tick * 1e-9 < reads_last ? 2 : 1;
   if (c->drags && !at_once) late |= !tiled[0] || !host_wrote || host_wrote < tiled[0] || (host_wrote - tiled[0]) * r.ns_per_tick < 200e3; /* without a clock nothing is claimed */
   if (late || missed) { late ? c->late++ : c->apart++; return; }
   if (c->ended) {
      look_last(c, m, copies, words, false); idle(1000);
      begin(); launch(EMPTY, 64, 0, 0, (uint64_t[]){0}); word(bw.strong_memory); end(q[0], true, false, 0); kick(q[0], NULL, 0); finish(); look_last(c, m, copies, words, true);
   }
   /* Copy what the reads stored. This launch waited for everything on the CPU; its own packet ends with the memory word. */
   begin(); if (c->renders) word(bw.strong_memory);
   for (uint32_t j = 0; j < copies; j++) for (uint32_t k = 0; k < c->reads; k++) get(c->reads_long && read_of(c, k) == 'Y' ? long_out.va + long_out.size - words * 4 : out.va + slot(j, k), words, final.va + slot(j, k), 1, 1);
   word(bw.strong_memory); end(q[0], true, false, 0); kick(q[0], NULL, 0); finish();
   for (uint32_t j = 0; j < copies; j++) {
      uint8_t mask[READS] = {0}; uint32_t strange = 0, from[READS][IDS] = {{0}};
      for (uint32_t i = 0; i < c->n + c->ended; i++) for (uint32_t k = 0; k < (i < c->n ? c->p[i].n : c->end.n); k++) {
         const bool last = i == c->n; const struct op *o = last ? &c->end.op[k] : &c->p[i].op[k]; if (!strchr("RATGUNEBLCOJKPQZY", o->what)) continue;
         const uint32_t *v = last ? end_saw[j][o->id] : o->what == 'C' || o->what == 'O' ? cpu_saw[o->id] : (const uint32_t *)((const char *)final.cpu + slot(j, o->id)), low = count_of(0); const bool plain = o->what == 'T', cpu = o->what == 'C' || o->what == 'O'; const uint32_t odd = o->what == 'O';
         if (o->what == 'G' || o->what == 'B') { const uint32_t groups = (v[0] - base_of()) / 64, id = groups - low; if ((v[0] - base_of()) % 64 || id > c->writes) strange++; else mask[o->id] = 1u << id; }
         else for (uint32_t t = odd; t < (last ? o->loc < 'x' ? 1 : words : cpu ? cpu_words[o->id] : words / (o->again ? SPARSE : apart(o->what))); t += 1 + (cpu && c->half && o->loc >= 'x')) { const uint32_t id = (plain ? v[t] : v[t] ^ t ^ (o->what == 'N' || o->what == 'E')) - low; if (id > c->writes) strange++; else mask[o->id] |= 1u << id, from[o->id][id]++; }
      }
      if (strange) { if (!c->strange++) fprintf(stderr, "strange: %s: %u words; %s\n", c->text, strange, how); continue; }
      uint32_t k = 0; while (k < c->kinds && memcmp(c->seen[k].mask, mask, sizeof(mask))) k++;
      if (k == OUTCOMES) { c->more++; continue; }
      if (k == c->kinds) { memcpy(c->seen[k].mask, mask, sizeof(mask)); memcpy(c->seen[k].how, how, sizeof(how)); c->kinds++; }
      c->seen[k].count++; c->seen[k].wait[gpu[j]]++; c->seen[k].tiling[tiling]++; c->seen[k].by[some == 16 ? 1 : some ? 2 : 0][__builtin_ctz(words / sizes[0]) / 2]++; for (uint32_t i = 0; i < c->reads; i++) if (mask[i]) c->seen[k].old[i] += from[i][__builtin_ctz(mask[i])];
   }
   c->tries += copies;
}
static void
report(const struct schedule *c)
{
   printf("{\"driver\":\"none\",\"kernel\":\"%s\",\"gpu\":\"G%u%c\",\"test\":\"generated\",\"case\":\"%s\",\"tries\":%llu,\"strange\":%llu,\"not_listed\":%llu,\"outcomes\":{", kernel, r.info.gpu_generation, r.info.gpu_variant, c->text, (unsigned long long)c->tries, (unsigned long long)c->strange, (unsigned long long)c->more);
   for (uint32_t k = 0; k < c->kinds; k++) { printf("%s\"", k ? "," : ""); for (uint32_t i = 0; i < c->reads; i++) printf("%s%u", i ? "." : "", c->seen[k].mask[i]); printf("\":[%llu,\"%s\"", (unsigned long long)c->seen[k].count, c->seen[k].how); for (uint32_t i = 0; i < c->reads; i++) printf(",%llu", (unsigned long long)c->seen[k].old[i]); printf("]"); }
   if (c->cpu) for (uint32_t k = 0; k < c->kinds; k++) { printf("%s\"", k ? "," : "},\"by_look_and_size\":{"); for (uint32_t i = 0; i < c->reads; i++) printf("%s%u", i ? "." : "", c->seen[k].mask[i]); for (uint32_t i = 0; i < 15; i++) printf("%s%llu", i ? "," : "\":[", (unsigned long long)c->seen[k].by[i / 5][i % 5]); printf("]"); }
   if (c->crosses) for (uint32_t k = 0; k < c->kinds; k++) { printf("%s\"", k ? "," : "},\"by_wait\":{"); for (uint32_t i = 0; i < c->reads; i++) printf("%s%u", i ? "." : "", c->seen[k].mask[i]); printf("\":[%llu,%llu]", (unsigned long long)c->seen[k].wait[0], (unsigned long long)c->seen[k].wait[1]); }
   if (c->early) for (uint32_t k = 0; k < c->kinds; k++) { printf("%s\"", k ? "," : "},\"by_tiling\":{"); for (uint32_t i = 0; i < c->reads; i++) printf("%s%u", i ? "." : "", c->seen[k].mask[i]); printf("\":[%llu,%llu,%llu]", (unsigned long long)c->seen[k].tiling[0], (unsigned long long)c->seen[k].tiling[1], (unsigned long long)c->seen[k].tiling[2]); }
   printf("}"); if (c->midway || c->drags) printf(",\"late\":%llu,\"apart\":%llu", (unsigned long long)c->late, (unsigned long long)c->apart); printf("}\n");
}

/* ---- do the programs compute the right thing, and would we notice if a schedule went wrong? ----
 * The rules of every chip allow one answer only, or with the barrier left out several: "litmus.py ready" reads this list and checks that.
 * A chip may surprise us: an old value in spite of the words, or never one without them. That is a result and no fault, so the row says it and the
 * run goes on. Values that nobody wrote are a fault. ---- */
static bool no_renders, compute_only; /* on the M5 and later, if no schedule on stdin has a render: then the checks at the start have none, either */
static void
self_check(void)
{
   static const struct { const char *text; uint8_t want[READS]; char drop; } t[] = {
      {"1 Rx m Wx m Rx Ax m Wx m Ax", {1, 2, 2, 4}}, {"1 Wx Wy m Rx Ry Ax Ay", {2, 4, 2, 4}}, {"1 Ga m Wa m Ga m Wa m Ga", {1, 2, 4}}, {"1 Wa Wb m Ga Gb", {2, 4}},
      {"1 Wx m ; 1+ Rx Ax ; 1+ Wx m ; 1+ Rx", {2, 2, 4}}, {"1 Wx Wa m ; 2<1 Rx Ga ; 1<2 Wx Wa m ; 2+<3 Rx Ga", {2, 4, 8, 16}}, {"1 Tx m Wx m Tx ; 1+ Tx Wy m Ty", {1, 2, 2, 4}},
      {"1 Vx ; 1+ Ux", {2}}, {"1 Wx m ; 1+ Ux ; 1+ Vx ; 1+ m Rx", {2, 4}}, {"1 Wx m ; 1+ Ux ; 1+ m Rx Ax", {2, 2, 2}},
      {"1 Ix m Rx Ax Tx m Ix m Rx", {2, 2, 2, 4}}, {"1 Ba m Wa m Ba Ga", {1, 2, 2}}, {"1 Fx ; 0<1 Cx", {2}}, {"1 Wx m ; 1+ Lx ; 1+ Vx ; 1+ Lx", {2, 4}}, {"1 Wx m ; 0<1 Cx", {2}}, {"1 Rx m Wx m Px Qx Zx", {1, 2, 2, 2}}, {"1 Wx m ; 1+ Kx ; 1+ Jx", {2, 2}}, {"1 Wx m ; 0<1 Cx ; 1<2 Rx Ax", {2, 2, 2}},
      {"1 Wx m Sx m Rx Ax ; 0= Cx m Cx", {4, 4, 4, 4}}, {"1 Sx m ; 1+ Rx m Wx m Ax ; 0= Cx m Cx", {2, 4, 4, 4}}, {"1 Wa m Sa m Ga Ba ; 0= Ca m Ca", {4, 4, 4, 4}}, {"1 Wx m ; 1+ Dx ; 0= Cx m Cx", {4, 4}},
      {"1 Sx m Rx ; 0= Cx m Cx", {2, 2, 2}, .drop = 'm'}, {"1 Wx m Tx", {2}, .drop = 'm'}, {"1 Wx m Rx Ax", {2, 2}, .drop = 'm'}, {"1 Wa m Ga", {2}, .drop = 'm'}};
   for (uint32_t i = 0; i < N(t); i++) {
      static struct schedule c; parse(t[i].text, &c); drop = t[i].drop; checking = true; if (c.renders && (no_renders || compute_only)) continue; uint64_t right = 0, other = 0;
      for (int k = 0; k < 150; k++) round_(&c);
      for (uint32_t k = 0; k < c.kinds; k++) if (memcmp(c.seen[k].mask, t[i].want, sizeof(c.seen[k].mask))) other += c.seen[k].count; else right += c.seen[k].count;
      const char *const says = c.strange || c.more ? "BROKEN" : drop ? other ? "ok" : "no result: the control never failed" : other ? "SURPRISE: old values in spite of the words" : "ok";
      printf("{\"driver\":\"none\",\"kernel\":\"%s\",\"gpu\":\"G%u%c\",\"test\":\"generated: check\",\"case\":\"%s\",\"barrier_left_out\":%s,\"tries\":%llu,\"right\":%llu,\"wrong\":%llu,\"strange\":%llu,\"result\":\"%s\"}\n", kernel, r.info.gpu_generation, r.info.gpu_variant, c.text, drop ? "true" : "false",
             (unsigned long long)c.tries, (unsigned long long)right, (unsigned long long)other, (unsigned long long)c.strange, says);
      if (strcmp(says, "ok")) report(&c);
      if (c.strange || c.more) { fflush(stdout); DIE("values that nobody wrote: the programs or the counting are wrong"); }
   }
   drop = 0; checking = false; fflush(stdout);
}

/* What a barrier, or two, costs between short launches: nanoseconds for one more round of <launch, words>, from long and short streams. */
static void
cost(void)
{
   static const char *const words[] = {"w", "s", "m", "w w", "s s", "m w", "m s", "m m", "s m", "w m"}; enum { TIMES = 41 };
   static double t[N(words)][TIMES];
   for (int k = -2; k < TIMES; k++) for (uint32_t i = 0; i < N(words); i++) { /* in turn, so that a change of clock hits all; the first two only warm up */
      double took[2];
      for (int l = 0; l < 2; l++) {
         begin(); for (int n = 0; n < (l ? 1000 : 100); n++) { put(PUT, trash.va, 2048, 1, 1, 1); for (const char *w = words[i]; *w; w++) if (*w != ' ') word(*w == 'w' ? bw.weak : *w == 's' ? bw.strong : bw.strong_memory); }
         end(q[0], true, false, 0); const double from = raw_now(); kick(q[0], NULL, 0); finish(); took[l] = raw_now() - from;
      }
      if (k < 0) continue;
      t[i][k] = (took[1] - took[0]) / 900 * 1e9; for (int j = k; j && t[i][j] < t[i][j - 1]; j--) { const double x = t[i][j]; t[i][j] = t[i][j - 1]; t[i][j - 1] = x; }
   }
   for (uint32_t i = 0; i < N(words); i++) printf("{\"driver\":\"none\",\"kernel\":\"%s\",\"gpu\":\"G%u%c\",\"test\":\"generated: cost\",\"words\":\"%s\",\"ns_med\":%.0f,\"ns_q1\":%.0f,\"ns_q3\":%.0f}\n", kernel, r.info.gpu_generation, r.info.gpu_variant, words[i], t[i][TIMES / 2], t[i][TIMES / 4], t[i][TIMES * 3 / 4]);
}

/* Two queues do not always run side by side, and then a schedule with two queues shows nothing. On the M1 and M2 the kernel gives a submission ring 0 when that is empty,
 * else ring 1 + (queue number mod 3) (tier3_pick_comp_queue), and ring 0 never runs beside one of the others; which one differs from boot to boot (kernel/SETUP.md). So a pair may
 * do in one order and not in the other. Both are tried, for every pair of up to six queues, until one overlaps in one round of fifty at least both ways. */
static struct schedule beside[2]; /* queue 1 first, and with the two changed over */
static void change_over(void) { struct raw_queue *const x = q[0]; q[0] = q[1]; q[1] = x; }
static void meet(void) { round_(&beside[0]); change_over(); round_(&beside[1]); change_over(); }
static void meet_anew(void) { for (int i = 0; i < 2; i++) parse("1 Rx ; 2 Wx", &beside[i]); }
static uint64_t met(int i) { uint64_t both = 0; for (uint32_t k = 0; k < beside[i].kinds; k++) if (beside[i].seen[k].mask[0] == 3) both += beside[i].seen[k].count; return both; }
static bool
overlap(const char *when)
{
   printf("{\"driver\":\"none\",\"kernel\":\"%s\",\"gpu\":\"G%u%c\",\"test\":\"generated: two queues at once\",\"when\":\"%s\",\"queues\":[%u,%u],\"tries\":%llu,\"overlapped\":%llu,\"tries_changed_over\":%llu,\"overlapped_changed_over\":%llu}\n", kernel, r.info.gpu_generation, r.info.gpu_variant, when,
          q[0]->id, q[1]->id, (unsigned long long)beside[0].tries, (unsigned long long)met(0), (unsigned long long)beside[1].tries, (unsigned long long)met(1)); fflush(stdout);
   return met(0) * 50 > beside[0].tries && met(1) * 50 > beside[1].tries;
}
/* A store, then on the other queue a read through the second address, with no word. No chip's packet end is enough for that, so what the GPU waited for is old, and what the CPU waited for is not (but on the M1, now and then). */
static struct schedule waiting[2];
static void wait_too(void) { if (!waiting[0].n) return; round_(&waiting[0]); change_over(); round_(&waiting[1]); change_over(); }
static void
who_waits(void)
{
   uint64_t n[2][2][2] = {{{0}}}; for (int i = 0; i < 2; i++) for (uint32_t k = 0; k < waiting[i].kinds; k++) for (int g = 0; g < 2; g++) n[i][g][0] += waiting[i].seen[k].wait[g], n[i][g][1] += waiting[i].seen[k].mask[0] & 1 ? waiting[i].seen[k].wait[g] : 0;
   printf("{\"driver\":\"none\",\"kernel\":\"%s\",\"gpu\":\"G%u%c\",\"test\":\"generated: who waits\",\"case\":\"%s\",\"queues\":[%u,%u]", kernel, r.info.gpu_generation, r.info.gpu_variant, waiting[0].text, q[0]->id, q[1]->id);
   for (int i = 0; i < 2; i++) for (int g = 0; g < 2; g++) printf(",\"%s%s\":[%llu,%llu]", g ? "gpu_could" : "cpu_did", i ? "_changed_over" : "", (unsigned long long)n[i][g][1], (unsigned long long)n[i][g][0]);
   printf("}\n"); fflush(stdout);
}
static bool
find_overlap(void)
{
   for (uint32_t n = 1; n < N(opened); n++) {
      if (n > 1) raw_queue_open(&r, &opened[n]);
      for (uint32_t k = 0; k < n; k++) { q[0] = &opened[k]; q[1] = &opened[n]; meet_anew(); for (int i = 0; i < 200; i++) meet(); if (overlap("start")) return true; }
   }
   return false;
}

static void new_data(void) { for (int m = 0; m < 2; m++) { const uint32_t prot = m ? DRM_AURORA_VM_PROT_CACHED : 0; data[m][0] = raw_alloc_mapped(&r, COPIES * 2 * slot_bytes, prot, 0); data[m][1] = raw_alias(&r, &data[m][0], prot); } }

/* ---- late fills ---- */
static void
fills(double seconds)
{
   enum { PASSES = 6 }; static const struct { const char *text, *name, *role; } v[] = {{"1 Nx ; 2 Wx s Ax", "neighbours, write strong read alias", "visibility control"}, {"1 Nx ; 2 Wx Ax", "neighbours, write read alias", "order control"}, {"1 Nx ; 2 Wx m Ax", "neighbours, write memory read alias", "variant"}, {"1 Ax ; 2 Wx m Ax", "same words, write memory read alias", "variant"}, {"1 Nx ; 2 Wx m m Ax", "neighbours, write memory memory read alias", "variant"}, {"1 Ax ; 2 Wx m m Ax", "same words, write memory memory read alias", "variant"}, {"1 Nx ; 2 Wx m Rx", "neighbours, write memory read", "reference"}};
   static struct schedule c[N(v)]; const double start = raw_now(); /* beside: do the queues overlap in this pass? The reads of the neighbours cannot tell */
   for (uint32_t pass = 0; pass < PASSES; pass++) {
      if (pass) new_data();
      for (uint32_t i = 0; i < N(v); i++) parse(v[i].text, &c[i]);
      meet_anew();
      while (raw_now() < start + seconds * (pass + 1) / PASSES) { for (uint32_t i = 0; i < N(v); i++) round_(&c[i]); meet(); }
      const uint64_t both = met(0), over = met(1);
      for (uint32_t i = 0; i < N(v); i++) { /* neighbours or the same words: what the other queue reads meanwhile. The last read comes behind the last write: only that one's words are right */
         uint64_t bad = 0, right = 0, words = 0; const uint32_t last = c[i].reads - 1; for (uint32_t k = 0; k < c[i].kinds; k++) if (c[i].seen[k].mask[last] != 1u << c[i].writes) bad += c[i].seen[k].count, words += c[i].seen[k].old[last]; else right += c[i].seen[k].count;
         printf("{\"driver\":\"none\",\"kernel\":\"%s\",\"gpu\":\"G%u%c\",\"test\":\"late fills\",\"case\":\"%s\",\"schedule\":\"%s\",\"role\":\"%s\",\"pass\":%u,\"rounds\":%llu,\"bad_rounds\":%llu,\"stale_words\":%llu,\"strange_words\":%llu,\"overlapped\":%llu,\"overlap_tries\":%llu,\"overlapped_changed_over\":%llu}\n", kernel, r.info.gpu_generation, r.info.gpu_variant, v[i].name, c[i].text, v[i].role, pass,
                (unsigned long long)(bad + right), (unsigned long long)bad, (unsigned long long)words, (unsigned long long)c[i].strange, (unsigned long long)both, (unsigned long long)beside[0].tries, (unsigned long long)over);
      }
      fflush(stdout);
   }
}

int
main(int argc, char **argv)
{
   struct utsname u; uname(&u); snprintf(kernel, sizeof(kernel), "%.*s", (int)strspn(u.release, "0123456789."), u.release);
   if (argc == 2 && !strcmp(argv[1], "read")) { static struct schedule c; char line[1024]; uint32_t n = 0; while (fgets(line, sizeof(line), stdin)) n += parse(line, &c); printf("%u schedules can run\n", n); return 0; }
   if (argc == 2 && !strcmp(argv[1], "driver")) { raw_open(&r); printf("drm/aurora, a G%u%c\n", r.info.gpu_generation, r.info.gpu_variant); return 0; } /* or it says what is there instead, and exits */
   const bool only_check = argc == 2 && !strcmp(argv[1], "check"), only_cost = argc == 2 && !strcmp(argv[1], "cost"); no_renders = argc == 4 && !strcmp(argv[1], "fills"); if (!only_check && !only_cost && !no_renders && argc != 3) DIE("usage: litmus_gen <seconds> <seed> < schedules, litmus_gen check, litmus_gen cost, or litmus_gen fills <seconds> <seed>");
   raw_open(&r); if (!r.indirect) raw_refuse(&r, "a launch that reads its counts from memory");
   /* depth is never used: such passes took the M5 Max down */
   if (r.info.gpu_generation >= 18) raw_refuse(&r, "this test: a weak barrier hangs this chip, and");
   for (int i = 0; i < 2; i++) raw_queue_open(&r, q[i] = &opened[i]);
   const bool will_be_big = getenv("BIG") && *getenv("BIG"); if (will_be_big) slot_bytes = MOST * 4;
   bw = enc_barrier_words(&r); cs = raw_alloc(&r, 1 << 20, RAW_DATA); args = raw_alloc(&r, COPIES * 4096, RAW_DATA); args2 = raw_alias(&r, &args, 0); trash = raw_alloc(&r, 2 * slot_bytes, RAW_DATA);
   new_data();
   out = raw_alloc(&r, COPIES * READS * slot_bytes, RAW_DATA); final = raw_alloc(&r, COPIES * READS * slot_bytes, RAW_READBACK);
   long_out = raw_alloc(&r, 1 << 20, RAW_DATA); stamps = raw_alloc(&r, 4096, RAW_READBACK);
   for (uint32_t i = 0; i < args.size / 4; i++) ((uint32_t *)args.cpu)[i] = 1; /* the second and third count stay 1 */
   for (uint32_t i = 0; i < N(sync_); i++) { struct drm_syncobj_create c = {0}; if (io(DRM_IOCTL_SYNCOBJ_CREATE, &c)) DIE("SYNCOBJ_CREATE"); sync_[i] = c.handle; }
   static struct schedule *c; uint32_t n = 0, cap = 0; char line[1024]; const bool runs = !only_check && !only_cost && !no_renders;
   while (runs && fgets(line, sizeof(line), stdin)) { if (n == cap) { cap = cap ? 2 * cap : 256; c = realloc(c, cap * sizeof(*c)); if (!c) DIE("out of memory"); } n += parse(line, &c[n]); }
   compute_only = runs && r.info.gpu_generation >= 17; for (uint32_t i = 0; i < n; i++) compute_only &= !c[i].renders;
   if (compute_only) fprintf(stderr, "no renders, not in the checks at the start either\n");
   hold_long(); self_check(); if (only_cost) { cost(); return 0; }
   const bool pair = find_overlap(); if (only_check) return 0;
   if (no_renders) { seed = strtoull(argv[3], NULL, 0) * 0x9E3779B97F4A7C15ull | 1; if (!pair) raw_refuse(&r, "two queues at once"); fills(atof(argv[2])); return 0; }

   const double seconds = atof(argv[1]), start = raw_now(); seed = strtoull(argv[2], NULL, 0) * 0x9E3779B97F4A7C15ull | 1;
   uint32_t *order = malloc((n + 1) * sizeof(*order)), passes = 0, rounds = 0; bool two = false, crossing = false, midway = false, early = false, again = false, drags[3] = {false}; for (uint32_t i = 0; i < n; i++) order[i] = i, again |= c[i].again, drags[c[i].drag_kind] |= c[i].drags, midway |= c[i].midway, early |= c[i].early || c[i].reads_long, two |= c[i].queues, crossing |= c[i].crosses;
   if (early || drags[0] || drags[1] || drags[2]) find_long_read(); /* and whether the clocks can be compared */
   for (int i = 0; i < 3; i++) if (drags[i]) find_drag(i);
   if (midway) find_long(false), find_long(true);
   if (again) find_step();
   meet_anew(); if (crossing) for (int i = 0; i < 2; i++) parse("1 Wx ; 2<1 Ax", &waiting[i]);
   big = will_be_big; /* the checks do without */
   for (; n && raw_now() < start + seconds; passes++) {
      for (uint32_t i = n; i-- > 1;) { const uint32_t j = rnd(i + 1), t = order[i]; order[i] = order[j]; order[j] = t; }
      for (uint32_t i = 0; i < n && raw_now() < start + seconds; i++) { round_(&c[order[i]]); if (two && ++rounds % 32 == 0) meet(), wait_too(); }
   }
   if (two) overlap("run"); /* did these two overlap all along? */
   if (crossing) who_waits();
   for (uint32_t i = 0; i < n; i++) report(&c[i]);
   fprintf(stderr, "%u schedules, %u passes, %.1f s\n", n, passes, raw_now() - start); return 0;
}
