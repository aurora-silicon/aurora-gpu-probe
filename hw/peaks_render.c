/* Do our render speeds depend on what we copied from the driver? measure_render.c gives one number per question; here the settings of the pass
 * are changed one at a time. No depth buffer.
 *
 * usage: peaks_render <test>...   tests: fill clear store vertices
 *
 * Method and columns as in measure_render.c, plus `mhz` from clock.h. `per_clock` uses the median clock and is 0 where there is none (M1). */
#include <sys/utsname.h>
#include "clock.h"
#include "render_pass.h"

#define DIE(...) do { fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); exit(1); } while (0)
enum { SAMPLES = 15, REF_OPS = 1 << 19 };
static struct raw r; static struct raw_queue q; static struct raw_mem ts, image, out, cs[2]; static char kernel[65]; static double ref_ns;
static struct program ref_program, mark_program;

static void
compute(int slot, const struct program *p, int at, bool after_render)
{
   const uint32_t one[3] = {1, 1, 1}; struct launch l = launch_defaults(&r, one, one); struct stream s = {cs[slot].cpu, cs[slot].va, 0, cs[slot].size};
   enc_launch(&r, &s, p, &l); enc_barrier(&r, &s, enc_barrier_words(&r).strong_memory); enc_end(&r, &s);
   struct drm_aurora_compute_program res; const bool need = enc_resources(&r, p, &l, &res);
   raw_push(&q, &(struct raw_compute){.stream = s.va, .stream_end = s.va + s.len, .prior_compute = 1, .prior_render = after_render, .programs = &res, .program_count = need, .start_va = ts.va + at * 8, .end_va = ts.va + at * 8 + 8});
}

static int cmp(const void *a, const void *b) { const double x = *(double *)a, y = *(double *)b; return (x > y) - (x < y); }
struct stat { double q1, med, q3; };
static struct stat stat_of(double *v) { qsort(v, SAMPLES, sizeof(*v), cmp); return (struct stat){v[SAMPLES / 4], v[SAMPLES / 2], v[SAMPLES - 1 - SAMPLES / 4]}; }
struct cost { struct stat tile_lo, frag_lo, tile_hi, frag_hi, tile, frag; }; /* ns; tile and frag are long minus short */

static struct cost
cost(struct pass *lo, struct pass *hi)
{
   static struct built b[2]; double v[6][SAMPLES], f[SAMPLES];
   lo->target.va = hi->target.va = image.va; build_pass(&r, lo, &b[0]); build_pass(&r, hi, &b[1]);
   for (int i = -1; i < SAMPLES; i++) {
      if (!i) clock_start();
      compute(0, &ref_program, 20, false);
      for (int k = 0; k < 3; k++) {
         struct raw_render p = b[k == 2].packet; const uint64_t t = ts.va + k * 32;
         p.pkt.ta_prior_render = p.pkt.frag_prior_render = k > 0; p.pkt.ta_prior_compute = p.pkt.frag_prior_compute = 1;
         p.times = (struct drm_aurora_sub_timestamps){.ta_start_va = t, .ta_end_va = t + 8, .frag_start_va = t + 16, .frag_end_va = t + 24}; raw_push_render(&q, &p);
      }
      compute(1, &mark_program, 12, true);
      /* the clock check reuses the first stream: same launch, new times */
      compute(0, &ref_program, 14, true);
      int e = raw_kick(&q); if (!e) e = raw_wait(&q, 5);
      if (e || !raw_ok(&r)) { fprintf(stderr, "GPU PROBLEM: %d, status %u error %u\n", e, r.status->status, r.status->error); exit(2); }
      if (i < 0) continue;
      const volatile uint64_t *t = ts.cpu; for (int k = 0; k < 4; k++) v[k][i] = (double)(t[5 + 2 * k] - t[4 + 2 * k]) * r.ns_per_tick;
      v[4][i] = v[2][i] - v[0][i]; v[5][i] = v[3][i] - v[1][i]; f[i] = (double)(t[15] - t[13]) * r.ns_per_tick / REF_OPS;
   }
   clock_stop(); ref_ns = stat_of(f).med;
   return (struct cost){stat_of(v[0]), stat_of(v[1]), stat_of(v[2]), stat_of(v[3]), stat_of(v[4]), stat_of(v[5])};
}
#define ROW(fmt, ...) do { printf("{\"driver\":\"none\",\"kernel\":\"%s\",\"gpu\":\"G%u%c\",\"mhz\":[%u,%u,%u],\"ref_ns\":%.3f," fmt "}\n", kernel, r.info.gpu_generation, r.info.gpu_variant, mhz[0], mhz[1], mhz[2], ref_ns, __VA_ARGS__); fflush(stdout); } while (0)
#define S "\"%s\":%.4g,\"%s_q1\":%.4g,\"%s_q3\":%.4g"
#define V(name, s, per) name, (s).med / (per), name, (s).q1 / (per), name, (s).q3 / (per)

static struct pass
pass(uint32_t size, uint32_t bytes) { return (struct pass){.target = {.w = size, .h = size, .bytes = bytes, .pitch = (size * bytes + 127) & ~127u}, .tiles = {32, 32, 1, bytes}, .clear = {1, 2, 3, 4}}; }
static void draw(struct pass *p, struct grid g, const char *fragment, uint32_t repeat, uint32_t type) { p->layers[p->layer_count++] = (struct layer){.grid = g, .fragment = fragment, .color = {5, 6, 7, 8}, .repeat = repeat, .pass_type = type}; }
static const struct grid whole = {1, 0, 0, 0, 0, 0, 1e5f, 1e5f};

static double per_clock(double per_ns) { return mhz[1] ? per_ns / mhz[1] * 1000 : 0; }

/* One change each to the packet or the state. */
static void no_empty(struct raw_render *p) { p->pkt.render_flags &= ~DRM_AURORA_RENDER_PROCESS_EMPTY_TILES; }
static void few(struct raw_render *p) { p->pkt.render_flags ^= DRM_AURORA_RENDER_FEW_PRIMITIVES; }
static void no_whole(struct raw_render *p) { p->pkt.render_flags &= ~DRM_AURORA_RENDER_WHOLE_ATTACHMENTS; }
static void no_writes(struct raw_render *p) { p->pkt.render_flags &= ~DRM_AURORA_RENDER_SHADER_WRITES; }
static void no_merge(struct raw_render *p) { p->pkt.isp_merge_upper_x = p->pkt.isp_merge_upper_y = 0; }
static void ppp(struct raw_render *p) { p->pkt.ppp_ctrl = 0x200; }
static void unmerged(struct render_state *s) { s->pass |= 1u << 26; }
static void cull(struct render_state *s) { s->cull |= 2; }
static void strip(struct render_state *s) { s->draw_word = (s->draw_word & ~0xff00u) | 9 << 8; }
static const struct { const char *name; void (*packet)(struct raw_render *); void (*state)(struct render_state *); } changes[] = {
   {"none", NULL, NULL}, {"the other setting of 'few primitives'", few, NULL}, {"not whole attachments", no_whole, NULL}, {"no shader writes", no_writes, NULL}, {"merge limits 0", no_merge, NULL}, {"ppp_ctrl 0x200", ppp, NULL}, {"no triangle merging", NULL, unmerged}};
enum { CHANGES = sizeof(changes) / sizeof(*changes) };
static bool applies(int c) { return r.info.hal_generation >= 300 || (c != 2 && c != 3); } /* flags only the M5 sets */
static const uint32_t shape[][2] = {{32, 32}, {32, 16}, {16, 16}};

static void
fill_row(const char *what, struct pass a, struct pass b, double pixels)
{
   const struct cost c = cost(&a, &b); const double v = pixels / c.frag.med;
   ROW("\"test\":\"fill\",\"change\":\"%s\",\"size\":%u,\"tile\":\"%ux%u\",\"bytes\":%u,\"pixels_per_ns\":%.4g,\"per_clock\":%.4g," S, what, a.target.w, a.tiles.w, a.tiles.h, a.target.bytes, v, per_clock(v), V("ns_per_pixel", c.frag, pixels));
}
static void
fill(void) /* 64 minus 16 full-screen layers that are all shaded, nothing stored */
{
   for (int c = 0; c < CHANGES; c++) { if (!applies(c)) continue; struct pass a = pass(2048, 4); a.no_store = true; a.packet = changes[c].packet; a.state = changes[c].state; struct pass b = a; draw(&a, whole, NULL, 16, 1); draw(&b, whole, NULL, 64, 1); fill_row(changes[c].name, a, b, 48. * 2048 * 2048); }
   for (int k = 0; k < 3; k++) for (uint32_t bytes = 4; bytes <= 16; bytes *= 4) { if (!k && bytes == 4) continue; struct pass a = pass(2048, bytes); a.no_store = true; a.tiles.w = shape[k][0]; a.tiles.h = shape[k][1]; struct pass b = a; draw(&a, whole, NULL, 16, 1); draw(&b, whole, NULL, 64, 1); fill_row("tile or format", a, b, 48. * 2048 * 2048); }
   for (uint32_t s = 512; s <= 4096; s *= 2) { if (s == 2048) continue; struct pass a = pass(s, 4); a.no_store = true; struct pass b = a; draw(&a, whole, NULL, 16, 1); draw(&b, whole, NULL, 64, 1); fill_row("size", a, b, 48. * s * s); }
   /* small rectangles instead of one large one: 64x64 pixels, two triangles that overlap in half of each */
   struct pass a = pass(2048, 4); a.no_store = true; struct pass b = a; const struct grid small = {1024, 5, 0, 0, 64, 64, 128, 128}; draw(&a, small, NULL, 16, 1); draw(&b, small, NULL, 64, 1); fill_row("many smaller triangles, two layers each", a, b, 2 * 48. * 2048 * 2048);
}
static void
tile_row(const char *test, const char *what, struct pass a, struct pass b)
{
   const struct cost c = cost(&a, &b); const double px = (double)b.target.w * b.target.h - (double)a.target.w * a.target.h, tiles = px / (a.tiles.w * a.tiles.h);
   ROW("\"test\":\"%s\",\"change\":\"%s\",\"sizes\":[%u,%u],\"tile\":\"%ux%u\",\"bytes\":%u,\"pixels_per_ns\":%.4g,\"per_clock\":%.4g,\"bytes_per_ns\":%.4g," S "," S, test, what, a.target.w, b.target.w, a.tiles.w, a.tiles.h, a.target.bytes, px / c.frag.med, per_clock(px / c.frag.med), px * a.target.bytes / c.frag.med, V("fragment_ns_per_tile", c.frag, tiles), V("tiling_ns_per_tile", c.tile, tiles));
}
static void
tiles(const char *test, bool store) /* a pass without draws, per tile: a large minus a small target */
{
   for (int c = 0; c < CHANGES; c++) { if (!applies(c)) continue; struct pass a = pass(1024, 4), b = pass(4096, 4); a.no_store = b.no_store = !store; a.packet = b.packet = changes[c].packet; a.state = b.state = changes[c].state; tile_row(test, changes[c].name, a, b); }
   if (!store) { struct pass a = pass(1024, 4), b = pass(4096, 4); a.no_store = b.no_store = true; a.packet = b.packet = no_empty; tile_row(test, "empty tiles skipped", a, b); }
   for (int k = 0; k < 3; k++) for (uint32_t bytes = 1; bytes <= 16; bytes *= 4) { struct pass a = pass(1024, bytes), b = pass(4096, bytes); a.no_store = b.no_store = !store; a.tiles.w = b.tiles.w = shape[k][0]; a.tiles.h = b.tiles.h = shape[k][1]; tile_row(test, "tile or format", a, b); }
   for (uint32_t s = 1024; s <= 8192; s *= 2) { struct pass a = pass(s / 2, 4), b = pass(s, 4); a.no_store = b.no_store = !store; tile_row(test, "size", a, b); }
   struct pass a = pass(4096, 16), b = pass(8192, 16); a.no_store = b.no_store = !store; tile_row(test, "largest target, 1 GiB", a, b);
}
static void clear(void) { tiles("clear", false); }
static void store(void) { tiles("store", true); }

static void
vertices(void) /* triangles that are never drawn: tiling time by settings, triangles per draw, and shared vertices */
{
   static const struct grid off = {32768, 8, -9000, 0, 8, 8, 6.25f, 6.25f}, back = {32768, 8, 0, 0, 8, 8, 6.25f, 6.25f};
   for (int k = 0; k < 3; k++) for (int c = 0; c < CHANGES - 1; c++) { /* off screen, off screen strip, facing away */
      if (!applies(c)) continue;
      struct pass a = pass(2048, 4); a.state = k == 1 ? strip : k == 2 ? cull : NULL; a.packet = changes[c].packet; struct pass b = a; draw(&a, k == 2 ? back : off, NULL, 1, 0); draw(&b, k == 2 ? back : off, NULL, 9, 0);
      const struct cost x = cost(&a, &b); const double n = 8. * 32768, v = n * 3 / x.tile.med; /* vertices; a strip has one triangle for each */
      ROW("\"test\":\"vertices\",\"change\":\"%s\",\"kind\":\"%s\",\"per_draw\":32768,\"vertices_per_ns\":%.4g,\"per_clock\":%.4g,\"triangles_per_clock\":%.4g," S, changes[c].name, k == 1 ? "strip" : k == 2 ? "facing away" : "off screen", v, per_clock(v), per_clock(k == 1 ? v : v / 3), V("tiling_ns", x.tile, n));
   }
   for (uint32_t t = 64; t <= 16384; t *= 4) for (int k = 0; k < 2; k++) {
      struct grid g = off; g.triangles = t; const uint32_t draws = 262144 / t > 2048 ? 2048 : 262144 / t; struct pass a = pass(2048, 4); a.state = k ? strip : NULL; struct pass b = a; draw(&a, g, NULL, draws / 8, 0); draw(&b, g, NULL, draws, 0);
      const struct cost x = cost(&a, &b); const double n = (double)t * (draws - draws / 8), v = n * 3 / x.tile.med;
      ROW("\"test\":\"vertices\",\"change\":\"size of a draw\",\"kind\":\"%s\",\"per_draw\":%u,\"vertices_per_ns\":%.4g,\"per_clock\":%.4g,\"triangles_per_clock\":%.4g," S, k ? "strip" : "off screen", t, v, per_clock(v), per_clock(k ? v : v / 3), V("tiling_ns", x.tile, n));
   }
}
int
main(int argc, char **argv)
{
   struct utsname u; uname(&u); snprintf(kernel, sizeof(kernel), "%.*s", (int)strspn(u.release, "0123456789."), u.release); /* the rest may be a name somebody gave the build */
   for (char *c = kernel; *c; c++) if ((*c < '0' || *c > '9') && *c != '.') { *c = 0; break; } /* no build names */
   clock_open(); raw_open(&r); raw_queue_open(&r, &q); ts = raw_alloc(&r, 4096, RAW_READBACK); image = raw_alloc(&r, 1ull << 30, RAW_READBACK); out = raw_alloc(&r, 4096, RAW_READBACK);
   for (int i = 0; i < 2; i++) cs[i] = raw_alloc(&r, 4096, RAW_DATA);
   const struct asm_shader *a = asm_shader(&r, "alu_dep"); if (!a) DIE("no shader alu_dep");
   ref_program = enc_program(&r, &a->s, (const uint64_t[]){out.va, REF_OPS / a->unroll}, 2); mark_program = enc_program(&r, &a->s, (const uint64_t[]){out.va, 1}, 2);
   static const struct { const char *name; void (*run)(void); } tests[] = {{"fill", fill}, {"clear", clear}, {"store", store}, {"vertices", vertices}};
   for (int i = 1; i < argc; i++) { bool found = false; for (unsigned k = 0; k < sizeof(tests) / sizeof(*tests); k++) if (!strcmp(argv[i], tests[k].name)) { found = true; tests[k].run(); } if (!found) DIE("no test %s", argv[i]); }
   return 0;
}
