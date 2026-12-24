/* Render costs measured without Mesa: our shaders, our streams, straight to the kernel.
 *
 * usage: measure_render <test>...   tests: size tile fill layers triangles memory
 *
 * Each sample is one kick, everything waiting for what came before: 1 ms of compute to raise the clock, the short pass
 * (thrown away), the short pass, the long pass, a marker and the clock check of measure.c. A pass has two times, its
 * tiling half and its fragment half, as the kernel's packet times give them. Differences are taken inside one sample.
 * Median of 15; spread is upper over lower quartile. Do not use a row whose spread is above 1.2 or whose ref_ns is not
 * the chip's usual one. A difference near zero has no useful spread; read its q1 and q3. */
#include <sys/utsname.h>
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
   ref_ns = stat_of(f).med;
   return (struct cost){stat_of(v[0]), stat_of(v[1]), stat_of(v[2]), stat_of(v[3]), stat_of(v[4]), stat_of(v[5])};
}
#define ROW(fmt, ...) do { printf("{\"driver\":\"none\",\"kernel\":\"%s\",\"gpu\":\"G%u%c\",\"ref_ns\":%.3f," fmt "}\n", kernel, r.info.gpu_generation, r.info.gpu_variant, ref_ns, __VA_ARGS__); fflush(stdout); } while (0)
#define S "\"%s\":%.4g,\"%s_q1\":%.4g,\"%s_q3\":%.4g"
#define V(name, s, per) name, (s).med / (per), name, (s).q1 / (per), name, (s).q3 / (per)

static struct pass
pass(uint32_t size, uint32_t bytes) { return (struct pass){.target = {.w = size, .h = size, .bytes = bytes, .pitch = (size * bytes + 127) & ~127u}, .tiles = {32, 32, 1, bytes}, .clear = {1, 2, 3, 4}}; }
static void draw(struct pass *p, struct grid g, const char *fragment, uint32_t repeat, uint32_t type) { p->layers[p->layer_count++] = (struct layer){.grid = g, .fragment = fragment, .color = {5, 6, 7, 8}, .repeat = repeat, .pass_type = type}; }
static const struct grid whole = {1, 0, 0, 0, 0, 0, 1e5f, 1e5f};
static uint32_t pixel(uint32_t x, uint32_t y, const struct target *t) { uint32_t v = 0; memcpy(&v, (char *)image.cpu + y * t->pitch + x * t->bytes, t->bytes < 4 ? t->bytes : 4); return v; }
static void expect(const struct target *t, uint32_t want) { if (pixel(t->w - 2, t->h - 2, t) != want || pixel(1, 1, t) != want) DIE("wrong pixels: %x %x, expected %x", pixel(1, 1, t), pixel(t->w - 2, t->h - 2, t), want); }

static void
size(void) /* a pass with no draw: clear and store */
{
   for (uint32_t s = 32; s <= 4096; s *= 2) {
      struct pass a = pass(s, 4), b = a; const struct cost c = cost(&a, &b); expect(&b.target, 1);
      ROW("\"test\":\"size\",\"size\":%u,\"tiles\":%u," S "," S, s, (s / 32) * (s / 32), V("tiling_ns", c.tile_hi, 1), V("fragment_ns", c.frag_hi, 1));
   }
}

static void
tile(void) /* per tile: 4096x4096 minus 1024x1024, by tile size and by what each tile does */
{
   static const uint32_t shape[][2] = {{32, 32}, {32, 16}, {16, 16}}; static const char *const what[] = {"clear", "clear+store", "load+store"};
   for (int i = 0; i < 3; i++) for (int k = 0; k < 3; k++) {
      struct pass a = pass(1024, 4), b = pass(4096, 4); a.tiles.w = b.tiles.w = shape[i][0]; a.tiles.h = b.tiles.h = shape[i][1]; a.no_store = b.no_store = !k; a.load = b.load = k == 2;
      const struct cost c = cost(&a, &b); const double n = (4096. * 4096 - 1024 * 1024) / (shape[i][0] * shape[i][1]);
      ROW("\"test\":\"tile\",\"tile\":\"%ux%u\",\"does\":\"%s\"," S "," S, shape[i][0], shape[i][1], what[k], V("tiling_ns_per_tile", c.tile, n), V("fragment_ns_per_tile", c.frag, n));
   }
}

static void
fill(void) /* full-screen layers that are all shaded: 64 minus 16, no store, so that memory is not the limit */
{
   for (uint32_t bytes = 1; bytes <= 16; bytes *= 2) {
      struct pass a = pass(2048, bytes); a.no_store = true; struct pass b = a; draw(&a, whole, NULL, 16, 1); draw(&b, whole, NULL, 64, 1);
      const struct cost c = cost(&a, &b); const double n = 48. * 2048 * 2048;
      ROW("\"test\":\"fill\",\"bytes\":%u,\"pixels_per_ns\":%.4g," S, bytes, n / c.frag.med, V("ns_per_pixel", c.frag, n));
   }
}

static void
layers(void) /* does an opaque draw hide the ones below it? By pass type, no store */
{
   for (uint32_t type = 0; type < 2; type++) for (uint32_t n = 2; n <= 128; n *= 4) {
      struct pass a = pass(2048, 4); a.no_store = true; struct pass b = a; draw(&a, whole, NULL, 1, type); draw(&b, whole, NULL, n, type);
      const struct cost c = cost(&a, &b);
      ROW("\"test\":\"layers\",\"type\":\"%s\",\"layers\":%u," S "," S, type ? "translucent" : "opaque", n, V("fragment_ns", c.frag_hi, 1), V("one_layer_ns", c.frag_lo, 1));
   }
}

static void cull_back(struct render_state *s) { s->cull |= 2; }
static void strip(struct render_state *s) { s->draw_word = (s->draw_word & ~0xff00u) | 9 << 8; }
static void
triangles(void) /* tiling time per triangle: 9 draws of 32768 minus 1 */
{
   static const struct { const char *name; struct grid g; void (*state)(struct render_state *); } t[] = {
      {"off screen", {32768, 8, -9000, 0, 8, 8, 6.25f, 6.25f}, NULL}, {"off screen, strip (one vertex each)", {32768, 8, -9000, 0, 8, 8, 6.25f, 6.25f}, strip}, {"facing away", {32768, 8, 0, 0, 8, 8, 6.25f, 6.25f}, cull_back}, {"no pixel centre", {32768, 8, 0.6f, 0.6f, 8, 8, 0.3f, 0.3f}, NULL},
      {"1 pixel", {32768, 8, 0, 0, 8, 8, 1.25f, 1.25f}, NULL}, {"3 pixels", {32768, 8, 0, 0, 8, 8, 2.25f, 2.25f}, NULL}, {"21 pixels", {32768, 8, 0, 0, 8, 8, 6.25f, 6.25f}, NULL}};
   for (int i = 0; i < 7; i++) {
      struct pass a = pass(2048, 4); a.state = t[i].state; struct pass b = a; draw(&a, t[i].g, NULL, 1, 0); draw(&b, t[i].g, NULL, 9, 0);
      const struct cost c = cost(&a, &b); const double n = 8. * 32768 * (t[i].state == strip ? 3 : 1);
      ROW("\"test\":\"triangles\",\"kind\":\"%s\",\"triangles_per_ns\":%.4g," S "," S, t[i].name, n / c.tile.med, V("tiling_ns", c.tile, n), V("fragment_ns", c.frag, n));
   }
}

static void
memory(void) /* load and store against the same pass without them */
{
   for (uint32_t bytes = 1; bytes <= 16; bytes *= 2) for (int k = 0; k < 2; k++) {
      struct pass a = pass(2048, bytes), b = a; if (k) b.load = true; else a.no_store = true;
      const struct cost c = cost(&a, &b); const double n = 2048. * 2048 * bytes;
      ROW("\"test\":\"memory\",\"bytes\":%u,\"adds\":\"%s\",\"bytes_per_ns\":%.4g," S, bytes, k ? "load" : "store", n / c.frag.med, V("ns_per_byte", c.frag, n));
   }
}

int
main(int argc, char **argv)
{
   struct utsname u; uname(&u); snprintf(kernel, sizeof(kernel), "%.*s", (int)strspn(u.release, "0123456789."), u.release); /* the rest may be a name somebody gave the build */
   for (char *c = kernel; *c; c++) if ((*c < '0' || *c > '9') && *c != '.') { *c = 0; break; } /* no build names */
   raw_open(&r); raw_queue_open(&r, &q); ts = raw_alloc(&r, 4096, RAW_READBACK); image = raw_alloc(&r, 4096ull * 4096 * 4, RAW_READBACK); out = raw_alloc(&r, 4096, RAW_READBACK);
   for (int i = 0; i < 2; i++) cs[i] = raw_alloc(&r, 4096, RAW_DATA);
   const struct asm_shader *a = asm_shader(&r, "alu_dep"); if (!a) DIE("no shader alu_dep");
   ref_program = enc_program(&r, &a->s, (const uint64_t[]){out.va, REF_OPS / a->unroll}, 2); mark_program = enc_program(&r, &a->s, (const uint64_t[]){out.va, 1}, 2);
   static const struct { const char *name; void (*run)(void); } tests[] = {{"size", size}, {"tile", tile}, {"fill", fill}, {"layers", layers}, {"triangles", triangles}, {"memory", memory}};
   for (int i = 1; i < argc; i++) { bool found = false; for (unsigned k = 0; k < sizeof(tests) / sizeof(*tests); k++) if (!strcmp(argv[i], tests[k].name)) { found = true; tests[k].run(); } if (!found) DIE("no test %s", argv[i]); }
   return 0;
}
