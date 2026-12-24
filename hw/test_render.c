/* Checks the render encoders on this GPU: every pixel against a CPU reference, and everything around the target untouched.
 * usage: test_render [first case [last case]]     stops at the first failure or GPU fault */
#include "render_pass.h"

static struct raw r; static struct raw_queue q; static struct raw_mem times;
enum { CANARY = 0xa5 };

static double sample_x = 0.5, sample_y = 0.5; static uint32_t clip = ~0u; static bool soft; /* for the experiments */

/* What the pass should leave in one pixel, given what was there. Coverage: pixel centre inside, no centre may lie on an edge. */
static uint32_t ties;
static bool
covers(const struct grid *g, uint32_t t, double x, double y)
{
   const double u = x - (g->x + (double)g->step_x * (t & ((1u << g->columns_log2) - 1))), v = y - (g->y + (double)g->step_y * (t >> g->columns_log2));
   const double a = u / g->w, b = v / g->h; 
   if (a == 0 || b == 0 || a + b == 1) ties += a >= 0 && b >= 0 && a + b <= 1;
   return a > 0 && b > 0 && a + b < 1;
}

static void
reference(const struct pass *p, uint8_t *image)
{
   const struct target *t = &p->target;
   for (uint32_t y = 0; y < t->h && !p->load; y++) for (uint32_t x = 0; x < t->w; x++) memcpy(image + y * t->pitch + x * t->bytes, p->clear, t->bytes);
   for (uint32_t i = 0; i < p->layer_count; i++) for (uint32_t k = 0; k < p->layers[i].grid.triangles; k++) {
      const struct layer *l = &p->layers[i]; const struct grid *g = &l->grid;
      const double x0 = g->x + (double)g->step_x * (k & ((1u << g->columns_log2) - 1)), y0 = g->y + (double)g->step_y * (k >> g->columns_log2);
      for (uint32_t y = fmax(0, y0 - 1); y < t->h && y < clip && y <= y0 + g->h + 1; y++) for (uint32_t x = fmax(0, x0 - 1); x < t->w && x < clip && x <= x0 + g->w + 1; x++) {
         if (!covers(g, k, x + sample_x, y + sample_y)) continue;
         uint32_t v[4]; memcpy(v, l->color, 16); if (l->fragment) v[0] += x + (y << 16);
         memcpy(image + y * t->pitch + x * t->bytes, v, t->bytes);
      }
   }
}

/* Runs the passes in one submission, each waiting for the one before. Returns wrong bytes' pixels, or exits when the GPU is unwell. */
static uint32_t
run(const char *name, struct pass *p, uint32_t count, const struct pass *expect, bool should_fail)
{
   struct target *t = &p[0].target; const uint64_t size = (uint64_t)t->pitch * t->h, room = size + 4096;
   struct raw_mem m = raw_alloc(&r, room, RAW_READBACK); memset(m.cpu, CANARY, m.size); memset(times.cpu, 0, 4096);
   uint8_t *want = malloc(m.size); memset(want, CANARY, m.size); ties = 0;
   for (uint32_t i = 0; i < count; i++) {
      struct built *b = calloc(1, sizeof(*b)); p[i].target.va = m.va; build_pass(&r, &p[i], b);
      b->packet.pkt.ta_prior_render = b->packet.pkt.frag_prior_render = i > 0;
      b->packet.times = (struct drm_aurora_sub_timestamps){.ta_start_va = times.va + i * 32, .ta_end_va = times.va + i * 32 + 8, .frag_start_va = times.va + i * 32 + 16, .frag_end_va = times.va + i * 32 + 24};
      raw_push_render(&q, &b->packet); reference(&expect[i], want);
   }
   const int k = raw_kick(&q), w = k ? 0 : raw_wait(&q, 3);
   if (k || w || !raw_ok(&r)) { printf("%-44s GPU PROBLEM: kick %d wait %d status %u error %u\n", name, k, w, r.status->status, r.status->error); exit(2); }
   uint32_t bad = 0, outside = 0, fx = 0, fy = 0; const uint8_t *got = m.cpu;
   for (uint32_t y = 0; y < t->h; y++) for (uint32_t x = 0; x < t->w; x++) {
      const uint64_t at = (uint64_t)y * t->pitch + x * t->bytes;
      if (memcmp(got + at, want + at, t->bytes)) { if (!bad++) fx = x, fy = y; }
   }
   for (uint64_t i = 0; i < m.size; i++) if (i >= size || i % t->pitch >= t->w * t->bytes) outside += got[i] != CANARY;
   const volatile uint64_t *ts = times.cpu;
   const bool ok = should_fail ? bad != 0 : !bad && !outside && !ties;
   printf("%-52s %s: %u of %u pixels wrong, %u bytes around it changed", name, ok ? should_fail ? "ok (caught)" : "ok" : "FAIL", bad, t->w * t->h, outside);
   for (uint32_t i = 0; i < count; i++) printf("; tiling %.1f us, fragment %.1f us", (ts[i * 4 + 1] - ts[i * 4]) * r.ns_per_tick / 1000, (ts[i * 4 + 3] - ts[i * 4 + 2]) * r.ns_per_tick / 1000);
   if (bad) { const uint64_t at = (uint64_t)fy * t->pitch + fx * t->bytes; uint32_t g = 0, e = 0; memcpy(&g, got + at, t->bytes < 4 ? t->bytes : 4); memcpy(&e, want + at, t->bytes < 4 ? t->bytes : 4); printf("; first at %u,%u: %08x, expected %08x", fx, fy, g, e); }
   if (ties) printf("; %u pixel centres lie on an edge: fix the case", ties);
   printf("\n"); fflush(stdout); free(want);
   if (!ok && !soft) exit(1);
   return bad;
}

static struct pass
pass(uint32_t w, uint32_t h, uint32_t bytes)
{
   return (struct pass){.target = {.w = w, .h = h, .bytes = bytes, .pitch = (w * bytes + 127) & ~127u}, .tiles = {32, 32, 1, bytes}, .clear = {0x11223344, 0x55667788, 0x99aabbcc, 0xddeeff00}};
}
static void add(struct pass *p, struct grid g, const char *fragment, uint32_t color) { p->layers[p->layer_count++] = (struct layer){.grid = g, .fragment = fragment, .color = {color, color + 1, color + 2, color + 3}}; }

/* One change at a time to a value we copied or think we understand, against what we then expect. "FAIL" here is a finding. */
#define STATE(name, ...) static void name(struct render_state *s) { __VA_ARGS__; }
#define PACKET(name, ...) static void name(struct raw_render *p) { __VA_ARGS__; }
#define PROGRAM_(name, ...) static void name(struct render_program *g) { __VA_ARGS__; }
STATE(s_barrier, s->barrier &= ~8u) STATE(s_cull1, s->cull |= 1) STATE(s_cull2, s->cull |= 2) STATE(s_cull1ccw, s->cull = 0x481) STATE(s_nocolor, s->pass_last = 0)
STATE(s_region, s->region[0] &= ~1u; s->region[1] = 0) STATE(s_noscissor, s->isp &= ~0x10000u) STATE(s_scissor, s->isp |= 0x10000) STATE(s_noz, s->viewport[4] = s->viewport[5] = 0)
STATE(s_merge, s->pass |= 1u << 26) STATE(s_cull_word, s->cull = 0x480) STATE(s_cull2_0, s->cull2 = 0) STATE(s_never, s->face[0] = s->face[1] = 0x00200f00)
PROGRAM_(g_nohelper, g->helper_call = false) PROGRAM_(g_nowait, g->end_wait = false) PROGRAM_(g_span, g->fetch_span = 3) PROGRAM_(g_wait, g->end_wait = true)
PACKET(p_merge, p->pkt.isp_merge_upper_x = p->pkt.isp_merge_upper_y = 0) PACKET(p_corner, p->pkt.ppp_multisamplectl = 0x44) PACKET(p_ppp200, p->pkt.ppp_ctrl = 0x200) PACKET(p_ppp203, p->pkt.ppp_ctrl = 0x203)
PACKET(p_bgobj, p->pkt.isp_bgobjvals = 0; p->pkt.depth_clear_value = 0) PACKET(p_query, p->pkt.isp_oclqry_base = 0) PACKET(p_flags, p->pkt.render_flags &= DRM_AURORA_RENDER_PROCESS_EMPTY_TILES)
PACKET(p_nolist, p->attachment_count = 0) PACKET(p_noprograms, p->program_count = 0)
PACKET(p_zls, p->pkt.isp_zls_pixels = 0) STATE(s_wclamp, s->w_clamp = 0) STATE(s_stencil, s->stencil[0] = s->stencil[1] = 0x0e000000) STATE(s_samplers, s->vs_word |= 0x200; s->fs_words[0] |= 0x200)
PACKET(p_samplers, p->pkt.bg.rsrc_spec |= 0x200; p->pkt.eot.rsrc_spec |= 0x200)
PACKET(p_noempty, p->pkt.render_flags &= ~DRM_AURORA_RENDER_PROCESS_EMPTY_TILES)

static struct pass
standard(void)
{
   struct pass p = pass(64, 64, 4);
   add(&p, (struct grid){1, 0, 0, 0, 0, 0, 70.25f, 50.25f}, "rfs_pos", 0x01000000); add(&p, (struct grid){64, 3, 0, 0, 8, 8, 5.25f, 5.25f}, NULL, 0xbeef);
   return p;
}

static void
vary(int first, int last)
{
   int n = 0; soft = true; const bool m4 = r.info.hal_generation == 200, agx2 = !r.agx3;
   struct pass p[2], none = standard(); none.layer_count = 0;
#define TRY(name, field, fn, want) do { if (n >= first && n <= last) { p[0] = standard(); p[0].field = fn; run(name, p, 1, want, false); } n++; } while (0)
   p[1] = standard();
   TRY("barrier word without bit 3", state, s_barrier, p); TRY("cull bit 0", state, s_cull1, p); TRY("cull bit 1", state, s_cull2, &none); TRY("cull bit 0, bit 16 (front is counterclockwise) off", state, s_cull1ccw, &none);
   TRY("cull word without front-is-ccw", state, s_cull_word, p); TRY("second cull word 0", state, s_cull2_0, p); if (!agx2) TRY("no colour write", state, s_nocolor, &none); else n++; TRY("depth compare never", state, s_never, &none);
   clip = 32; TRY("region of one 32-pixel tile", state, s_region, p); clip = ~0u;
   TRY("scissor off", state, s_noscissor, p); TRY("scissor on", state, s_scissor, p); TRY("depth range 0", state, s_noz, p); TRY("triangle merging off", state, s_merge, p);
   if (!agx2) TRY("no helper call", program, g_nohelper, p); else n++; if (m4) { TRY("no wait before the end of loaders", program, g_nowait, p); TRY("a wait before the end of loaders", program, g_wait, p); } else n += 2; if (!agx2) TRY("prefetch 3", program, g_span, p); else n++;
   TRY("merge limits 0", packet, p_merge, p); TRY("ppp_ctrl 0x200", packet, p_ppp200, p); TRY("ppp_ctrl 0x203", packet, p_ppp203, p); TRY("background object and depth clear 0", packet, p_bgobj, p);
   TRY("ppp_multisamplectl 0x44", packet, p_corner, p);
   TRY("only the empty-tiles flag", packet, p_flags, p); TRY("no attachment list", packet, p_nolist, p); TRY("no query buffer", packet, p_query, p);
   render_choices.low_state = !render_choices.low_state; if (m4) TRY("state records with the other data", state, NULL, p); else n++;
   render_choices.low_state = !render_choices.low_state;
   static const uint32_t tile[][2] = {{16, 16}, {32, 16}};
   for (int i = 0; i < 2; i++, n++) if (n >= first && n <= last) { char s[40]; snprintf(s, sizeof(s), "tile %ux%u", tile[i][0], tile[i][1]); p[0] = p[1] = standard(); p[1].load = true; p[0].tiles.w = p[1].tiles.w = tile[i][0]; p[0].tiles.h = p[1].tiles.h = tile[i][1]; run(s, p, 2, p, false); }
   for (uint32_t i = 0; i < 3; i++, n++) if (n >= first && n <= last) { char s[40]; snprintf(s, sizeof(s), "pass type %u", i); p[0] = standard(); p[0].layers[0].pass_type = p[0].layers[1].pass_type = i; run(s, p, 1, p, false); }
   /* A second target filled by reading the first one as a texture: colour = texel + 0x100. */
   if (n >= first && n <= last) {
      p[0] = pass(64, 64, 4); p[1] = pass(64, 64, 4); struct built *b = calloc(2, sizeof(*b)); struct raw_mem a = raw_alloc(&r, 65536, RAW_READBACK), z = raw_alloc(&r, 65536, RAW_READBACK);
      p[0].target.va = a.va; p[1].target.va = z.va; const struct grid all = {1, 0, 0, 0, 0, 0, 1e4f, 1e4f}; add(p, all, "rfs_pos", 5); add(p + 1, all, "rfs_tex", 0x100); p[1].layers[0].texture = &p[0].target;
      for (int i = 0; i < 2; i++) { build_pass(&r, &p[i], &b[i]); b[i].packet.pkt.ta_prior_render = b[i].packet.pkt.frag_prior_render = i; raw_push_render(&q, &b[i].packet); }
      const int k = raw_kick(&q), w = k ? 0 : raw_wait(&q, 3); if (k || w || !raw_ok(&r)) { printf("texture read: GPU PROBLEM %d %d\n", k, w); exit(2); }
      uint32_t bad = 0; for (uint32_t i = 0; i < 4096; i++) bad += ((uint32_t *)z.cpu)[i] != 0x105 + i % 64 + (i / 64 << 16);
      printf("%-44s %s: %u of 4096 pixels wrong\n", "a pass that reads the previous target", bad ? "FAIL" : "ok", bad); fflush(stdout);
   }
   n++;
   /* Less certain ones last. */
   if (r.info.hal_generation == 300) TRY("no program list", packet, p_noprograms, p); else n++;
   none.layer_count = 0; if (n >= first && n <= last) { p[0] = none; p[0].packet = p_noempty; run("no draw, empty tiles not processed (all wrong is right)", p, 1, p, true); } n++;
   if (agx2) {
      TRY("depth and stencil size 0", packet, p_zls, p); TRY("W clamp 0", state, s_wclamp, p); TRY("stencil masks 0", state, s_stencil, p); TRY("counts word: more samplers than used", state, s_samplers, p);
      TRY("packet: more samplers than used", packet, p_samplers, p);
   }
   printf("%d experiments\n", n);
}

int
main(int argc, char **argv)
{
   const bool vary_only = argc > 1 && !strcmp(argv[1], "vary");
   const int first = argc > 1 ? atoi(argv[1]) : 0, last = argc > 2 ? atoi(argv[2]) : 99; int n = 0;
   raw_open(&r); raw_queue_open(&r, &q); times = raw_alloc(&r, 4096, RAW_READBACK);
   printf("generation %u%c HAL%u\n", r.info.gpu_generation, r.info.gpu_variant, r.info.hal_generation);
   if (vary_only) { vary(argc > 2 ? atoi(argv[2]) : 0, argc > 3 ? atoi(argv[3]) : 99); return 0; }
#define CASE if (n++ >= first && n - 1 <= last)
   const struct grid none = {1, 0, -400, 8, 0, 0, 100, 100}, all = {1, 0, 0, 0, 0, 0, 1e4f, 1e4f}, small = {256, 4, 0, 0, 4, 4, 3.25f, 3.25f};
   struct pass p[2];
   CASE { p[0] = pass(64, 64, 4); add(p, none, NULL, 1); run("clear, one triangle off screen", p, 1, p, false); }
   CASE { p[0] = pass(64, 64, 4); run("clear, no draw", p, 1, p, false); }
   CASE { p[0] = pass(64, 64, 4); add(p, all, NULL, 0xcafe0001); run("one full-screen triangle", p, 1, p, false); }
   CASE { p[0] = pass(64, 64, 4); add(p, all, "rfs_pos", 0x01000000); run("full-screen triangle, colour from position", p, 1, p, false); }
   CASE { p[0] = pass(64, 64, 4); add(p, (struct grid){1, 0, 0, 0, 0, 0, 64.25f, 64.25f}, NULL, 7); run("triangle over half the target", p, 1, p, false); }
   CASE { p[0] = pass(64, 64, 4); add(p, small, "rfs_pos", 0); run("256 small triangles", p, 1, p, false); }
   CASE { p[0] = pass(64, 64, 4); p[1] = pass(64, 64, 4); p[1].load = true; add(p, all, "rfs_pos", 0); add(p + 1, small, NULL, 0xbeef); run("two passes, the second loads the first", p, 2, p, false); }
   CASE { p[0] = pass(64, 64, 4); p[1] = p[0]; add(p, (struct grid){1, 0, 1, 0, 0, 0, 64.25f, 64.25f}, NULL, 7); add(p + 1, (struct grid){1, 0, 0, 0, 0, 0, 64.25f, 64.25f}, NULL, 7); run("wrong on purpose: moved by one pixel", p, 1, p + 1, true); }
   static const uint32_t bytes[] = {1, 2, 8, 16};
   for (int i = 0; i < 4; i++) CASE { char s[64]; snprintf(s, sizeof(s), "%u bytes per pixel, clear + draw + load", bytes[i]); p[0] = p[1] = pass(200, 100, bytes[i]); p[1].load = true; add(p, small, NULL, 0x01020304); add(p + 1, (struct grid){64, 3, 8, 8, 24, 11, 20.25f, 10.25f}, NULL, 0x51627384); run(s, p, 2, p, false); }
   CASE { p[0] = pass(2048, 1024, 4); add(p, (struct grid){32768, 8, 0, 0, 8, 8, 7.25f, 7.25f}, "rfs_pos", 0); run("2048x1024, 32768 triangles", p, 1, p, false); }
   printf("%d cases passed\n", last < n ? last - first + 1 : n - first); return 0;
}
