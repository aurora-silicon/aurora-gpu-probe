/* One render pass from a short description, shared by test_render.c and measure_render.c. */
#ifndef RENDER_PASS_H
#define RENDER_PASS_H
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "enc_render.h"
#include "asm/shaders.h"

/* A grid of right triangles, all in pixels: triangle t sits at column t % columns, row t / columns; see rvs_tri. */
struct grid { uint32_t triangles, columns_log2; float x, y, step_x, step_y, w, h; };
struct layer { struct grid grid; const char *fragment; uint32_t color[4]; uint32_t width; /* nonzero: one more uniform, for rl_fput and rl_fget */ uint32_t repeat; /* draws of the same grid, 0 = 1 */
   uint32_t pass_type; /* 0 opaque, 1 translucent, 2 punch-through */ const struct target *texture; /* rfs_tex reads it */
   const char *vertex; uint32_t vertex_uniforms[9], vertex_uniform_count, vertices; /* another vertex shader than rvs_tri: its uniforms and vertex count; grid is ignored */
   uint64_t indirect_va; /* nonzero: the draw takes its counts from here */ };
struct pass {
   struct target target; struct tiles tiles; bool load; uint32_t clear[4];
   const struct target *load_from; /* with load: read the tiles from this image of the same format, not from target */
   const struct target *partial_to; /* partial renders keep the tiles in this image, not in target: it changes only if tiler memory really ran out */
   struct layer layers[4]; uint32_t layer_count;
   bool no_store;
   void (*state)(struct render_state *); void (*program)(struct render_program *); void (*packet)(struct raw_render *); /* last-minute changes, for experiments */
};
struct built { struct raw_render packet; struct drm_aurora_render_program_v2 programs[3]; struct drm_aurora_attachment attachment; struct render_stream stream; };

static uint32_t pass_bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static const struct shader *
pass_shader(const struct raw *r, const char *name)
{
   const struct asm_shader *s = asm_shader(r, name); if (!s) { fprintf(stderr, "no shader %s\n", name); exit(1); }
   return &s->s;
}

/* The nine words rvs_tri reads. */
static void
grid_uniforms(uint32_t u[9], const struct grid *g, uint32_t w, uint32_t h)
{
   const float sx = 2.f / w, sy = 2.f / h; const float f[7] = {g->step_x * sx, g->step_y * sy, g->x * sx - 1, g->y * sy - 1, g->w * sx, g->h * sy, 0.5f};
   u[0] = (1u << g->columns_log2) - 1; u[1] = g->columns_log2; for (int i = 0; i < 7; i++) u[2 + i] = pass_bits(f[i]);
}

/* Allocates everything the pass needs; nothing is reused or freed. */
static void
build_pass(struct raw *r, const struct pass *p, struct built *b)
{
#define PROGRAM(g) ((p->program ? p->program(&g) : (void)0), enc_render_program(r, &g, &p->tiles))
   char name[32]; const struct target *t = &p->target;
   struct raw_mem data = raw_alloc(r, 4096, RAW_DATA); uint32_t d[8], used = 192;
   enc_texture_descriptor(r, d, p->load && p->load_from ? p->load_from : t); memcpy(data.cpu, d, 32);
   enc_store_descriptor(r, d, t); memcpy((char *)data.cpu + 64, d, 32);
   enc_sampler_descriptor(r, d); memcpy((char *)data.cpu + 128, d, 32);
   struct raw_mem query = raw_alloc(r, 16384, RAW_DATA);
   /* One scissor (whole target) and one depth bias (none). The M4's Mesa keeps them in the code window. */
   struct raw_mem limits = raw_alloc(r, 4096, r->info.hal_generation == 200 ? RAW_CODE : RAW_DATA);
   const uint32_t scissor[4] = {t->w, t->h, 0, pass_bits(1)}; memcpy(limits.cpu, scissor, 16);

   struct render_program g = render_program_defaults(r, STAGE_BACKGROUND, NULL); struct pass_programs pp = {0};
   snprintf(name, sizeof(name), "rbg_clear_%u", t->bytes); g.code = pass_shader(r, name); memcpy(g.uniforms, p->clear, 16); g.uniform_count = 4;
   const uint64_t clear = p->load ? 0 : PROGRAM(g);
   snprintf(name, sizeof(name), "rbg_load_%u", t->bytes); g.code = pass_shader(r, name); g.staging = 2;
   const uint32_t from[4] = {(uint32_t)data.va, data.va >> 32, (uint32_t)(data.va + 128), (data.va + 128) >> 32}; memcpy(g.uniforms, from, 16);
   if (!r->agx3) { g.texture = data.va; g.sampler = data.va + 128; g.uniform_count = 0; }
   pp.samples = p->load; pp.partial_background = PROGRAM(g); pp.background = p->load ? pp.partial_background : clear;
   g = render_program_defaults(r, STAGE_STORE, NULL); snprintf(name, sizeof(name), "reot_%u", t->bytes < 4 ? t->bytes * 8 : 32); g.code = pass_shader(r, name);
   g.uniforms[0] = (uint32_t)(data.va + 64); g.uniforms[1] = (data.va + 64) >> 32; g.uniform_count = 3;
   if (!r->agx3) { g.texture = data.va + 64; g.uniform_count = 0; }
   if (p->no_store) g.code = pass_shader(r, "rnone");
   pp.store = pp.partial_store = PROGRAM(g);
   if (p->partial_to) { /* the same two programs with descriptors of their own */
      const uint64_t to = data.va + 1024; enc_texture_descriptor(r, d, p->partial_to); memcpy((char *)data.cpu + 1024, d, 32); enc_store_descriptor(r, d, p->partial_to); memcpy((char *)data.cpu + 1088, d, 32);
      if (r->agx3) { g.uniforms[0] = (uint32_t)(to + 64); g.uniforms[1] = (to + 64) >> 32; } else g.texture = to + 64;
      pp.partial_store = PROGRAM(g);
      g = render_program_defaults(r, STAGE_BACKGROUND, NULL); snprintf(name, sizeof(name), "rbg_load_%u", t->bytes); g.code = pass_shader(r, name); g.staging = 2;
      if (r->agx3) { memcpy(g.uniforms, (const uint32_t[]){(uint32_t)to, to >> 32, from[2], from[3]}, 16); g.uniform_count = 4; } else { g.texture = to; g.sampler = data.va + 128; }
      pp.partial_background = PROGRAM(g);
   }

   uint32_t draws = 0; for (uint32_t i = 0; i < p->layer_count; i++) draws += p->layers[i].repeat ? p->layers[i].repeat : 1;
   b->stream = render_stream_alloc(r, 4096 + draws * 20, 16384);
   struct render_state st = render_state_defaults(r, t->w, t->h, &p->tiles); st.scissor = limits.va; st.depth_bias = limits.va + 64;
   if (p->state) p->state(&st);
   enc_render_barrier(r, &b->stream, st.barrier);
   uint32_t total = 0;
   for (uint32_t i = 0; i < p->layer_count; i++) {
      const struct layer *l = &p->layers[i];
      if (l->grid.triangles * 3 > 98304) { fprintf(stderr, "too many triangles in one draw\n"); exit(1); }
      const uint32_t vertices = l->vertices ? l->vertices : l->grid.triangles * 3;
      g = render_program_defaults(r, STAGE_VERTEX, pass_shader(r, l->vertex ? l->vertex : "rvs_tri")); g.uniform_count = l->vertex ? l->vertex_uniform_count : 9;
      if (l->vertex) memcpy(g.uniforms, l->vertex_uniforms, sizeof(l->vertex_uniforms)); else grid_uniforms(g.uniforms, &l->grid, t->w, t->h);
      st.vertex = PROGRAM(g);
      snprintf(name, sizeof(name), "rfs_%u", t->bytes);
      g = render_program_defaults(r, STAGE_FRAGMENT, pass_shader(r, l->fragment ? l->fragment : name)); memcpy(g.uniforms, l->color, 16); g.uniform_count = 4; if (l->width) g.uniforms[4] = l->width, g.uniform_count = 6;
      if (l->texture) {
         enc_texture_descriptor(r, d, l->texture); memcpy((char *)data.cpu + used, d, 32); const uint64_t from[2] = {data.va + used, data.va + 128}; used += 64;
         if (r->agx3) { memcpy(g.uniforms + 4, from, 16); g.uniform_count = 8; g.staging = 2; } else { g.texture = from[0]; g.sampler = from[1]; }
      }
      st.fragment = PROGRAM(g);
      struct render_state one = st; one.pass |= l->pass_type << 29; if (l->texture && !r->agx3) one.fs_words[0] |= 1 << 9; /* 4 sampler states */ enc_render_state(r, &b->stream, &one);
      for (uint32_t k = 0; k < (l->repeat ? l->repeat : 1); k++) enc_draw(r, &b->stream, &st, &(struct draw){vertices, 1, 0, l->indirect_va});
      total += vertices / 3 * (l->repeat ? l->repeat : 1);
   }
   enc_render_end(r, &b->stream);
   b->packet = render_packet_defaults(r, t, &p->tiles, &st, &b->stream, &pp, query.va, b->programs, &b->attachment);
   /* The driver says so of 4 at most. 64 is tried on the M1, M4 and M5; the chips with the M4's formats and newer scheduling get the driver's number. */
   if (total > (raw_render_context(&r->info) ? 4 : 64)) b->packet.pkt.render_flags &= ~DRM_AURORA_RENDER_FEW_PRIMITIVES;
   if (p->packet) p->packet(&b->packet);
#undef PROGRAM
}
#endif
