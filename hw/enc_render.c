/* Picks the render encoder for this GPU generation. */
#include <string.h>
#include "enc_render.h"
#define FAMILY(p) \
   struct render_stream p##_render_stream_alloc(struct raw *, uint32_t, uint32_t); struct render_program p##_render_program_defaults(const struct raw *, enum stage, const struct shader *); \
   uint64_t p##_enc_render_program(struct raw *, const struct render_program *, const struct tiles *); struct render_state p##_render_state_defaults(const struct raw *, uint32_t, uint32_t, const struct tiles *); \
   void p##_enc_render_state(const struct raw *, struct render_stream *, const struct render_state *); void p##_enc_draw(const struct raw *, struct render_stream *, const struct render_state *, const struct draw *); \
   void p##_enc_render_barrier(const struct raw *, struct render_stream *, uint32_t); void p##_enc_render_end(const struct raw *, struct render_stream *); \
   void p##_enc_store_descriptor(const struct raw *, uint32_t *, const struct target *); void p##_enc_texture_descriptor(const struct raw *, uint32_t *, const struct target *); void p##_enc_sampler_descriptor(const struct raw *, uint32_t *); \
   struct raw_render p##_render_packet_defaults(const struct raw *, const struct target *, const struct tiles *, const struct render_state *, const struct render_stream *, const struct pass_programs *, uint64_t, \
                                                struct drm_aurora_render_program_v2 *, struct drm_aurora_attachment *);
FAMILY(agx2) FAMILY(agx3)
#define PICK(call) (r->agx3 ? agx3_##call : agx2_##call)
struct render_stream render_stream_alloc(struct raw *r, uint32_t c, uint32_t s) { return PICK(render_stream_alloc(r, c, s)); }
struct render_program render_program_defaults(const struct raw *r, enum stage s, const struct shader *c) { return PICK(render_program_defaults(r, s, c)); }
uint64_t enc_render_program(struct raw *r, const struct render_program *p, const struct tiles *t) { return PICK(enc_render_program(r, p, t)); }
struct program
enc_texture_program(struct raw *r, const struct shader *code, const uint32_t uniforms[4], uint64_t texture, uint64_t sampler)
{
   const struct tiles none = {32, 32, 1, 4}; /* unused by compute */
   struct render_program p = render_program_defaults(r, STAGE_COMPUTE, code); memcpy(p.uniforms, uniforms, 16); p.uniform_count = 4;
   if (r->agx3) { const uint64_t d[2] = {texture, sampler}; memcpy(p.uniforms + 4, d, 16); p.uniform_count = 8; p.staging = 8; /* an image store stages 8, a fetch 2: what is staged beyond the count is lost without a fault */ } else { p.texture = texture; p.sampler = sampler; }
   struct program out = {.va = enc_render_program(r, &p, &none), .regs_16 = code->regs_16, .uniforms = p.uniform_count / 2};
   if (!r->agx3) { out.word0 = 1 << 1 | 1 << 4 | 1 << 9 | 1 << 12; /* 64 uniform halves, 8 texture states, 4 samplers, 16 preshader registers */ out.word1 = (uint32_t)(out.va - r->code_base); }
   return out;
}
struct render_state render_state_defaults(const struct raw *r, uint32_t w, uint32_t h, const struct tiles *t) { return PICK(render_state_defaults(r, w, h, t)); }
void enc_render_state(const struct raw *r, struct render_stream *s, const struct render_state *st) { PICK(enc_render_state(r, s, st)); }
void enc_draw(const struct raw *r, struct render_stream *s, const struct render_state *st, const struct draw *d) { PICK(enc_draw(r, s, st, d)); }
void enc_render_barrier(const struct raw *r, struct render_stream *s, uint32_t w) { PICK(enc_render_barrier(r, s, w)); }
void enc_render_end(const struct raw *r, struct render_stream *s) { PICK(enc_render_end(r, s)); }
void enc_store_descriptor(const struct raw *r, uint32_t o[8], const struct target *t) { PICK(enc_store_descriptor(r, o, t)); }
void enc_texture_descriptor(const struct raw *r, uint32_t o[8], const struct target *t) { PICK(enc_texture_descriptor(r, o, t)); }
void enc_sampler_descriptor(const struct raw *r, uint32_t o[8]) { PICK(enc_sampler_descriptor(r, o)); }
struct raw_render render_packet_defaults(const struct raw *r, const struct target *t, const struct tiles *l, const struct render_state *st, const struct render_stream *s, const struct pass_programs *p, uint64_t q,
                                         struct drm_aurora_render_program_v2 g[3], struct drm_aurora_attachment *a) { return PICK(render_packet_defaults(r, t, l, st, s, p, q, g, a)); }
