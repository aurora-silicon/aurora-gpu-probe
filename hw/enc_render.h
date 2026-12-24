/* Builds the bytes the GPU reads for a render pass: shader launch programs, pipeline state, draws, the per-tile
 * programs and the image descriptors. As in enc.h, a value copied from Mesa without being understood is a settable
 * field with that value as its default. NOTES-render.md says which is which.
 * enc_render_agx2.c covers M1 (HAL100; other AGX2 chips untested), enc_render_agx3.c M4 (HAL200) and M5 (HAL300). */
#ifndef ENC_RENDER_H
#define ENC_RENDER_H
#include "enc.h"
#include "raw_render.h"

/* A linear colour image. bytes per pixel: 1, 2, 4 (one integer channel), 8 (two), 16 (four). */
struct target { uint64_t va; uint32_t w, h, pitch, bytes; };

enum stage { STAGE_VERTEX, STAGE_FRAGMENT, STAGE_BACKGROUND, STAGE_STORE, STAGE_COMPUTE /* only through enc_texture_program */ };

/* The part of a pass every per-pixel program must agree on. */
struct tiles { uint32_t w, h, samples, bytes; /* tile memory per sample; the driver rounds up to 8 */ };

/* One program: a shader and what its loader sets up. */
struct render_program {
   const struct shader *code; enum stage stage;
   uint32_t uniforms[16], uniform_count;  /* u0.. as 32-bit values */
   uint32_t staging;                      /* staging registers the shader hands to fixed hardware, in 32-bit units, even */
   int32_t release;                       /* pixel ordering classes the loader releases, -1 for none */
   uint32_t fetch_span;                   /* 0..3, how far to prefetch the shader */
   bool helper_call, end_wait;            /* as in enc_agx3.c */
   uint64_t texture, sampler;             /* AGX2 only: one descriptor each, 0 for none. On AGX3 the shader gets addresses in uniforms. */
};

/* Pipeline state, by the hardware's record. Two-element fields are front and back faces. */
struct render_state {
   uint32_t barrier;                      /* first word of the stream */
   uint64_t vertex, fragment;             /* loaders */
   uint32_t vs_word, vs_template, vs_outputs[2], vs_last, fs_words[3], fs_template, fs_last;
   uint32_t preamble[5];                  /* M5 only */
   uint32_t w_clamp, cull2;               /* sent before and after the shaders */
   uint32_t region[3];                    /* tiles-1 across (bit 31: on), tiles-1 down */
   float viewport[6];                     /* centre x, half width, centre y, half height, near, depth range */
   uint32_t varyings[4];
   uint32_t output_select, output1, viewports, vertex_words;
   uint32_t isp, face[2], stencil[2], query;
   uint32_t pass, face2[2], pass_last;
   uint32_t cull;                         /* bits 0..1 cull front/back, 16 front is counterclockwise, 10 clip depth, 11 clamp depth, 7..8 provoking vertex */
   uint32_t last[2];
   uint32_t limits;                       /* AGX2 only: which scissor (bits 0..15) and depth bias (16..31) of the packet's arrays */
   uint64_t scissor, depth_bias;          /* M5 names these in the stream, M4 in the packet */
   uint32_t draw_word, draw_last;         /* draw_last: M5 only */
};
struct draw { uint32_t vertices, instances, first; uint64_t indirect_va; /* nonzero: read four words (vertices, instances, first, first instance) from here instead */ };

/* Choices without a field of their own. low_state: on the M4, keep state records at 0x1000800000 as Mesa does. */
extern struct render_choices { bool low_state; } render_choices;

/* Command stream and state records; the stream points into the records. */
struct render_stream { struct stream cmd, state; };

struct render_stream render_stream_alloc(struct raw *r, uint32_t cmd_bytes, uint32_t state_bytes);
struct render_program render_program_defaults(const struct raw *r, enum stage stage, const struct shader *code);
uint64_t enc_render_program(struct raw *r, const struct render_program *p, const struct tiles *t); /* address of the loader */
/* A compute program that fetches from a texture: AGX2 binds the two descriptors, AGX3 shaders get their addresses in u4_u5 and u6_u7. */
struct program enc_texture_program(struct raw *r, const struct shader *code, const uint32_t uniforms[4], uint64_t texture, uint64_t sampler);
struct render_state render_state_defaults(const struct raw *r, uint32_t w, uint32_t h, const struct tiles *t);
void enc_render_state(const struct raw *r, struct render_stream *s, const struct render_state *st);
void enc_draw(const struct raw *r, struct render_stream *s, const struct render_state *st, const struct draw *d);
void enc_render_barrier(const struct raw *r, struct render_stream *s, uint32_t word);
void enc_render_end(const struct raw *r, struct render_stream *s);
/* 32 bytes each: what the end-of-tile program stores to, and what a shader fetches from. */
void enc_store_descriptor(const struct raw *r, uint32_t out[8], const struct target *t);
void enc_texture_descriptor(const struct raw *r, uint32_t out[8], const struct target *t);
void enc_sampler_descriptor(const struct raw *r, uint32_t out[8]);

struct pass_programs { uint64_t background, store, partial_background, partial_store; bool samples; /* background reads a texture; AGX2 counts samplers */ }; /* loaders */
/* Fills the kernel's packet. The caller keeps programs[3] and attachment alive until raw_push_render and may change anything after. */
struct raw_render render_packet_defaults(const struct raw *r, const struct target *t, const struct tiles *tiles, const struct render_state *st,
                                         const struct render_stream *s, const struct pass_programs *p, uint64_t query_va,
                                         struct drm_aurora_render_program_v2 programs[3], struct drm_aurora_attachment *attachment);
#endif
