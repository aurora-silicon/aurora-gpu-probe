/* Builds the bytes the GPU reads for compute work. Every choice a driver could make is a
 * field here, never a hidden default: if a value is copied from what Mesa happens to do,
 * name it and make it settable. Two implementations: enc_agx2.c (M1, M2), enc_agx3.c (M3 on). */
#ifndef ENC_H
#define ENC_H
#include "raw.h"

/* Machine code plus what the hardware must be told about it. Produced by hw/asm. */
struct shader { const uint8_t *code; uint32_t size; uint32_t regs_16; /* 16-bit registers used */ uint32_t local_bytes; /* workgroup memory */ };

/* A shader made launchable. Uniforms are 64-bit values the shader reads from its first
 * uniform registers (u0_u1.. as 32-bit pairs). uniform_va is where they are stored. */
struct program { uint64_t va; uint64_t main_va; uint32_t regs_16, local_bytes, uniforms; uint32_t word0, word1; /* launch template bits this program needs */ };

/* Bits a driver chooses for one launch. Start from launch_defaults() and change one at a time. */
struct launch {
   uint32_t threads[3];        /* direct: total threads per axis */
   uint32_t local[3];          /* threads per workgroup per axis */
   uint64_t indirect_va;       /* nonzero: read three workgroup counts from here instead */
   uint32_t subkernel_x;       /* AGX3 word 0 bits 17..19 */
   uint32_t word0_xor, word1_xor; /* experiments on any other bit; 0 normally */
};

struct stream { uint8_t *cpu; uint64_t va; uint32_t len, cap; };

struct launch launch_defaults(const struct raw *r, const uint32_t threads[3], const uint32_t local[3]);
struct program enc_program(struct raw *r, const struct shader *s, const uint64_t *uniforms, uint32_t count);
void enc_launch(const struct raw *r, struct stream *s, const struct program *p, const struct launch *l);
void enc_barrier(const struct raw *r, struct stream *s, uint32_t word); /* the exact 32-bit barrier word */
void enc_end(const struct raw *r, struct stream *s);
/* What the kernel must be told about a program (HAL300); returns false when it needs nothing. */
bool enc_resources(const struct raw *r, const struct program *p, const struct launch *l, struct drm_aurora_compute_program *out);

/* Known barrier words, by what the evidence says they do. Both files fill this in. */
struct barrier_words { uint32_t none, weak, strong, strong_memory; };
struct barrier_words enc_barrier_words(const struct raw *r);
#endif
