/* Render encodings for M1 (AGX2). Shaders start through a USC word list, as in enc_agx2.c. NOTES-render.md explains every constant. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "enc_render.h"

#define DIE(...) do { fprintf(stderr, "enc_render_agx2: " __VA_ARGS__); fputc('\n', stderr); exit(1); } while (0)
static uint32_t fbits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
/* The draw word that takes its counts from memory: bits 22..24 (counts follow) off, bit 26 (an address follows) on. */
#define INDIRECT(word) (((word) & ~0x01c00000u) | 1u << 26)
static uint32_t log2_of(uint32_t v) { return 31 - __builtin_clz(v); }

struct render_program
agx2_render_program_defaults(const struct raw *r, enum stage stage, const struct shader *code) { (void)r; return (struct render_program){.code = code, .stage = stage, .release = -1}; }

uint64_t
agx2_enc_render_program(struct raw *r, const struct render_program *p, const struct tiles *t)
{
   const struct shader *s = p->code; uint8_t usc[128] = {0}; uint32_t n = 0;
   if (p->uniform_count > 16 || !s->size || s->regs_16 > 256) DIE("bad program");
#define PUT(value, bytes) do { const uint64_t v_ = (value); memcpy(usc + n, &v_, bytes); n += bytes; } while (0)
   const bool fragment = p->stage == STAGE_FRAGMENT, vertex = p->stage == STAGE_VERTEX, compute = p->stage == STAGE_COMPUTE;
   if (p->uniform_count) { /* u0.. are read from memory */
      struct raw_mem u = raw_alloc(r, 64, RAW_DATA); memcpy(u.cpu, p->uniforms, p->uniform_count * 4);
      PUT(0x1d | (uint64_t)(p->uniform_count * 2) << 20 | (u.va >> 2) << 26, 8);
   }
   if (p->texture) PUT(0xdd | 1 << 20 | (p->texture >> 3) << 27, 8);
   if (p->sampler) PUT(0x9d | 1 << 20 | (p->sampler >> 3) << 27, 8);
   if (vertex || compute) PUT(0x4d | 0x24 << 10, 4);
   else {
      const uint32_t bytes = (t->bytes + 7) & ~7u, layout = t->w == 16 ? 0x36 : t->h == 16 ? 0x3f : 0x2f;
      PUT(0x4d | 1 << 8 | layout << 10 | log2_of(t->samples) << 16 | bytes / 8 << 20 | (t->w * t->h * bytes * t->samples / 256) << 24, 4);
   }
   struct raw_mem m = raw_alloc(r, 128 + s->size + 16, RAW_CODE); const uint64_t code = m.va + 128 - r->code_base;
   if ((code + s->size) >> 32) DIE("code out of reach");
   PUT(0x0d | (vertex || compute ? 3 : fragment ? 2 : 0) << 10 | code << 16, 6);
   const uint32_t regs = vertex && s->regs_16 < 14 ? 14 : s->regs_16; /* r5 and r6 arrive filled */
   PUT(0x8d | ((regs + 7) / 8 & 31) << 8 | fragment << 13 | (uint32_t)(vertex || fragment || compute) << 24, 4);
   if (fragment) PUT(0x0002f358, 4); /* depth test before the shader */
   PUT(0x88, 2);
#undef PUT
   memcpy(m.cpu, usc, n); memcpy((uint8_t *)m.cpu + 128, s->code, s->size);
   for (int i = 0; i < 8; i++) memcpy((uint8_t *)m.cpu + 128 + s->size + i * 2, &(uint16_t){0x0008}, 2);
   return m.va;
}

struct render_stream
agx2_render_stream_alloc(struct raw *r, uint32_t cmd_bytes, uint32_t state_bytes)
{
   struct raw_mem c = raw_alloc(r, cmd_bytes, RAW_DATA), s = raw_alloc(r, state_bytes, RAW_DATA);
   return (struct render_stream){{c.cpu, c.va, 0, c.size}, {s.cpu, s.va, 0, s.size}};
}

struct render_state
agx2_render_state_defaults(const struct raw *r, uint32_t w, uint32_t h, const struct tiles *t)
{
   (void)r; (void)t;
   return (struct render_state){.barrier = 0x20000008, .vs_word = 0x1012, .fs_words = {0x1012}, .vs_outputs = {0x404, 0}, .w_clamp = 0x2edbe6ff, .cull2 = 0x20,
      .region = {0x80000000 | ((w + 31) / 32 - 1), (h + 31) / 32 - 1, 0}, .viewport = {w / 2.f, w / 2.f, h / 2.f, h / 2.f, 0, 1},
      .vertex_words = 4, .isp = 0x10200, .face = {0x07200f00, 0x07200f00}, .stencil = {0x0e00ffff, 0x0e00ffff},
      .pass = 0x200, .face2 = {0x07e00000, 0x07e00000}, .cull = 0x10480, .draw_word = 0x61c00600};
}

static void put32(struct stream *s, uint32_t v) { if (s->len + 4 > s->cap) DIE("stream full"); memcpy(s->cpu + s->len, &v, 4); s->len += 4; }
/* A state record, and a pointer to it in the stream. The header says which words follow, in bit order. */
#define RECORD(s, header, ...) do { const uint32_t w_[] = {header, __VA_ARGS__}; record(s, w_, sizeof(w_) / 4); } while (0)
static void
record(struct render_stream *s, const uint32_t *w, uint32_t n)
{
   const uint64_t at = s->state.va + s->state.len;
   if (at >> 40) DIE("state records out of reach");
   put32(&s->cmd, n << 8 | (uint32_t)(at >> 32)); put32(&s->cmd, (uint32_t)at);
   for (uint32_t i = 0; i < n; i++) put32(&s->state, w[i]);
}

void agx2_enc_render_barrier(const struct raw *r, struct render_stream *s, uint32_t word) { (void)r; if (word >> 29 != 1) DIE("%#x is no barrier word", word); /* see agx2_enc_barrier() */ put32(&s->cmd, word); }
void agx2_enc_render_end(const struct raw *r, struct render_stream *s) { (void)r; put32(&s->cmd, 0xc0000000); }

void
agx2_enc_render_state(const struct raw *r, struct render_stream *s, const struct render_state *st)
{
   const uint32_t vs = (uint32_t)(st->vertex - r->code_base), fs = (uint32_t)(st->fragment - r->code_base); const float *v = st->viewport;
   RECORD(s, 0x16010000, st->w_clamp, st->preamble[0], st->preamble[1], st->preamble[2], st->preamble[3]);
   const uint32_t state[6] = {0x4000002e, st->vs_word, vs | st->vs_template, st->vs_outputs[0], st->vs_last, 0 /* padding */};
   for (int i = 0; i < 6; i++) put32(&s->cmd, state[i]);
   RECORD(s, 0x00000d00, st->limits, st->region[0], st->region[1], st->region[2], fbits(v[0]), fbits(v[1]), fbits(v[2]), fbits(v[3]), fbits(v[4]), fbits(v[5]));
   RECORD(s, 0x09ee00ff, st->isp, st->pass, st->face[0], st->face2[0], st->stencil[0], st->face[1], st->face2[1], st->stencil[1], st->output_select, st->varyings[0], st->varyings[1],
          st->cull, st->cull2, st->fs_words[0], fs | st->fs_template, st->fs_words[1], st->fs_words[2], st->query, st->vertex_words);
}

void
agx2_enc_draw(const struct raw *r, struct render_stream *s, const struct render_state *st, const struct draw *d)
{
   (void)r;
   if (d->indirect_va) { put32(&s->cmd, INDIRECT(st->draw_word)); put32(&s->cmd, d->indirect_va >> 32); put32(&s->cmd, (uint32_t)d->indirect_va); return; }
   put32(&s->cmd, st->draw_word); put32(&s->cmd, d->vertices); put32(&s->cmd, d->instances); put32(&s->cmd, d->first);
}

static uint32_t
format(const struct target *t) /* bits 0..15: 2D, linear, channels, unsigned integer */
{
   const uint32_t channels = t->bytes == 1 ? 0x00 : t->bytes == 2 ? 0x09 : t->bytes == 4 ? 0x21 : t->bytes == 8 ? 0x31 : t->bytes == 16 ? 0x38 : 99;
   if (channels == 99 || t->va & 15 || t->pitch & 15 || t->pitch < t->w * t->bytes || !t->w || t->w > 16384 || t->h > 16384) DIE("bad target");
   return 2 | channels << 6 | 2 << 13;
}
static void put_bits(uint32_t *w, uint32_t at, uint32_t size, uint64_t v) { for (uint32_t i = 0; i < size; i++) w[(at + i) / 32] |= (uint32_t)(v >> i & 1) << ((at + i) % 32); }

/* 24 bytes each; the last 8 stay 0. */
void
agx2_enc_store_descriptor(const struct raw *r, uint32_t out[8], const struct target *t)
{
   (void)r; memset(out, 0, 32); out[0] = format(t) | (t->bytes == 16 ? 0xe4 : t->bytes == 8 ? 0x04 : 0) << 16;
   put_bits(out, 24, 14, t->w - 1); put_bits(out, 38, 14, t->h - 1); put_bits(out, 64, 36, t->va >> 4); put_bits(out, 104, 21, t->pitch - 4);
}

void
agx2_enc_texture_descriptor(const struct raw *r, uint32_t out[8], const struct target *t)
{
   (void)r; memset(out, 0, 32); out[0] = format(t) | (t->bytes == 16 ? 0x688 : t->bytes == 8 ? 0x948 : 0x968) << 16;
   put_bits(out, 28, 14, t->w - 1); put_bits(out, 42, 14, t->h - 1); put_bits(out, 66, 36, t->va >> 4); put_bits(out, 110, 16, (t->pitch - 16) >> 4);
}
void agx2_enc_sampler_descriptor(const struct raw *r, uint32_t out[8]) { (void)r; memset(out, 0, 32); out[0] = 0x680e0000; out[1] = 0x1b; }

struct raw_render
agx2_render_packet_defaults(const struct raw *r, const struct target *t, const struct tiles *tiles, const struct render_state *st, const struct render_stream *s,
                            const struct pass_programs *p, uint64_t query_va, struct drm_aurora_render_program_v2 programs[3], struct drm_aurora_attachment *attachment)
{
   (void)programs; const uint32_t none = 0x1012, sampler = 0x1212; /* register counts of the word list: 64 uniforms, 8 texture states, 0 or 4 samplers, 16 preshader */
#define STAGE(va, spec) {.usc_offset = (uint32_t)((va) - r->code_base) | 4, .rsrc_spec = spec}
   struct raw_render c = {.pkt = {.vdm_ctrl_stream_base = s->cmd.va, .isp_scissor_base = st->scissor, .isp_dbias_base = st->depth_bias, .isp_oclqry_base = query_va,
      .ppp_ctrl = 0x202, .ppp_multisamplectl = 0x88, .render_flags = DRM_AURORA_RENDER_PROCESS_EMPTY_TILES | DRM_AURORA_RENDER_FEW_PRIMITIVES,
      .width_px = t->w, .height_px = t->h, .layers = 1, .samples = tiles->samples, .sample_size_bytes = (tiles->bytes + 7) & ~7u, .utile_width_px = tiles->w, .utile_height_px = tiles->h,
      .isp_merge_upper_x = fbits(1.732051f / t->w), .isp_merge_upper_y = fbits(1.732051f / t->h), .isp_zls_pixels = (t->h - 1) << 15 | (t->w - 1), .isp_bgobjvals = 0x300,
      .bg = STAGE(p->background, p->samples ? sampler : none), .eot = STAGE(p->store, none), .partial_bg = STAGE(p->partial_background, sampler), .partial_eot = STAGE(p->partial_store, none)}};
#undef STAGE
   *attachment = (struct drm_aurora_attachment){.pointer = t->va, .size = (uint64_t)t->pitch * t->h};
   c.attachments = attachment; c.attachment_count = 1;
   return c;
}
