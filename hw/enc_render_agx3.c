/* Render encodings for M4 (HAL200, agx3b) and M5 (HAL300, agx3c). NOTES-render.md explains every constant. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "enc_render.h"

#define DIE(...) do { fprintf(stderr, "enc_render: " __VA_ARGS__); fputc('\n', stderr); exit(1); } while (0)
static bool m5(const struct raw *r) { return r->info.hal_generation >= 300; }
/* The M3 has the M4's formats but an older firmware interface; the M6 has formats of its own. Neither was tried. */
static void check_chip(const struct raw *r) { if (r->info.hal_generation < 200 || r->info.hal_generation >= 400) raw_refuse(r, "rendering"); }
static uint32_t fbits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

struct render_choices render_choices = {.low_state = true};

struct code { uint8_t b[0x400]; uint32_t n; };
static void put16(struct code *c, uint32_t count, const uint16_t *w) { if (c->n + 2 * count > sizeof(c->b)) DIE("loader too long"); memcpy(c->b + c->n, w, 2 * count); c->n += 2 * count; }
#define WORDS(c, ...) do { const uint16_t w_[] = {__VA_ARGS__}; put16(c, sizeof(w_) / 2, w_); } while (0)

/* ldimm r<reg>, v and copy u<dst>, r<src>, as in enc_agx3.c. */
static void
put_imm(struct code *c, uint32_t reg, uint32_t v)
{
   WORDS(c, 0x800c | (reg & 15) << 4 | (v & 0x7f) << 8, 0x0002 | (reg >> 4 & 3) << 6 | (v >> 25) << 9, (v >> 7 & 15) << 1 | (v >> 11 & 3) << 10, (v >> 13 & 15) | (v >> 17 & 0xff) << 4);
}
static void put_uniform(struct code *c, uint32_t dst, uint32_t src) { WORDS(c, 0x0b | (dst & 15) << 4 | (src << 1 & 0x7f) << 8, 0x0409 | (dst >> 4 & 3) << 6); }

/* Tile memory layout, shader address, staging registers. */
static void
put_state(struct code *c, bool m5, const struct render_program *p, const struct tiles *t, uint64_t shader)
{
   const bool pixels = p->stage != STAGE_VERTEX && p->stage != STAGE_COMPUTE, big = t->w == 32;
   const uint32_t tile = t->w == 32 ? t->h == 32 ? 2 : 1 : 0, bytes = (t->bytes + 7) & ~7u; /* 0: 16x16, 1: 32x16, 2: 32x32 */
   if (m5) {
      static const uint8_t size[3] = {0xac, 0x1c, 0x2c}, samples[9] = {[1] = 0, [2] = 1, [4] = 2, [8] = 3};
      if (pixels) WORDS(c, 0x0017, size[tile] << 8, 0x0000, (big ? 0x18 : 0x10) | samples[t->samples] << 6 | bytes << 8);
      else WORDS(c, 0x0007, 0x0c00, 0, 0);
      WORDS(c, 0x0007 | (shader >> 6 & 0x3ff) << 6, 0x0e40 | p->fetch_span << 3, 0, shader >> 16, shader >> 32);
      WORDS(c, 0x0007 | p->staging / 2 << 5, 0x0d00, 0, 0, 0);
   } else {
      static const uint8_t span[4] = {2, 0, 1, 3}, size[3] = {0x41, 0x43, 0x4b}, samples[5] = {[1] = 2, [2] = 0, [4] = 1};
      if (t->samples > 4) DIE("%u samples", t->samples);
      if (pixels) WORDS(c, 0x0077, 0x002a | samples[t->samples] << 7 | (bytes / 8) << 9 | (tile == 2 ? 0x4000 : 0), size[tile], 0);
      else WORDS(c, 0x0077, 0x412a, 0, 0);
      WORDS(c, 0x0177, 0x002a | (shader >> 6 & 0x1ff) << 7, shader >> 15, shader >> 31, (shader >> 47 & 1) | span[p->fetch_span] << 1);
      WORDS(c, 0x00f7, 0x002a | (p->staging / 2 & 1) << 15, p->staging / 4, 0, 0);
   }
}

/* Calls table + 16 * (special register 14, the core). The tables are built by the first enc_program() call. */
static void
put_helper_call(struct code *c, bool m5, uint64_t table)
{
   put_imm(c, 1, 0);
   if (m5) WORDS(c, 0x8134, 0x0001, 0x0020, 0x02a0); else WORDS(c, 0x8114, 0x0611, 0, 0);
   put_imm(c, 0, (uint32_t)table);
   if (m5) WORDS(c, 0x0427, 0x1a04, 0x0021, 0x02a3, 0x8088, 0x0000); else WORDS(c, 0x119f, 0x0054, 0x0002, 0xa808, 0x0510);
   put_imm(c, 1, table >> 32);
   if (m5) WORDS(c, 0x0427, 0x0004, 0x0030, 0x12a4); else WORDS(c, 0x120f, 0x0054, 0x004c);
}

/* The A18 Pro, M4 Pro and M4 Max (M4 command format, new firmware scheduling) read a table at 0x1000000000 and six ranges after it in every
 * render, each also at its offset from there. Bytes, ranges, access and the kind of buffer are what Mesa's driver sends on its fake GPU
 * (raw_dry/render.py; agx3b_bind0.h, agx_g17p_render_context_low_slots). No such chip has run it for us yet. */
static void
render_context(struct raw *r)
{
   if (!raw_render_context(&r->info)) return;
   const uint64_t next = r->data_next; r->data_next = 0x1000000000ull; const struct raw_mem m = raw_alloc_shared(r, 0x80000); r->data_next = next;
   uint8_t *b = m.cpu; for (int i = 0; i < 6; i++) { b[i * 0x80] = 0x80; b[i * 0x80 + 0x42] = 0x04; b[i * 0x80 + 0x43] = 0x10; }
   b[0x300] = 0xc0; b[0x301] = 0xfc;
   for (uint64_t at = 0x18000; at < 0x78000; at += 0x10000) if (raw_map_again(r, &m, at, at == 0x68000 ? 0xc000 : 0x8000, at)) DIE("cannot map the render context at %llx", (unsigned long long)at);
}

struct render_program
agx3_render_program_defaults(const struct raw *r, enum stage stage, const struct shader *code)
{
   return (struct render_program){.code = code, .stage = stage, .staging = stage == STAGE_VERTEX || stage == STAGE_STORE ? 4 : 0,
      .release = stage == STAGE_FRAGMENT ? 0x2f3 : stage == STAGE_BACKGROUND ? 0x200 : -1, .fetch_span = 0,
      .helper_call = true, .end_wait = !m5(r) && (stage == STAGE_VERTEX || stage == STAGE_STORE || stage == STAGE_COMPUTE)};
}

uint64_t
agx3_enc_render_program(struct raw *r, const struct render_program *p, const struct tiles *t)
{
   const bool c5 = m5(r); const struct shader *s = p->code;
   check_chip(r);
   if (p->uniform_count > 16 || p->staging & 1 || p->fetch_span > 3 || !s->size || (c5 && p->end_wait) /* the instruction is agx3b only */) DIE("bad program");
   static struct { int fd; uint32_t vm; } done[16]; static uint32_t count; uint32_t i = 0; while (i < count && (done[i].fd != r->fd || done[i].vm != r->vm)) i++;
   if (i == count) { /* first use of this address space. One compute program makes enc_agx3.c build the helper tables */
      if (count == 16) DIE("too many address spaces");
      done[count].fd = r->fd; done[count++].vm = r->vm; enc_program(r, &(struct shader){(const uint8_t[]){0x0e, 0, 0, 0}, 4, 1, 0}, NULL, 0); render_context(r);
   }

   /* As in enc_agx3.c: size word, constant program, shader, zeros, loader. */
   const uint32_t block = 0x80 + ((s->size + 63) & ~63u), at = block + 0x40;
   struct raw_mem m = raw_alloc(r, at + 0x400, RAW_CODE); uint8_t *b = m.cpu;
   static const uint8_t wait_end[] = {0x03, 0x00, 0x07, 0x00, 0x02, 0x00, 0x00, 0x00, 0x60, 0x00, 0x0e, 0x00, 0x00, 0x00}, end[] = {0x0e, 0x00, 0x00, 0x00};
   memcpy(b, &block, 4); for (uint32_t i = 0x40; i < 0x80; i += 2) b[i] = 0x06;
   if (c5) memcpy(b + 0x40, end, sizeof(end)); else memcpy(b + 0x40, wait_end, sizeof(wait_end));
   memcpy(b + 0x80, s->code, s->size);

   struct code l = {0};
   for (uint32_t i = 0; i < p->uniform_count; i++) put_imm(&l, 2 + i, p->uniforms[i]);
   put_state(&l, c5, p, t, m.va + 0x80);
   const uint64_t table = r->code_base + (c5 ? 0x100 * r->info.num_clusters_total * (p->stage == STAGE_VERTEX ? 2 : 1) : 0x100);
   const bool late = c5 && p->stage == STAGE_COMPUTE; /* as in enc_agx3.c: M5 compute calls the helper after the uniforms */
   if (p->helper_call && !late) put_helper_call(&l, c5, table);
   for (uint32_t i = 0; i < p->uniform_count; i++) put_uniform(&l, i, 2 + i);
   if (p->helper_call && late) put_helper_call(&l, c5, table);
   if (p->release >= 0) { if (c5) WORDS(&l, 0x0007 | p->release << 3, 0x0400, 0x0000); else WORDS(&l, 0x0207, 0x0054 | p->release << 8, p->release >> 8); }
   if (p->end_wait) WORDS(&l, 0x0003, 0x0007, 0x0002, 0x0000, 0x0060);
   WORDS(&l, 0x000e, 0x0000);
   memcpy(b + at, l.b, sizeof(l.b));
   return m.va + at;
}

struct render_stream
agx3_render_stream_alloc(struct raw *r, uint32_t cmd_bytes, uint32_t state_bytes)
{
   static uint64_t low = 0x1000800000ull; check_chip(r);
   struct raw_mem c = raw_alloc(r, cmd_bytes, RAW_DATA);
   const uint64_t next = r->data_next; if (render_choices.low_state && !m5(r)) r->data_next = low;
   struct raw_mem s = raw_alloc(r, state_bytes, RAW_DATA);
   if (render_choices.low_state && !m5(r)) { low = r->data_next; r->data_next = next; }
   return (struct render_stream){{c.cpu, c.va, 0, c.size}, {s.cpu, s.va, 0, s.size}};
}

struct render_state
agx3_render_state_defaults(const struct raw *r, uint32_t w, uint32_t h, const struct tiles *t)
{
   (void)t; const bool c5 = m5(r);
   return (struct render_state){
      .barrier = 0x21000968, .vs_outputs = {0x404, 0}, .preamble = {0x7aa, 0xe2e00000, 0xf0c00000, 0x23020, 0x1ffff}, .cull2 = 0x80,
      .region = {0x80000000 | ((w + 31) / 32 - 1), (h + 31) / 32 - 1, 0}, .viewport = {w / 2.f, w / 2.f, h / 2.f, h / 2.f, 0, 1},
      .vertex_words = 4, .isp = c5 ? 0x50200 : 0x40200, .face = {0x07200f00, 0x07200f00}, .stencil = {0x0e000000, 0x0e000000},
      .pass = 0x200, .face2 = {0x07e00000, 0x07e00000}, .pass_last = 0x1ffff, .cull = 0x10480,
      .draw_word = c5 ? 0x69c40600 : 0x61c40600, .draw_last = 7};
}

static void put32(struct stream *s, uint32_t v) { if (s->len + 4 > s->cap) DIE("stream full"); memcpy(s->cpu + s->len, &v, 4); s->len += 4; }

/* A state record, and a pointer to it in the stream. Pointers count from 0x1000000000. */
#define RECORD(s, header, ...) do { const uint32_t w_[] = {header, __VA_ARGS__}; record(s, w_, sizeof(w_) / 4); } while (0)
static void
record(struct render_stream *s, const uint32_t *w, uint32_t n)
{
   const uint64_t at = s->state.va + s->state.len - 0x1000000000ull;
   if (at >> 39) DIE("state records out of reach");
   put32(&s->cmd, n << 8 | (uint32_t)(at >> 32)); put32(&s->cmd, (uint32_t)at);
   for (uint32_t i = 0; i < n; i++) put32(&s->state, w[i]);
}

void agx3_enc_render_barrier(const struct raw *r, struct render_stream *s, uint32_t word) { (void)r; if (word >> 29 != 1) DIE("%#x is no barrier word", word); /* see agx2_enc_barrier() */ put32(&s->cmd, word); }
void agx3_enc_render_end(const struct raw *r, struct render_stream *s) { (void)r; put32(&s->cmd, 0xc0000000); }

void
agx3_enc_render_state(const struct raw *r, struct render_stream *s, const struct render_state *st)
{
   const bool c5 = m5(r);
   const uint32_t vs = (uint32_t)(st->vertex >> 38) << 22, fs = (uint32_t)(st->fragment >> 38) << 22;
   const float *v = st->viewport;
   if (c5) RECORD(s, 0x00000001, st->preamble[0], st->preamble[1], st->preamble[2], st->preamble[3], st->preamble[4]);
   RECORD(s, c5 ? 0x00840002 : 0x00410000, st->w_clamp, st->cull2);
   const uint32_t state[7] = {0x4000002e, st->vs_word, vs | st->vs_template, (uint32_t)(st->vertex >> 6), st->vs_outputs[0], st->vs_outputs[1], st->vs_last};
   for (int i = 0; i < 7; i++) put32(&s->cmd, state[i]);
#define REGION(header) RECORD(s, header, st->region[0], st->region[1], st->region[2], fbits(v[0]), fbits(v[1]), fbits(v[2]), fbits(v[3]), fbits(v[4]), fbits(v[5]))
   if (c5) REGION(0x00003000);
   if (c5) RECORD(s, 0x00000300, (uint32_t)(st->depth_bias >> 32) << 16, (uint32_t)st->depth_bias, (uint32_t)(st->scissor >> 32) << 16, (uint32_t)st->scissor);
   RECORD(s, c5 ? 0x10100000 : 0x10040000, st->varyings[0], st->varyings[1], st->varyings[2], st->varyings[3]);
   RECORD(s, c5 ? 0x01000000 : 0x00800000, st->fs_words[0], st->fs_words[1], st->fs_words[2], fs | st->fs_template, (uint32_t)(st->fragment >> 6), st->fs_last);
   if (c5) RECORD(s, 0x00000001, st->preamble[0], st->preamble[1], st->preamble[2], st->preamble[3], st->preamble[4]);
   RECORD(s, c5 ? 0x0c280000 : 0x0c0a0000, st->output_select, st->output1, st->viewports, st->vertex_words);
   if (c5) RECORD(s, 0x020000e0, st->isp, st->face[0], st->face[1], st->stencil[0], st->stencil[1], st->query);
   else RECORD(s, 0x010000b4, st->isp, st->face[0], st->stencil[0], st->face[1], st->stencil[1], st->query);
   RECORD(s, c5 ? 0x02000062 : 0x02000048, st->pass, st->face2[0], st->face2[1], st->pass_last);
   if (!c5) REGION(0x00000c00);
   RECORD(s, c5 ? 0x00840002 : 0x00410000, st->w_clamp, st->cull2);
   RECORD(s, c5 ? 0x00800000 : 0x00200000, st->cull);
   if (c5) RECORD(s, 0x00000400, st->last[0], st->last[1]); else RECORD(s, 0x00000100, st->last[0]);
}

void
agx3_enc_draw(const struct raw *r, struct render_stream *s, const struct render_state *st, const struct draw *d)
{
   if (d->indirect_va) { /* bits 22..24 (counts follow) off, bit 26 (an address follows) on */
      put32(&s->cmd, (st->draw_word & ~0x01c00000u) | 1u << 26); put32(&s->cmd, d->indirect_va >> 32); put32(&s->cmd, (uint32_t)d->indirect_va);
   } else { put32(&s->cmd, st->draw_word); put32(&s->cmd, d->vertices); put32(&s->cmd, d->instances); put32(&s->cmd, d->first); }
   if (m5(r)) put32(&s->cmd, st->draw_last);
}

static uint32_t
format(const struct target *t) /* bits 0..15: 2D, linear, channels, unsigned integer */
{
   const uint32_t channels = t->bytes == 1 ? 0x00 : t->bytes == 2 ? 0x09 : t->bytes == 4 ? 0x21 : t->bytes == 8 ? 0x31 : t->bytes == 16 ? 0x38 : 99;
   if (channels == 99 || t->va & 15 || t->pitch & 15 || t->pitch < t->w * t->bytes || !t->w || t->w > 16384 || t->h > 16384) DIE("bad target");
   return 2 | channels << 6 | 2 << 13;
}
static void put_bits(uint32_t *w, uint32_t at, uint32_t size, uint64_t v) { for (uint32_t i = 0; i < size; i++) w[(at + i) / 32] |= (uint32_t)(v >> i & 1) << ((at + i) % 32); }

void
agx3_enc_store_descriptor(const struct raw *r, uint32_t out[8], const struct target *t)
{
   const uint32_t dim = m5(r) ? 15 : 14, swizzle = t->bytes == 16 ? 0xe4 : t->bytes == 8 ? 0x04 : 0;
   memset(out, 0, 32); out[0] = format(t) | swizzle << 16;
   put_bits(out, 24, dim, t->w - 1); put_bits(out, 24 + dim, dim, t->h - 1);
   put_bits(out, 64, 40, t->va >> 4); put_bits(out, 104, 21, t->pitch - 16);
}

void
agx3_enc_texture_descriptor(const struct raw *r, uint32_t out[8], const struct target *t)
{
   const uint32_t dim = m5(r) ? 15 : 14, swizzle = t->bytes == 16 ? 0x688 : t->bytes == 8 ? 0x948 : 0x968;
   memset(out, 0, 32); out[0] = format(t) | swizzle << 16;
   put_bits(out, 28, dim, t->w - 1); put_bits(out, 28 + dim, dim, t->h - 1);
   put_bits(out, 64, 40, t->va >> 4); put_bits(out, 110, 16, (t->pitch - 16) >> 4);
}
void agx3_enc_sampler_descriptor(const struct raw *r, uint32_t out[8]) { memset(out, 0, 32); out[0] = m5(r) ? 0x680f0000 : 0x680e0000; out[1] = m5(r) ? 0x41b : 0x1b; }

struct raw_render
agx3_render_packet_defaults(const struct raw *r, const struct target *t, const struct tiles *tiles, const struct render_state *st, const struct render_stream *s,
                       const struct pass_programs *p, uint64_t query_va, struct drm_aurora_render_program_v2 programs[3], struct drm_aurora_attachment *attachment)
{
   const uint32_t bytes = (tiles->bytes + 7) & ~7u; const uint64_t resources = 0xffff800000000040ull;
#define STAGE(va, spec) {.usc_offset = (uint32_t)((va) - r->code_base) | 4, .rsrc_spec = spec}
   struct raw_render c = {.pkt = {.vdm_ctrl_stream_base = s->cmd.va, .isp_scissor_base = st->scissor, .isp_dbias_base = st->depth_bias, .isp_oclqry_base = query_va,
      .ppp_ctrl = 0x202, .ppp_multisamplectl = 0x88, .render_flags = DRM_AURORA_RENDER_PROCESS_EMPTY_TILES | DRM_AURORA_RENDER_FEW_PRIMITIVES,
      .width_px = t->w, .height_px = t->h, .layers = 1, .samples = tiles->samples, .sample_size_bytes = bytes, .utile_width_px = tiles->w, .utile_height_px = tiles->h,
      .isp_merge_upper_x = fbits(1.732051f / t->w), .isp_merge_upper_y = fbits(1.732051f / t->h), .depth_clear_value = fbits(1), .isp_bgobjvals = 0x300,
      .bg = STAGE(p->background, resources), .eot = STAGE(p->store, 0), .partial_bg = STAGE(p->partial_background, resources), .partial_eot = STAGE(p->partial_store, 0)}};
#undef STAGE
   *attachment = (struct drm_aurora_attachment){.pointer = t->va, .size = (uint64_t)t->pitch * t->h};
   c.attachments = attachment; c.attachment_count = 1;
   if (m5(r)) {
      const uint32_t block = bytes * tiles->w * tiles->h * tiles->samples;
      programs[0] = (struct drm_aurora_render_program_v2){.legacy = {.stage = 1, .secondary_bytes = 0x10, .imageblock_bytes = block}};
      programs[1] = (struct drm_aurora_render_program_v2){.legacy = {.stage = 0, .secondary_bytes = 0x20}};
      programs[2] = (struct drm_aurora_render_program_v2){.legacy = {.stage = 1, .imageblock_bytes = block}};
      c.programs = programs; c.program_count = 3;
      c.pkt.render_flags |= DRM_AURORA_RENDER_WHOLE_ATTACHMENTS | DRM_AURORA_RENDER_SHADER_WRITES;
   }
   return c;
}
