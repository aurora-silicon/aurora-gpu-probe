/* Compute encodings for generation 15 and up: agx3b (M3, M4, A18), agx3c (M5) and agx3d (M6, never run by us).
 * NOTES-agx3.md says for every constant here where it came from and whether it is understood.
 *
 * A launch does not name the shader. It names a small "loader" program that the hardware runs
 * first; the loader puts values in the shader's uniform registers and then hands over the
 * shader's address, its workgroup memory and its spill space. We build that loader here. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "enc.h"

/* Things a driver does that may not be needed. All on = what Mesa does. test_agx3.c turns them
 * off one at a time. Not in enc.h: struct program has no room for loader choices. */
struct agx3_options {
   int fetch_span;        /* 0..3, how far to prefetch the shader; -1 = what Mesa picks */
   bool helper_call;      /* loader calls the per-core helper at the start of the code window */
   bool code_header;      /* size word and constant program in front of the shader */
   bool end_wait;         /* agx3b: wait for all register slots before the loader ends */
} agx3_options = {-1, true, true, true};

#define MAX_UNIFORMS 8 /* 64-bit values; the loader holds them in r2..r17, the range Mesa also uses */
#define DIE(...) do { fprintf(stderr, "enc_agx3: " __VA_ARGS__); fputc('\n', stderr); exit(1); } while (0)

static bool agx3d(const struct raw *r) { return r->info.hal_generation >= 400; }
static bool agx3c(const struct raw *r) { return r->info.hal_generation >= 300 && !agx3d(r); }
static void put(uint8_t *b, uint32_t *n, const void *p, uint32_t len) { memcpy(b + *n, p, len); *n += len; }
#define BYTES(b, n, ...) do { const uint8_t x_[] = {__VA_ARGS__}; put(b, n, x_, sizeof(x_)); } while (0)
static void put16(uint8_t *b, uint32_t *n, const uint16_t *w, uint32_t count) { for (uint32_t i = 0; i < count; i++) BYTES(b, n, w[i] & 0xff, w[i] >> 8); }

/* ldimm r<reg>, value: the 8-byte form, the same on agx3b and agx3c. */
static void
put_imm(uint8_t *b, uint32_t *n, uint32_t reg, uint32_t v)
{
   const uint16_t w[4] = {0x800c | (reg & 15) << 4 | (v & 0x7f) << 8, 0x0002 | (reg >> 4 & 3) << 6 | (v >> 25) << 9,
                          (v >> 7 & 15) << 1 | (v >> 11 & 3) << 10, (v >> 13 & 15) | (v >> 17 & 0xff) << 4};
   put16(b, n, w, 4);
}

/* copy u<dst>, r<src>: 32 bits, last use of the source, no waits. */
static void put_uniform(uint8_t *b, uint32_t *n, uint32_t dst, uint32_t src) { BYTES(b, n, 0x0b | (dst & 15) << 4, src << 1 & 0x7f, 0x09 | (dst >> 4 & 3) << 6, 0x04 | (src >> 6 & 1) << 4); }

/* The three state instructions: workgroup memory, shader address, spill space. */
static void
put_state(uint8_t *b, uint32_t *n, bool c, uint64_t shader, uint32_t span, uint32_t local)
{
   if (c) {
      const uint16_t lm[4] = {local ? 0x000f | (local & 0x7ff) << 5 : 0x0007, 0x0c00 | (local >> 11) << 3, 0, 0};
      const uint16_t sh[5] = {0x0007 | (shader >> 6 & 0x3ff) << 6, 0x0e40 | span << 3, 0, shader >> 16, shader >> 32};
      const uint16_t tp[5] = {0x0007, 0x0d00, 0, 0, 0};
      put16(b, n, lm, 4); put16(b, n, sh, 5); put16(b, n, tp, 5);
   } else {
      static const uint8_t span_code[4] = {2, 0, 1, 3};
      const uint16_t lm[4] = {0x0077, 0x412a, local ? 0x0080 | (local >> 6 & 0xff) << 8 : 0, local >> 14};
      const uint16_t sh[5] = {0x0177, 0x002a | (shader >> 6 & 0x1ff) << 7, shader >> 15, shader >> 31, (shader >> 47 & 1) | span_code[span] << 1};
      const uint16_t tp[5] = {0x00f7, 0x002a, 0, 0, 0};
      put16(b, n, lm, 4); put16(b, n, sh, 5); put16(b, n, tp, 5);
   }
}

/* The M6 has its own forms of the same instructions, and the launch no longer finds the shader's registers by itself: the last
 * state instruction names their number, a power of two from 8 on. The M5's loader put through Mesa's re-encoder gives these bytes. */
static void
put_imm_d(uint8_t *b, uint32_t *n, uint32_t reg, uint32_t v)
{
   const uint8_t to = reg << 1 | 1;
   if (!v) BYTES(b, n, 0x01, to);
   else if (v < 0x10000) BYTES(b, n, 0x41, to, v & 0xff, v >> 8);
   else BYTES(b, n, 0x11, to, v & 0xff, v >> 8 & 0xff, v >> 16 & 0xff, v >> 24);
}
static void
put_loader_d(uint8_t *b, uint32_t *n, uint64_t shader, uint32_t span, uint32_t local, uint32_t regs_16, uint64_t table, const uint64_t *uniforms, uint32_t count)
{
   uint32_t regs = 8; while (regs < (regs_16 + 1) / 2) regs *= 2;
   const uint64_t to = shader | span;
   for (uint32_t i = 0; i < 2 * count; i++) put_imm_d(b, n, 2 + i, (uint32_t)(uniforms[i / 2] >> (i & 1) * 32));
   BYTES(b, n, 0x00, local ? 0xd5 : 0xd4, local & 0xff, local >> 8, 0, 0, 0, 0, 0, 0);
   BYTES(b, n, 0x00, 0xd1, to & 0xff, to >> 8 & 0xff, to >> 16 & 0xff, to >> 24 & 0xff, to >> 32 & 0xff, to >> 40 & 0xff, 0x60, 0x30);
   BYTES(b, n, 0x00, 0xd0, regs / 8, 0, 0, 0, 0, 0, 0, 0, 0, 0);
   if (agx3_options.helper_call) { /* before the uniform copies here, as Mesa has it */
      put_imm_d(b, n, 1, 0); BYTES(b, n, 0x21, 0x02, 0x01, 0x00, 0x00, 0x00);
      put_imm_d(b, n, 0, (uint32_t)table); BYTES(b, n, 0x2b, 0x01, 0x01, 0x03, 0x00, 0x40, 0x01, 0x08);
      put_imm_d(b, n, 1, table >> 32); BYTES(b, n, 0x10, 0x52, 0x0d, 0x00);
   }
   for (uint32_t i = 0; i < 2 * count; i++) if (!local || i / 2 != 2) BYTES(b, n, 0xc3, i << 1, (2 + i) << 1, 0x10);
   BYTES(b, n, 0x08, 0x04);
}

/* Calls table + 16 * (special register 14, which counts cores). */
static void
put_helper_call(uint8_t *b, uint32_t *n, bool c, uint64_t table)
{
   put_imm(b, n, 1, 0);
   if (c) BYTES(b, n, 0x34, 0x81, 0x01, 0x00, 0x20, 0x00, 0xa0, 0x02);
   else BYTES(b, n, 0x14, 0x81, 0x11, 0x06, 0x00, 0x00, 0x00, 0x00);
   put_imm(b, n, 0, (uint32_t)table);
   if (c) BYTES(b, n, 0x27, 0x04, 0x04, 0x1a, 0x21, 0x00, 0xa3, 0x02, 0x88, 0x80, 0x00, 0x00);
   else BYTES(b, n, 0x9f, 0x11, 0x54, 0x00, 0x02, 0x00, 0x08, 0xa8, 0x10, 0x05);
   put_imm(b, n, 1, table >> 32);
   if (c) BYTES(b, n, 0x27, 0x04, 0x04, 0x00, 0x30, 0x00, 0xa4, 0x12);
   else BYTES(b, n, 0x0f, 0x12, 0x54, 0x00, 0x4c, 0x00);
}

/* The page at the start of the code window: tables of 16-byte helpers, one per core, that all
 * jump to the same last entry: set the profile control register, return. */
static uint32_t helper_table(const struct raw *r) { return agx3d(r) ? 0x200 : agx3c(r) ? 0x100 * r->info.num_clusters_total : 0x100; }

/* The M6 has four tables whatever its size: six helpers, the last entry twice, nops. */
static void
window_page_d(uint8_t *page)
{
   static const uint8_t last[8] = {0x00, 0xd1, 0x22, 0x00, 0x00, 0x00, 0x00, 0x74}; const uint32_t size = 0x640;
   memcpy(page, &size, 4);
   for (uint32_t i = 0x40; i < size; i += 2) page[i] = 0x08; /* nop */
   for (uint32_t t = 0x200; t < 0x600; t += 0x100) {
      for (uint32_t i = 0; i < 6; i++) memcpy(page + t + i * 16, (const uint8_t[10]){0x00, 0x0e, (6 - i) * 16}, 10);
      memcpy(page + t + 0x60, last, 8); memcpy(page + t + 0x70, last, 8);
   }
}
static void
window_page(struct raw *r)
{
   static struct { int fd; uint32_t vm; } done[64]; static uint32_t count;
   for (uint32_t i = 0; i < count; i++) if (done[i].fd == r->fd && done[i].vm == r->vm) return;
   if (count == 64) DIE("too many devices");
   done[count].fd = r->fd; done[count++].vm = r->vm;

   const uint64_t next = r->code_next; r->code_next = r->code_base; /* raw_open leaves this page free */
   struct raw_mem m = raw_alloc(r, RAW_PAGE, RAW_CODE); r->code_next = next;
   uint8_t page[RAW_PAGE] = {0};
   /* A core that finds no helper would run whatever lies there. */
   if (r->info.num_cores_per_cluster > (agx3d(r) ? 6 : 10) || (agx3d(r) && r->info.num_clusters_total > 4)) raw_refuse(r, "a cluster of so many cores, or so many clusters,");
   if (agx3d(r)) { window_page_d(page); memcpy(m.cpu, page, sizeof(page)); return; }
   const bool c = agx3c(r); const uint32_t clusters = r->info.num_clusters_total;
   const uint32_t size = c ? clusters * 0x300 + 0x40 : 0x340, tables = c ? 2 * clusters : 2;
   /* The newer firmware's agx3b parts get one helper per core and at least six, the others ten. */
   const uint32_t cores = r->info.num_cores_per_cluster, slots = c || r->info.sched_tier == DRM_AURORA_TIER_CLASSIC ? 10 : cores > 6 ? cores : 6;
   if (size > RAW_PAGE) DIE("%u clusters do not fit the window page", clusters);
   memcpy(page, &size, 4);
   for (uint32_t i = 0x40; i < size; i += 2) page[i] = 0x06; /* nop */
   static const uint8_t last_b[16] = {0xf7, 0x03, 0xaa, 0x00, 0x8f, 0x02, 0x54, 0x01, 0x06, 0x00, 0x06, 0x00, 0x06, 0x00, 0x06, 0x00};
   for (uint32_t t = 0; t < tables; t++) {
      uint8_t *base = page + helper_table(r) + t * 0x100;
      for (uint32_t i = 0; i < slots + 2; i++) {
         static const uint32_t jump_c[10] = {0x0e33005e, 0x0e31405e, 0x0e31005e, 0x0e1b405e, 0x0e1b005e, 0x0e19405e, 0x0e19005e, 0x0e13405e, 0x0e13005e, 0x0e11405e};
         static const uint8_t last_c[16] = {0x07, 0x00, 0x10, 0x0f, 0x00, 0x00, 0x27, 0x00, 0x04, 0x00, 0x20, 0x00, 0xa5, 0x0a, 0x06, 0x00};
         uint8_t *e = base + i * 16; const uint8_t jump_b[10] = {0x0f, 0x00, 0x54, (slots - i) * 16};
         if (i >= slots) memcpy(e, c ? last_c : last_b, 16);
         else if (c) { memset(e, 0, 10); memcpy(e, &jump_c[i], 4); }
         else memcpy(e, jump_b, 10);
      }
   }
   /* Special register 14 is 16 * cluster + core, so agx3b's two tables only reach two clusters. Mesa fills the rest of the page with
    * returns, all but the word that ends the list of blocks. M4 Max, M3 Max; not tried by us. */
   if (!c && clusters > 2) for (uint32_t i = 0x200 + (slots + 2) * 16; i + 16 <= RAW_PAGE; i += 16) if (i != size) memcpy(page + i, last_b, 16);
   memcpy(m.cpu, page, sizeof(page));
}

/* Workgroup memory is handed out in 64-byte steps, at least 256 (Mesa's rule). */
static uint32_t local_size(uint32_t bytes) { return !bytes ? 0 : bytes <= 256 ? 256 : (bytes + 63) & ~63u; }

struct program
agx3_enc_program(struct raw *r, const struct shader *s, const uint64_t *uniforms, uint32_t count)
{
   const bool c = agx3c(r), d = agx3d(r); const uint32_t local = local_size(s->local_bytes);
   if (!s->size || s->size & 1) DIE("shader size %u", s->size);
   if (!s->regs_16 || s->regs_16 > 256) DIE("%u registers", s->regs_16);
   /* The stop instruction tells the M6's code from the others'. Running one as the other is a hang at best. */
   const bool ends_d = s->size >= 2 && s->code[s->size - 2] == 0x08 && s->code[s->size - 1] == 0x04;
   if (ends_d != d) raw_refuse(r, "running another chip's shader code");
   if (count > MAX_UNIFORMS) DIE("%u uniforms, at most %u", count, MAX_UNIFORMS);
   if (local > 32768) DIE("%u bytes of workgroup memory", local);
   window_page(r);

   /* One allocation: 0x40 header, 0x40 constant program, shader, 0x40 zeros, loader. */
   const uint32_t block = 0x80 + ((s->size + 63) & ~63u), at = block + 0x40;
   struct raw_mem m = raw_alloc(r, at + 0x400, RAW_CODE);
   uint8_t *b = calloc(1, at + 0x400); if (!b) DIE("out of memory");
   if (agx3_options.code_header) {
      memcpy(b, &block, 4);
      for (uint32_t i = 0x40; i < 0x80; i += 2) b[i] = d ? 0x08 : 0x06; /* nop */
      static const uint8_t wait_end[] = {0x03, 0x00, 0x07, 0x00, 0x02, 0x00, 0x00, 0x00, 0x60, 0x00, 0x0e, 0x00, 0x00, 0x00}, end[] = {0x0e, 0x00, 0x00, 0x00};
      if (d) memcpy(b + 0x40, (const uint8_t[]){0x08, 0x04}, 2); else if (c) memcpy(b + 0x40, end, sizeof(end)); else memcpy(b + 0x40, wait_end, sizeof(wait_end));
   }
   memcpy(b + 0x80, s->code, s->size);

   struct program p = {.va = m.va + at, .main_va = m.va + 0x80, .regs_16 = s->regs_16, .local_bytes = local, .uniforms = count};
   uint32_t span = (block - 0x80) >> 7; if (span > 3) span = 3;
   if (!c && !d) span = 0; /* Mesa: 0 for direct launches, 3 for indirect ones */
   if (agx3_options.fetch_span >= 0) span = agx3_options.fetch_span & 3;

   uint8_t *l = b + at; uint32_t n = 0;
   if (d) { put_loader_d(l, &n, p.main_va, span, local, s->regs_16, r->code_base + helper_table(r), uniforms, count); goto done; }
   for (uint32_t i = 0; i < 2 * count; i++) put_imm(l, &n, 2 + i, (uint32_t)(uniforms[i / 2] >> (i & 1) * 32));
   put_state(l, &n, c, p.main_va, span, local);
   /* agx3c: the call must come after the uniform copies, or the shader reads zeros (Mesa). */
   if (!c && agx3_options.helper_call) put_helper_call(l, &n, c, r->code_base + helper_table(r));
   for (uint32_t i = 0; i < 2 * count; i++) if (!local || i / 2 != 2) put_uniform(l, &n, i, 2 + i); /* u4_u5 holds the workgroup memory base */
   if (c && agx3_options.helper_call) put_helper_call(l, &n, c, r->code_base + helper_table(r));
   if (!c && agx3_options.end_wait) BYTES(l, &n, 0x03, 0x00, 0x07, 0x00, 0x02, 0x00, 0x00, 0x00, 0x60, 0x00);
   BYTES(l, &n, 0x0e, 0x00, 0x00, 0x00);
done:
   if (n > 0x400) DIE("loader too long");
   memcpy(m.cpu, b, at + 0x400); free(b);
   return p;
}

/* threads all 0 means the size is not known yet (indirect). */
struct launch
agx3_launch_defaults(const struct raw *r, const uint32_t threads[3], const uint32_t local[3])
{
   (void)r;
   struct launch l = {.threads = {threads[0], threads[1], threads[2]}, .local = {local[0], local[1], local[2]}};
   l.subkernel_x = threads[0] && threads[1] < 2 && threads[2] < 2 ? 0 : 4; /* Mesa's rule */
   return l;
}

/* Word 0 (barrier_words.none) adds nothing: as a stream word it would start a launch. The M6 has only the strong barrier, with or
 * without bits 2 to 4 (write back to memory): the weak word between launches hangs its launcher (Mesa's hk_queue.c), so nothing
 * else gets into its streams. The driver puts the strong one behind every launch, and so do we: nobody has seen it go without. */
static bool strong_d(uint32_t word) { return (word & ~0x1cu) == 0x60001560; }
static bool ends_strong(const struct stream *s) { uint32_t last = 0; if (s->len >= 4) memcpy(&last, s->cpu + s->len - 4, 4); return strong_d(last); }

static void put32(struct stream *s, uint32_t v) { if (s->len + 4 > s->cap) DIE("command stream full"); memcpy(s->cpu + s->len, &v, 4); s->len += 4; }

void
agx3_enc_launch(const struct raw *r, struct stream *s, const struct program *p, const struct launch *l)
{
   if (p->va & 63) DIE("loader not aligned");
   if (l->indirect_va && !r->indirect) raw_refuse(r, "a launch with its size in memory");
   for (int i = 0; i < 3; i++) if (!l->local[i] || l->local[i] > 0x7ff || (!l->indirect_va && !l->threads[i])) DIE("bad grid");
   if (agx3d(r) && s->len && !ends_strong(s)) put32(s, 0x60001560);
   /* Bit 27: read three workgroup counts from memory. Mesa does this on HAL300 only and runs a
    * helper program on HAL200, but the M4 does it too (test_agx3.c). */
   put32(s, ((l->subkernel_x & 7) << 17 | (l->indirect_va ? 1u << 27 : 0) | (agx3d(r) && p->local_bytes ? 1u << 23 : 0) | p->word0) ^ l->word0_xor);
   put32(s, ((uint32_t)(p->va >> 38 & 0x3ff) << 22 | p->word1) ^ l->word1_xor);
   put32(s, (uint32_t)(p->va >> 6));
   put32(s, 0x40000000 | (uint32_t)(p->va >> 40 & 0xff));
   if (l->indirect_va) { if (l->indirect_va & 3) DIE("indirect address not aligned"); put32(s, (uint32_t)(l->indirect_va >> 32)); put32(s, (uint32_t)l->indirect_va); }
   else for (int i = 0; i < 3; i++) put32(s, l->threads[i]);
   for (int i = 0; i < 3; i++) put32(s, l->local[i]);
}

void
agx3_enc_barrier(const struct raw *r, struct stream *s, uint32_t word)
{
   if (!word) return;
   if (word >> 29 != 3) DIE("%#x is no barrier word", word); /* see enc_agx2.c */
   if (agx3d(r) && !strong_d(word)) raw_refuse(r, "any barrier but the strong one");
   put32(s, word);
}
void
agx3_enc_end(const struct raw *r, struct stream *s)
{
   if (agx3d(r) && !ends_strong(s)) put32(s, 0x60001560);
   put32(s, 0x40000000);
}

bool
agx3_enc_resources(const struct raw *r, const struct program *p, const struct launch *l, struct drm_aurora_compute_program *out)
{
   if (agx3d(r)) { /* raw_push() turns this into the M6's own record. `pad` carries what the M5's has no field for */
      *out = (struct drm_aurora_compute_program){.threadgroup_bytes = p->local_bytes, .threads = l->local[0] * l->local[1] * l->local[2], .pad = p->regs_16};
      return true;
   }
   if (!agx3c(r) || !(r->info.feat_compat & DRM_AURORA_FEAT_COMPUTE_RESOURCES)) return false;
   *out = (struct drm_aurora_compute_program){.threadgroup_bytes = p->local_bytes, .threads = l->local[0] * l->local[1] * l->local[2]};
   return true;
}

struct barrier_words
agx3_enc_barrier_words(const struct raw *r)
{
   /* Mesa has the longer word for the M3 and M4 and this one for the A18 Pro, M4 Pro, M4 Max and M5: those whose firmware schedules in the
    * new way (the kernel's sched_tier). */
   const bool classic = r->info.sched_tier == DRM_AURORA_TIER_CLASSIC;
   if (agx3d(r)) return (struct barrier_words){.none = 0, .weak = 0x60001560, .strong = 0x60001560, .strong_memory = 0x6000157c}; /* see agx3_enc_barrier() */
   /* With two dies Mesa's weak word also writes back to memory. */
   if (agx3c(r) && r->info.num_dies > 1) return (struct barrier_words){.none = 0, .weak = 0x6000017c, .strong = 0x60001560, .strong_memory = 0x6000157c};
   return (struct barrier_words){.none = 0, .weak = 0x60000160, .strong = 0x60001560, .strong_memory = classic ? 0x600215fe : 0x6000157c};
}
