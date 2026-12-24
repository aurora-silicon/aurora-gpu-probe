/* enc.h for M1 and M2 (AGX2 launches: a USC word list binds uniforms, shared memory, code and registers).
 * Where each constant comes from, and which are only copied from Mesa: NOTES-agx2.md. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "enc.h"

/* Values taken from Mesa without knowing what they do, kept settable so a test can change them.
 * The field widths are the hardware's; a count of 0 means the maximum. */
struct agx2_choices {
   uint32_t shared_layout;    /* USC Shared bits 10..15 */
   uint32_t shared_none_size; /* USC Shared bits 24..31 when no workgroup memory is used */
   uint32_t shader_unk2;      /* USC Shader bits 10..15 */
   uint32_t registers_unk4;   /* USC Registers bits 24..31 */
   uint32_t texture_groups;   /* launch word 0 bits 4..8, groups of 8 texture states; we bind none */
   uint32_t preshader_groups; /* launch word 0 bits 12..15, groups of 16 registers; we have no preshader */
   uint32_t tail_traps;       /* trap instructions after the code */
} agx2_choices = {.shared_layout = 0x24, .shared_none_size = 0, .shader_unk2 = 3, .registers_unk4 = 1, .texture_groups = 1, .preshader_groups = 1, .tail_traps = 8};

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "enc_agx2: %s is false\n", #x); exit(1); } } while (0)
enum { USC_ALIGN = 64, CODE_ALIGN = 128, UNIFORMS_PER_WORD = 16 /* 64 halves */, MAX_UNIFORMS = 128 };
static uint32_t div_up(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

/* G14X (M2 Pro, Max, Ultra) takes two more launch words. M2 does not. */
static bool is_g14x(const struct raw *r) { return r->info.gpu_generation == 14 && r->info.gpu_variant != 'G'; }

struct launch
agx2_launch_defaults(const struct raw *r, const uint32_t threads[3], const uint32_t local[3])
{
   (void)r; struct launch l = {0};
   memcpy(l.threads, threads, sizeof(l.threads)); memcpy(l.local, local, sizeof(l.local)); return l;
}

struct program
agx2_enc_program(struct raw *r, const struct shader *s, const uint64_t *uniforms, uint32_t count)
{
   CHECK(count <= MAX_UNIFORMS && s->regs_16 >= 1 && s->regs_16 <= 256 && s->local_bytes < 65536);
   uint8_t usc[256]; uint32_t n = 0;
#define PUT(value, bytes) do { const uint64_t v_ = (value); memcpy(usc + n, &v_, bytes); n += bytes; } while (0)
   struct raw_mem u = {0};
   if (count) { u = raw_alloc(r, count * 8, RAW_DATA); memcpy(u.cpu, uniforms, count * 8); }
   for (uint32_t i = 0; i < count; i += UNIFORMS_PER_WORD) {
      const uint32_t start = i * 4, halves = (count - i < UNIFORMS_PER_WORD ? count - i : UNIFORMS_PER_WORD) * 4;
      const uint64_t from = u.va + i * 8;
      CHECK(from >> 40 == 0);
      /* 0x1d writes halves 0..255 of the uniform file, 0x3d halves 256..511; size 64 is stored as 0. */
      PUT((start < 256 ? 0x1d : 0x3d) | (uint64_t)(start & 255) << 8 | (uint64_t)(halves & 63) << 20 | (from >> 2) << 26, 8);
   }
   PUT(0x4d | (s->local_bytes ? 1u << 8 : 0) | agx2_choices.shared_layout << 10 |
       (s->local_bytes ? div_up(s->local_bytes, 256) : agx2_choices.shared_none_size) << 24, 4);

   /* The word list and the code share one allocation in the code window; both addresses are offsets from its base. */
   const uint32_t usc_bytes = (n + 6 + 4 + 2 + CODE_ALIGN - 1) & ~(CODE_ALIGN - 1);
   struct raw_mem m = raw_alloc(r, usc_bytes + s->size + agx2_choices.tail_traps * 2, RAW_CODE);
   const uint64_t list = m.va - r->code_base, code = list + usc_bytes;
   CHECK((code + s->size) >> 32 == 0 && list % USC_ALIGN == 0);
   PUT(0x0d | agx2_choices.shader_unk2 << 10 | code << 16, 6);
   PUT(0x8d | (div_up(s->regs_16, 8) & 31) << 8 | agx2_choices.registers_unk4 << 24, 4);
   PUT(0x88, 2); /* no preshader; also the last word of the list */
#undef PUT
   CHECK(n <= usc_bytes);
   memcpy(m.cpu, usc, n); uint8_t *text = (uint8_t *)m.cpu + usc_bytes; memcpy(text, s->code, s->size);
   /* An atomic on memory needs one more bit where several clusters (M1 only) or dies share it. Ours are the last thing before the stop. */
   const bool wide = (r->info.gpu_generation == 13 && r->info.num_clusters_total > 1) || r->info.num_dies > 1; uint8_t *a = s->size >= 10 ? text + s->size - 10 : NULL;
   if (wide && a && a[0] == 0x15 && a[1] == 0 && a[3] == 0x8c && a[4] == 0 && a[5] == 0x50) a[5] |= 0x20;
   for (uint32_t i = 0; i < agx2_choices.tail_traps; i++) memcpy((uint8_t *)m.cpu + usc_bytes + s->size + i * 2, &(uint16_t){0x0008}, 2);

   const uint32_t uniform_groups = count ? div_up(count * 4, 64) & 7 : 1;
   return (struct program){.va = m.va, .main_va = m.va + usc_bytes, .regs_16 = s->regs_16, .local_bytes = s->local_bytes, .uniforms = count,
      .word0 = uniform_groups << 1 | agx2_choices.texture_groups << 4 | agx2_choices.preshader_groups << 12, .word1 = (uint32_t)list};
}

static void
emit(struct stream *s, const uint32_t *w, uint32_t words)
{
   if (s->len + words * 4 > s->cap) { fprintf(stderr, "enc_agx2: stream full\n"); exit(1); }
   memcpy(s->cpu + s->len, w, words * 4); s->len += words * 4;
}

void
agx2_enc_launch(const struct raw *r, struct stream *s, const struct program *p, const struct launch *l)
{
   CHECK(l->subkernel_x == 0); /* an AGX3 field */
   uint32_t w[10], n = 0;
   w[n++] = (p->word0 | (l->indirect_va ? 1u << 27 : 0)) ^ l->word0_xor; /* block type 0; mode 0 direct, 1 indirect */
   w[n++] = p->word1 ^ l->word1_xor;
   if (is_g14x(r)) { w[n++] = 0; w[n++] = 1u << 30; } /* untested; Mesa's agx_cdm_launch() */
   if (l->indirect_va) {
      CHECK(l->indirect_va >> 40 == 0 && l->indirect_va % 4 == 0);
      w[n++] = l->indirect_va >> 32; w[n++] = (uint32_t)l->indirect_va;
   } else {
      for (int i = 0; i < 3; i++) w[n++] = l->threads[i];
   }
   for (int i = 0; i < 3; i++) w[n++] = l->local[i];
   emit(s, w, n);
}

/* Word 0 adds nothing. The top three bits say what a word is: without them the GPU takes it for a launch and starts garbage. 0x160 for 0x60000160 cost an M1 its GPU until the next boot. */
void agx2_enc_barrier(const struct raw *r, struct stream *s, uint32_t word) { (void)r; if (!word) return; CHECK(word >> 29 == 3); emit(s, &word, 1); }
void agx2_enc_end(const struct raw *r, struct stream *s) { (void)r; emit(s, (uint32_t[]){2u << 29, 0}, 2); }
bool agx2_enc_resources(const struct raw *r, const struct program *p, const struct launch *l, struct drm_aurora_compute_program *out) { (void)r; (void)p; (void)l; (void)out; return false; }

struct barrier_words
agx2_enc_barrier_words(const struct raw *r)
{
   (void)r;
   return (struct barrier_words){.none = 3u << 29, .weak = 3u << 29 | 0x170, .strong = 3u << 29 | 0x1ff, .strong_memory = 3u << 29 | 0xfffff};
}
