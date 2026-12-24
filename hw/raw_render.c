#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "raw_render.h"

#define DIE(x) do { fprintf(stderr, "raw_push_render: " x "\n"); exit(1); } while (0)
static void
put(uint8_t *pkt, uint32_t *n, const void *p, uint32_t len) { if (*n + len > DRM_AURORA_MAX_PKT_BYTES) DIE("packet too large"); memcpy(pkt + *n, p, len); *n += len; }

static void
sub(uint8_t *pkt, uint32_t *n, uint32_t type, const void *p, uint32_t count, uint32_t each)
{
   const struct drm_aurora_sub_hdr s = {type, count, sizeof(s) + count * each};
   put(pkt, n, &s, sizeof(s)); put(pkt, n, p, count * each);
}

void
raw_push_render(struct raw_queue *q, const struct raw_render *c)
{
   uint8_t pkt[DRM_AURORA_MAX_PKT_BYTES] = {0}; uint32_t n = 0;
   const struct drm_aurora_sub_timestamps *t = &c->times;
   put(pkt, &n, &(struct drm_aurora_pkt_hdr){.type = DRM_AURORA_PKT_RENDER}, sizeof(struct drm_aurora_pkt_hdr));
   put(pkt, &n, &c->pkt, sizeof(c->pkt));
   if (t->ta_start_va || t->ta_end_va || t->frag_start_va || t->frag_end_va) sub(pkt, &n, DRM_AURORA_SUB_TIMESTAMPS, t, 1, sizeof(*t));
   if (c->program_count) sub(pkt, &n, DRM_AURORA_SUB_RENDER_PROGRAMS_V2, c->programs, c->program_count, sizeof(*c->programs));
   if (c->attachment_count && q->r->info.feat_compat & DRM_AURORA_FEAT_RENDER_ATTACHMENTS) sub(pkt, &n, DRM_AURORA_SUB_ATTACHMENTS, c->attachments, c->attachment_count, sizeof(*c->attachments));
   memcpy(pkt + offsetof(struct drm_aurora_pkt_hdr, size_bytes), &n, 4);
   if (q->prod + n - __atomic_load_n(&q->progress->ring_cons, __ATOMIC_ACQUIRE) > q->bytes) DIE("ring full");
   for (uint32_t i = 0; i < n; i++) q->ring[(q->prod + i) & (q->bytes - 1)] = pkt[i];
   q->prod += n;
}
