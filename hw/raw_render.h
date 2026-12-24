/* The kernel's render packet for raw.h. Every field the kernel takes is in struct raw_render; nothing is filled in here. */
#ifndef RAW_RENDER_H
#define RAW_RENDER_H
#include "raw.h"

struct raw_render {
   /* Waits ta_prior_* (tiling half) and frag_prior_* (fragment half): 0 none, 1 the previous one, N counts back.
    * Also the stream, target size, tile size, samples, tile memory per sample and the four per-tile programs. */
   struct drm_aurora_pkt_render pkt;
   struct drm_aurora_sub_timestamps times;       /* where the start and end of each half are stored, 0 for none */
   const struct drm_aurora_render_program_v2 *programs; uint32_t program_count;    /* HAL300 */
   const struct drm_aurora_attachment *attachments; uint32_t attachment_count;     /* what tile stores may write */
};
void raw_push_render(struct raw_queue *q, const struct raw_render *c); /* adds a packet; raw_kick runs it */
#endif
