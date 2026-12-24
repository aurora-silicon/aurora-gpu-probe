/* Two additions to raw.h that the ordering tests need. */
#ifndef RAW_LITMUS_H
#define RAW_LITMUS_H
#include "raw.h"
/* Maps the same memory at a second GPU address; cpu stays the same. extra_prot as in raw_alloc_mapped. */
struct raw_mem raw_alias(struct raw *r, const struct raw_mem *m, uint32_t extra_prot);
/* raw_kick, but the work waits until other's last kick has finished; NULL: no wait. */
int raw_kick_after(struct raw_queue *q, const struct raw_queue *other);
#endif
