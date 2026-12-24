/* Picks the encoder for this GPU generation. */
#include "enc.h"
#define FAMILY(p) \
   struct launch p##_launch_defaults(const struct raw *, const uint32_t *, const uint32_t *); struct program p##_enc_program(struct raw *, const struct shader *, const uint64_t *, uint32_t); \
   void p##_enc_launch(const struct raw *, struct stream *, const struct program *, const struct launch *); void p##_enc_barrier(const struct raw *, struct stream *, uint32_t); \
   void p##_enc_end(const struct raw *, struct stream *); bool p##_enc_resources(const struct raw *, const struct program *, const struct launch *, struct drm_aurora_compute_program *); \
   struct barrier_words p##_enc_barrier_words(const struct raw *);
FAMILY(agx2) FAMILY(agx3)
#define PICK(call) (r->agx3 ? agx3_##call : agx2_##call)
struct launch launch_defaults(const struct raw *r, const uint32_t t[3], const uint32_t l[3]) { return PICK(launch_defaults(r, t, l)); }
struct program enc_program(struct raw *r, const struct shader *s, const uint64_t *u, uint32_t n) { return PICK(enc_program(r, s, u, n)); }
void enc_launch(const struct raw *r, struct stream *s, const struct program *p, const struct launch *l) { PICK(enc_launch(r, s, p, l)); }
void enc_barrier(const struct raw *r, struct stream *s, uint32_t w) { PICK(enc_barrier(r, s, w)); }
void enc_end(const struct raw *r, struct stream *s) { PICK(enc_end(r, s)); }
bool enc_resources(const struct raw *r, const struct program *p, const struct launch *l, struct drm_aurora_compute_program *o) { return PICK(enc_resources(r, p, l, o)); }
struct barrier_words enc_barrier_words(const struct raw *r) { return PICK(enc_barrier_words(r)); }
