/* Direct access to the GPU through the kernel: no Vulkan, no Mesa.
 * The caller supplies every byte the GPU reads (shader code, launch programs,
 * command streams, barriers). This file only maps memory, submits and times. */
#ifndef RAW_H
#define RAW_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "drm.h"
#include "uapi/aurora_drm.h"

#define RAW_PAGE 16384ull

struct raw_mem { void *cpu; uint64_t va, size; uint32_t handle; };
struct raw {
   int fd; struct drm_aurora_device_info info; bool agx3; double ns_per_tick;
   bool uncached_only;                 /* drm/asahi: the GPU's mappings are uncached, also where a cached one was asked for */
   bool indirect;                      /* can a launch read its workgroup counts from memory? Nobody has tried it on an M3 or M6 */
   uint32_t vm; const volatile struct drm_aurora_vm_status_page *status;
   uint64_t code_next, data_next;      /* bump allocators */
   uint64_t code_base;                 /* usc_exec_base; code VAs are inside its 4 GiB */
};
struct raw_queue { struct raw *r; uint32_t id, bytes, prod, syncobj; uint8_t *ring; const volatile struct drm_aurora_queue_progress *progress; };

enum raw_kind {
   RAW_DATA,      /* read/write, write-combined for the CPU */
   RAW_READBACK,  /* read/write, CPU-cached */
   RAW_CODE,      /* inside the code window */
};

/* One compute packet. Zero-initialise; stream and stream_end are required. */
struct raw_compute {
   uint64_t stream, stream_end;
   uint64_t prior_compute, prior_render;            /* see aurora_drm.h */
   uint32_t flags;                                  /* DRM_AURORA_COMPUTE_* */
   uint64_t sampler_heap; uint32_t sampler_count;
   const struct drm_aurora_compute_program *programs; uint32_t program_count; /* HAL300 and up, as enc_resources() gives them */
   uint64_t start_va, end_va;                       /* where the kernel/firmware stores the packet's times, 0 for none */
};

enum { RAW_REFUSED = 3 };                           /* exit code: nothing was run, because of the chip ("... is not done") or the kernel ("... nothing was run") */
void raw_refuse(const struct raw *r, const char *what);
enum { LOAD_MB = 1024 }; /* what the threads that keep the CPUs busy share, at most */
void raw_open(struct raw *r);                       /* finds the GPU; exits on failure and on chips we cannot encode for */
struct raw_mem raw_alloc(struct raw *r, uint64_t size, enum raw_kind kind);
/* The same, with the mapping a driver could choose: DRM_AURORA_VM_PROT_CACHED or 0, DRM_AURORA_GEM_WRITEBACK or 0. */
struct raw_mem raw_alloc_mapped(struct raw *r, uint64_t size, uint32_t extra_prot, uint32_t gem_flags);
/* As RAW_READBACK, but not private to our address space: what a driver does with memory that others may see. */
/* Do renders of this chip read a render context (enc_render_agx3.c)? A chip after the M5 has another command format, one before the M4 has no such thing, and the classic scheduling does without. */
static inline bool raw_render_context(const struct drm_aurora_device_info *i) { return i->hal_generation >= 200 && i->hal_generation < 300 && i->sched_tier != DRM_AURORA_TIER_CLASSIC; }
struct raw_mem raw_alloc_shared(struct raw *r, uint64_t size);
/* Gives a buffer back. Nothing may use it any more. Its addresses are not used again. */
void raw_free(struct raw *r, struct raw_mem *m);
/* Maps part of a buffer at one more address of the caller's choice. 0 or -errno. */
int raw_map_again(struct raw *r, const struct raw_mem *m, uint64_t offset, uint64_t size, uint64_t va);
void raw_queue_open(struct raw *r, struct raw_queue *q);
void raw_push(struct raw_queue *q, const struct raw_compute *c); /* adds a packet; nothing runs yet */
int raw_kick(struct raw_queue *q);                  /* rings the doorbell; 0 or -errno */
int raw_wait(struct raw_queue *q, double seconds);  /* waits for the last kick; 0 or -errno, also when the kernel gave the work up */
int raw_fence(const struct raw *r, uint32_t syncobj); /* how a kick that has ended did end: 0, or -errno. Work that a GPU recovery threw away leaves the address space alive; only its fence tells */
bool raw_ok(struct raw *r);                         /* false after a GPU fault or loss; always check */
double raw_now(void);
#endif
