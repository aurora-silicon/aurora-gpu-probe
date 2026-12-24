#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include "raw_litmus.h"

static int io(int fd, unsigned long req, void *arg) { int r; do r = ioctl(fd, req, arg); while (r && (errno == EINTR || errno == EAGAIN)); return r; }

struct raw_mem
raw_alias(struct raw *r, const struct raw_mem *m, uint32_t extra_prot)
{
   struct raw_mem a = *m; a.va = r->data_next; r->data_next += a.size + RAW_PAGE;
   struct drm_aurora_vm_bind_op op = {.op = DRM_AURORA_VM_BIND_OP_MAP, .prot = DRM_AURORA_VM_PROT_READ | DRM_AURORA_VM_PROT_WRITE | extra_prot, .handle = m->handle, .va = a.va, .size = a.size};
   struct drm_aurora_vm_bind b = {.vm_id = r->vm, .num_ops = 1, .op_stride = sizeof(op), .ops_ptr = (uintptr_t)&op};
   if (io(r->fd, DRM_IOCTL_AURORA_VM_BIND, &b)) { fprintf(stderr, "VM_BIND: %s\n", strerror(errno)); exit(1); }
   return a;
}

int
raw_kick_after(struct raw_queue *q, const struct raw_queue *other)
{
   if (!other) return raw_kick(q);
   struct drm_syncobj_array a = {.handles = (uintptr_t)&q->syncobj, .count_handles = 1}; io(q->r->fd, DRM_IOCTL_SYNCOBJ_RESET, &a);
   struct drm_aurora_sync s[2] = {{.sync_type = DRM_AURORA_SYNC_SYNCOBJ, .handle = other->syncobj}, {.sync_type = DRM_AURORA_SYNC_SYNCOBJ, .handle = q->syncobj}}; /* waits come first */
   __atomic_thread_fence(__ATOMIC_SEQ_CST);
   struct drm_aurora_kick k = {.queue_id = q->id, .prod_bytes = q->prod, .in_sync_count = 1, .out_sync_count = 1, .syncs_ptr = (uintptr_t)s};
   if (io(q->r->fd, DRM_IOCTL_AURORA_KICK, &k)) { const int e = -errno; q->prod = q->progress->ring_cons; return e; }
   return 0;
}
