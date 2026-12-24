#include <errno.h>
#include <fcntl.h>
#include <linux/sync_file.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include "raw.h"

/* The kernel interface these programs were read against: driver "aurora-agx", version 3.3. The version rises when a meaning changes (3.3
 * gave feature bits a new place), so any other one is refused. After reading what a new version changes, raise the number here. */
enum { UAPI_MAJOR = 3, UAPI_MINOR = 3 };

#define DIE(...) do { fprintf(stderr, __VA_ARGS__); fprintf(stderr, ": %s\n", strerror(errno)); exit(1); } while (0)
double raw_now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static int io(int fd, unsigned long req, void *arg) { int r; do r = ioctl(fd, req, arg); while (r && (errno == EINTR || errno == EAGAIN)); return r; }

void
raw_refuse(const struct raw *r, const char *what) { fprintf(stderr, "G%u%c, HAL%u: %s is not supported, so it was not run\n", r->info.gpu_generation, r->info.gpu_variant, r->info.hal_generation, what); exit(RAW_REFUSED); }

/* The render node of the GPU. A Mac can have others, of a display adapter for example, in any order. */
static int
gpu_node(void)
{
   int denied = 0; char name[16], other[16] = "";
   for (int i = 128; i < 192; i++) {
      char path[32]; snprintf(path, sizeof(path), "/dev/dri/renderD%d", i); const int fd = open(path, O_RDWR | O_CLOEXEC); if (fd < 0) { denied += errno == EACCES; continue; }
      memset(name, 0, sizeof(name)); struct drm_version v = {.name = name, .name_len = sizeof(name) - 1};
      if (!io(fd, DRM_IOCTL_VERSION, &v) && !strcmp(name, "aurora-agx")) {
         if (v.version_major == UAPI_MAJOR && v.version_minor == UAPI_MINOR) return fd;
         fprintf(stderr, "the kernel's aurora GPU driver has interface %d.%d, these programs know only %d.%d: nothing was run\n", v.version_major, v.version_minor, UAPI_MAJOR, UAPI_MINOR); exit(RAW_REFUSED);
      }
      if (*name) memcpy(other, name, sizeof(other));
      close(fd);
   }
   if (denied) fprintf(stderr, "no permission to open the GPU's render node: nothing was run\n"); else fprintf(stderr, "no render node of the aurora GPU driver (drm/aurora)%s%s: nothing was run\n", *other ? ", only of " : "", other);
   exit(denied ? 1 : RAW_REFUSED);
}

/* Chips whose compute launches the encoders do not know, or that need something of a shader that ours do not have. A new chip gets
 * nothing until somebody has read what it needs: hence a list of what is known, not of what is not. */
static void
check_chip(const struct raw *r)
{
   const struct drm_aurora_device_info *i = &r->info; const uint32_t g = i->gpu_generation, hal = i->hal_generation;
   if (!i->num_cores_total || !i->num_clusters_total || !i->timestamp_freq_hz) raw_refuse(r, "a GPU without cores, clusters or a clock");
   const bool known = hal == 100 ? g >= 13 && g <= 15 : hal == 200 ? g == 16 || g == 17 : hal == 300 ? g == 17 : hal == 400 && g == 18;
   if (!known || !i->gpu_variant || !strchr(g == 17 ? "GSCDP" : "GSCD", i->gpu_variant)) raw_refuse(r, "this generation with this command format");
   if (i->sched_tier < DRM_AURORA_TIER_CLASSIC || i->sched_tier > DRM_AURORA_TIER_SKSM_HAL300) raw_refuse(r, "this kind of firmware scheduler");
   if (hal == 400 && !(i->feat_compat & DRM_AURORA_FEAT_G18_COMPUTE_RESOURCES)) raw_refuse(r, "an M6 whose kernel does not take the sizes of a program");
   if (g != 15) return;
   /* M3. Mesa puts waiting instructions in all shaders of the smallest one. The others take the M4's launch when their firmware says so. */
   if (i->gpu_variant == 'G') raw_refuse(r, "the extra waiting that this chip needs in shaders");
   if (i->num_dies > 1) raw_refuse(r, "an M3 with two dies");
   if (!(i->feat_compat & DRM_AURORA_FEAT_COMPUTE_TI_SPILL_LAUNCH)) raw_refuse(r, "the launch format of this older firmware");
}

void
raw_open(struct raw *r)
{
   memset(r, 0, sizeof(*r)); r->fd = gpu_node();
   r->info.size = sizeof(r->info);
   if (io(r->fd, DRM_IOCTL_AURORA_GET_INFO, &r->info)) { fprintf(stderr, "the kernel does not answer this program's question about the GPU (%s), another interface: nothing was run\n", strerror(errno)); exit(RAW_REFUSED); }
   check_chip(r); r->agx3 = r->info.gpu_generation >= 15; r->ns_per_tick = 1e9 / r->info.timestamp_freq_hz;
   r->indirect = r->info.gpu_generation != 15 && r->info.hal_generation < 400;
   struct drm_aurora_vm_create v = {0};
   if (io(r->fd, DRM_IOCTL_AURORA_VM_CREATE, &v)) DIE("VM_CREATE");
   r->vm = v.vm_id; r->status = mmap(NULL, RAW_PAGE, PROT_READ, MAP_SHARED, r->fd, v.status_mmap_offset);
   if (r->status == MAP_FAILED) DIE("map status page");
   /* From M3 on, code only runs when its address has bit 40 set (found by experiment, agx_device.c). */
   r->code_base = r->agx3 ? 1ull << 40 : 0x1100000000ull;
   r->code_next = r->code_base + RAW_PAGE;
   r->data_next = r->agx3 ? 0x4000000000ull : 0x1300000000ull;
}

/* Addresses the kernel keeps for itself on some chips from the M4 on (vm.rs, va_overlaps_reserved): beside the render context, its own half,
 * and in the middle of our code window. Skipped everywhere; there is room. */
static uint64_t
past_holes(uint64_t at, uint64_t size)
{
   static const uint64_t hole[][2] = {{0x1002000000, 0x1080000000}, {0x1104000000, 0x1300000000}, {0x7000000000, 0x9000000000}, {0x10002000000, 0x10002400000}};
   for (int i = 0; i < 4; i++) if (at < hole[i][1] && at + size > hole[i][0]) at = hole[i][1];
   return at;
}

static struct raw_mem
alloc(struct raw *r, uint64_t size, bool code, uint32_t gem_flags, uint32_t prot)
{
   size = (size + RAW_PAGE - 1) & ~(RAW_PAGE - 1);
   uint64_t *next = code ? &r->code_next : &r->data_next; if (r->agx3) *next = past_holes(*next, size);
   struct raw_mem m = {.va = *next, .size = size}; *next += size + RAW_PAGE; /* unmapped guard page */
   struct drm_aurora_gem_create g = {.size = size, .vm_id = r->vm, .bind_va = m.va,
      .flags = DRM_AURORA_GEM_BIND_ON_CREATE | gem_flags,
      .bind_prot = DRM_AURORA_VM_PROT_READ | prot};
   if (io(r->fd, DRM_IOCTL_AURORA_GEM_CREATE, &g)) DIE("GEM_CREATE %llu bytes at %llx", (unsigned long long)size, (unsigned long long)m.va);
   m.handle = g.handle; struct drm_aurora_gem_mmap_offset o = {.handle = g.handle};
   if (io(r->fd, DRM_IOCTL_AURORA_GEM_MMAP_OFFSET, &o)) DIE("GEM_MMAP_OFFSET");
   m.cpu = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, r->fd, o.offset);
   if (m.cpu == MAP_FAILED) DIE("map buffer");
   memset(m.cpu, 0, size); return m;
}

struct raw_mem
raw_alloc(struct raw *r, uint64_t size, enum raw_kind kind)
{
   return alloc(r, size, kind == RAW_CODE, DRM_AURORA_GEM_VM_PRIVATE | (kind == RAW_READBACK ? DRM_AURORA_GEM_WRITEBACK : 0), kind == RAW_CODE ? 0 : DRM_AURORA_VM_PROT_WRITE);
}
struct raw_mem raw_alloc_mapped(struct raw *r, uint64_t size, uint32_t extra_prot, uint32_t gem_flags) { return alloc(r, size, false, DRM_AURORA_GEM_VM_PRIVATE | gem_flags, DRM_AURORA_VM_PROT_WRITE | extra_prot); }
struct raw_mem raw_alloc_shared(struct raw *r, uint64_t size) { return alloc(r, size, false, DRM_AURORA_GEM_WRITEBACK, DRM_AURORA_VM_PROT_WRITE); }

void
raw_free(struct raw *r, struct raw_mem *m)
{
   struct drm_aurora_vm_bind_op op = {.op = DRM_AURORA_VM_BIND_OP_UNMAP, .va = m->va, .size = m->size}; struct drm_aurora_vm_bind b = {.vm_id = r->vm, .num_ops = 1, .op_stride = sizeof(op), .ops_ptr = (uintptr_t)&op};
   if (io(r->fd, DRM_IOCTL_AURORA_VM_BIND, &b)) DIE("unmap %llu bytes at %llx", (unsigned long long)m->size, (unsigned long long)m->va);
   struct drm_gem_close c = {.handle = m->handle}; munmap(m->cpu, m->size); if (io(r->fd, DRM_IOCTL_GEM_CLOSE, &c)) DIE("GEM_CLOSE"); *m = (struct raw_mem){0};
}

int
raw_map_again(struct raw *r, const struct raw_mem *m, uint64_t offset, uint64_t size, uint64_t va)
{
   struct drm_aurora_vm_bind_op op = {.op = DRM_AURORA_VM_BIND_OP_MAP, .prot = DRM_AURORA_VM_PROT_READ | DRM_AURORA_VM_PROT_WRITE, .handle = m->handle, .bo_offset = offset, .va = va, .size = size};
   struct drm_aurora_vm_bind b = {.vm_id = r->vm, .num_ops = 1, .op_stride = sizeof(op), .ops_ptr = (uintptr_t)&op};
   return io(r->fd, DRM_IOCTL_AURORA_VM_BIND, &b) ? -errno : 0;
}

void
raw_queue_open(struct raw *r, struct raw_queue *q)
{
   memset(q, 0, sizeof(*q)); q->r = r;
   struct drm_aurora_queue_create c = {.vm_id = r->vm, .priority = DRM_AURORA_PRIORITY_MEDIUM, .usc_exec_base = r->code_base};
   if (io(r->fd, DRM_IOCTL_AURORA_QUEUE_CREATE, &c)) DIE("QUEUE_CREATE");
   q->id = c.queue_id; q->bytes = c.ring_bytes;
   q->ring = mmap(NULL, c.ring_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, r->fd, c.ring_mmap_offset);
   q->progress = mmap(NULL, RAW_PAGE, PROT_READ, MAP_SHARED, r->fd, c.progress_mmap_offset);
   if (q->ring == MAP_FAILED || q->progress == MAP_FAILED) DIE("map queue");
   struct drm_syncobj_create s = {0}; if (io(r->fd, DRM_IOCTL_SYNCOBJ_CREATE, &s)) DIE("SYNCOBJ_CREATE");
   q->syncobj = s.handle;
}

/* The M6 wants one record for the whole packet: the most of everything that any of its programs needs. */
static struct drm_aurora_g18_compute_resources
needs_g18(const struct drm_aurora_compute_program *p, uint32_t count)
{
   struct drm_aurora_g18_compute_resources n = {.version = 2, .flags = 1, .local_size = {1, 1, 1}};
#define MOST(to, x) do { if (n.to < (x)) n.to = (x); } while (0)
   for (uint32_t i = 0; i < count; i++) { MOST(registers_16, p[i].pad); MOST(local_bytes, p[i].threadgroup_bytes); MOST(local_size[0], p[i].threads); }
#undef MOST
   return n;
}

void
raw_push(struct raw_queue *q, const struct raw_compute *c)
{
   uint8_t pkt[DRM_AURORA_MAX_PKT_BYTES] = {0}; uint32_t n = 0;
#define PUT(x, len) do { memcpy(pkt + n, x, len); n += len; } while (0)
   struct drm_aurora_pkt_hdr h = {.type = DRM_AURORA_PKT_COMPUTE}; PUT(&h, sizeof(h));
   struct drm_aurora_pkt_compute b = {.prior_render = c->prior_render, .prior_compute = c->prior_compute, .cdm_ctrl_stream_base = c->stream,
      .cdm_ctrl_stream_end = c->stream_end, .compute_flags = c->flags, .sampler_heap = c->sampler_heap, .sampler_count = c->sampler_count};
   PUT(&b, sizeof(b));
   if (c->start_va || c->end_va) {
      struct drm_aurora_sub_timestamps t = {.compute_start_va = c->start_va, .compute_end_va = c->end_va};
      struct drm_aurora_sub_hdr s = {DRM_AURORA_SUB_TIMESTAMPS, 1, sizeof(s) + sizeof(t)}; PUT(&s, sizeof(s)); PUT(&t, sizeof(t));
   }
   if (c->program_count && q->r->info.hal_generation >= 400) {
      const struct drm_aurora_g18_compute_resources g = needs_g18(c->programs, c->program_count);
      struct drm_aurora_sub_hdr s = {DRM_AURORA_SUB_G18_COMPUTE_RESOURCES, 1, sizeof(s) + sizeof(g)}; PUT(&s, sizeof(s)); PUT(&g, sizeof(g));
   } else if (c->program_count) {
      const uint32_t len = c->program_count * sizeof(*c->programs);
      struct drm_aurora_sub_hdr s = {DRM_AURORA_SUB_RESOURCES, c->program_count, sizeof(s) + len};
      if (n + s.size_bytes > sizeof(pkt)) { fprintf(stderr, "packet too large\n"); exit(1); }
      PUT(&s, sizeof(s)); PUT(c->programs, len);
   }
#undef PUT
   memcpy(pkt + offsetof(struct drm_aurora_pkt_hdr, size_bytes), &n, 4);
   if (q->prod + n - __atomic_load_n(&q->progress->ring_cons, __ATOMIC_ACQUIRE) > q->bytes) { fprintf(stderr, "ring full\n"); exit(1); }
   for (uint32_t i = 0; i < n; i++) q->ring[(q->prod + i) & (q->bytes - 1)] = pkt[i];
   q->prod += n;
}

int
raw_kick(struct raw_queue *q)
{
   struct drm_syncobj_array a = {.handles = (uintptr_t)&q->syncobj, .count_handles = 1}; io(q->r->fd, DRM_IOCTL_SYNCOBJ_RESET, &a);
   struct drm_aurora_sync s = {.sync_type = DRM_AURORA_SYNC_SYNCOBJ, .handle = q->syncobj};
   __atomic_thread_fence(__ATOMIC_SEQ_CST);
   struct drm_aurora_kick k = {.queue_id = q->id, .prod_bytes = q->prod, .out_sync_count = 1, .syncs_ptr = (uintptr_t)&s};
   if (io(q->r->fd, DRM_IOCTL_AURORA_KICK, &k)) { const int e = -errno; q->prod = q->progress->ring_cons; return e; }
   return 0;
}

int
raw_fence(const struct raw *r, uint32_t syncobj)
{
   struct drm_syncobj_handle h = {.handle = syncobj, .flags = DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE, .fd = -1}; struct sync_file_info f = {0};
   if (io(r->fd, DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &h)) return -errno;
   const int e = io(h.fd, SYNC_IOC_FILE_INFO, &f) ? -errno : f.status == 1 ? 0 : f.status < 0 ? f.status : -EIO; close(h.fd); return e;
}

int
raw_wait(struct raw_queue *q, double seconds)
{
   struct drm_syncobj_wait w = {.handles = (uintptr_t)&q->syncobj, .count_handles = 1, .timeout_nsec = (int64_t)((raw_now() + seconds) * 1e9)};
   return io(q->r->fd, DRM_IOCTL_SYNCOBJ_WAIT, &w) ? -errno : raw_fence(q->r, q->syncobj);
}
bool raw_ok(struct raw *r) { return r->status->status == DRM_AURORA_VM_STATUS_OK && r->status->error == 0; }
