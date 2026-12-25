/* A kernel made of paper. Linked beside raw.c it answers open() and ioctl() itself, for the GPU named in RAW_DRY, so any program of this
 * folder runs on any machine up to the point where a GPU would start: nothing runs, every wait succeeds and memory keeps what the program
 * wrote. It checks each packet by the kernel's rules (ring.rs, hal400.rs). With RAW_DRY_DUMP=<folder> the first kick writes its packets
 * and all memory there, in the form Mesa's fake GPU uses (compare.py compares the two). RAW_DRY_LOST=<errno>: every kick ends with that
 * error. RAW_DRY_BLIND=<0 to 2>: work lasts until somebody waits for it, and a queue whose number has this remainder by 3 waits for any other that is
 * busy when it is kicked, as on an M1 (../../kernel/SETUP.md, "Queues at once"). RAW_DRY_KIT: a compute packet without a launch is refused, too.
 * RAW_DRY_RELEASE: the kernel's name for itself. RAW_DRY_JUDGE: raw_cases looks at the results, of which there are none. The chips are from the kernel's chip.rs. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/sync_file.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/utsname.h>
#include <unistd.h>
#include "raw.h"

#define DRY(...) do { fprintf(stderr, "raw_dry: " __VA_ARGS__); fputc('\n', stderr); exit(4); } while (0)
enum { NO_LAUNCH = 24 /* bytes: a stream of a few barriers and its end; one launch takes more */, CLASSIC = DRM_AURORA_TIER_CLASSIC, NEW2 = DRM_AURORA_TIER_SKSM_HAL200, NEW3 = DRM_AURORA_TIER_SKSM_HAL300, RING = 65536 };
/* Of the kernel's answer only the features that our programs look at, and of those the ones that differ between chips. A list of the memory
 * that a render's tile stores may write is taken by all but the M4 Pro, the M4 Max and the A18 Pro with older firmware; of these only the A18
 * Pro takes one with compute. */
#define LIST DRM_AURORA_FEAT_RENDER_ATTACHMENTS
#define SPILL DRM_AURORA_FEAT_COMPUTE_TI_SPILL_LAUNCH
#define SIZES (LIST | DRM_AURORA_FEAT_COMPUTE_RESOURCES | DRM_AURORA_FEAT_RENDER_RESOURCES | DRM_AURORA_FEAT_RENDER_RESOURCES_V2)
#define EARLY DRM_AURORA_FEAT_COMPUTE_VISIBLE_COMPLETION /* boards with firmware_cross_waits: not the M5 Ultra */
#define PAIRS DRM_AURORA_FEAT_EXACT_RENDER_PRIOR /* two passes of a queue at a time */
#define M6 (LIST | DRM_AURORA_FEAT_G18_COMPUTE_RESOURCES | DRM_AURORA_FEAT_G18_GRAPHICS_SCRATCH)
enum { K32 = 32768, K48 = 49152, K64 = 65536, K128 = 131072 };
static const struct chip { const char *name; uint32_t gen; char variant; uint32_t hal, tier, dies, clusters, cores, tile; uint64_t feat; } chips[] = {
   {"g13g", 13, 'G', 100, CLASSIC, 1, 1, 8, K32, LIST}, {"g13s", 13, 'S', 100, CLASSIC, 1, 2, 8, K32, LIST}, {"g13c", 13, 'C', 100, CLASSIC, 1, 4, 8, K32, LIST}, {"g13d", 13, 'D', 100, CLASSIC, 2, 8, 8, K32, LIST},
   {"g14g", 14, 'G', 100, CLASSIC, 1, 1, 10, K32, LIST}, {"g14s", 14, 'S', 100, CLASSIC, 1, 2, 10, K32, LIST}, {"g14c", 14, 'C', 100, CLASSIC, 1, 4, 10, K32, LIST}, {"g14d", 14, 'D', 100, CLASSIC, 2, 8, 10, K32, LIST},
   {"g15g", 15, 'G', 100, CLASSIC, 1, 1, 10, K32, LIST | SPILL}, {"g15g-8c", 15, 'G', 100, CLASSIC, 1, 1, 8, K32, LIST | SPILL}, {"g15g-old", 15, 'G', 100, CLASSIC, 1, 1, 10, K32, LIST},
   {"g15s", 15, 'S', 100, CLASSIC, 1, 2, 10, K48, LIST | SPILL}, {"g15s-old", 15, 'S', 100, CLASSIC, 1, 2, 10, K48, LIST},
   {"g15c", 15, 'C', 100, CLASSIC, 1, 4, 10, K32, LIST | SPILL}, {"g15d", 15, 'D', 100, CLASSIC, 2, 8, 10, K32, LIST | SPILL},
   {"g16g", 16, 'G', 200, CLASSIC, 1, 1, 10, K48, LIST}, {"g16s", 16, 'S', 200, NEW2, 1, 2, 10, K48, 0}, {"g16c", 16, 'C', 200, NEW2, 1, 4, 10, K48, 0},
   {"g17p", 17, 'P', 200, NEW2, 1, 1, 6, K48, DRM_AURORA_FEAT_COMPUTE_ATTACHMENTS}, {"g17p-5c", 17, 'P', 200, NEW2, 1, 1, 5, K48, DRM_AURORA_FEAT_COMPUTE_ATTACHMENTS}, {"g17p-new", 17, 'P', 200, NEW3, 1, 1, 6, K48, SIZES | EARLY},
   {"g17g", 17, 'G', 300, NEW3, 1, 1, 10, K64, SIZES | EARLY}, {"g17s", 17, 'S', 300, NEW3, 1, 2, 10, K64, SIZES | EARLY}, {"g17c", 17, 'C', 300, NEW3, 1, 4, 10, K64, SIZES | EARLY | PAIRS}, {"g17d", 17, 'D', 300, NEW3, 2, 8, 10, K64, SIZES | PAIRS},
   {"g18g", 18, 'G', 400, NEW3, 1, 2, 6, K128, M6 | EARLY}, {"g18g-old", 18, 'G', 400, NEW3, 1, 2, 6, K128, LIST}, {"g19g", 19, 'G', 500, NEW3, 1, 2, 6, K128, ~0ull},
};
static const struct chip *chip; static int fake = -1; static uint64_t used = RAW_PAGE; /* the memory file: page 0 is the status page */
static struct bo { uint64_t at, size; uint32_t flags; } bos[65536]; static uint32_t bo_count;
static struct map { uint64_t va, size, at; uint32_t bo, prot; } maps[65536]; static uint32_t map_count;
static struct queue { uint64_t ring, progress; uint32_t cons, sync /* of the last kick */, behind; bool busy; } queues[64]; static uint32_t queue_count, sync_count;

static uint64_t take(uint64_t size) { const uint64_t at = used; used += (size + RAW_PAGE - 1) & ~(RAW_PAGE - 1); if (ftruncate(fake, used)) DRY("no memory"); return at; }
static void get(uint64_t at, void *to, uint64_t n) { if (pread(fake, to, n, at) != (ssize_t)n) DRY("read"); }
/* vm.rs, validate_va() and va_overlaps_reserved(). The end is the smaller of the two the kernel knows for chips before the M3. */
#define VM_END (chip->gen < 15 ? 0x6fffff8000ull : 0x2fffff80000ull)
static bool
taken(uint64_t va, uint64_t size)
{
   const bool m5 = chip->tier == NEW3; const struct { uint64_t from, to; bool here; } r[] = {{0x7000000000, 0x7100000000, true}, {0x1002000000, 0x1080000000, chip->tier != CLASSIC},
      {0x1080000000, 0x1100000000, m5 && chip->hal >= 300}, {0x1104000000, 0x1184000000, m5}, {0x1200000000, 0x1300000000, m5}, {0x8000000000, 0x9000000000, m5}};
   bool bad = !size || (va | size) % RAW_PAGE || va < 0x4000 || va + size > VM_END;
   for (int i = 0; i < 6; i++) bad |= r[i].here && va < r[i].to && va + size > r[i].from;
   return bad;
}
static int refuse(int e, const char *why) { fprintf(stderr, "raw_dry: the kernel would refuse this: %s\n", why); errno = e; return -1; }

int
open(const char *path, int flags, ...)
{
   va_list a; va_start(a, flags); const int mode = flags & (O_CREAT | O_TMPFILE) ? va_arg(a, int) : 0; va_end(a);
   if (strncmp(path, "/dev/dri/", 9)) return syscall(SYS_openat, AT_FDCWD, path, flags, mode);
   if (strcmp(path, "/dev/dri/renderD128")) { errno = ENOENT; return -1; } /* never the GPU of the machine we are on */
   const char *name = getenv("RAW_DRY"); if (!name) DRY("set RAW_DRY to a chip: g13g g13s ... g18g");
   if (!strcmp(name, "none")) { errno = ENOENT; return -1; }
   if (!strcmp(name, "denied")) { errno = EACCES; return -1; }
   for (uint32_t i = 0; i < sizeof(chips) / sizeof(*chips); i++) if (!strcmp(name, chips[i].name)) chip = &chips[i];
   if (!chip) DRY("no chip %s", name);
   if (fake >= 0) DRY("opened twice");
   fake = syscall(SYS_memfd_create, "raw_dry", 0); if (fake < 0 || ftruncate(fake, used)) DRY("no memory");
   const struct drm_aurora_vm_status_page ok = {.status = DRM_AURORA_VM_STATUS_OK}; if (pwrite(fake, &ok, sizeof(ok), 0) != sizeof(ok)) DRY("write"); return fake;
}

static int
version(struct drm_version *v)
{
   const char *name = getenv("RAW_DRY_DRIVER"), *n = getenv("RAW_DRY_VERSION"); if (!name) name = "aurora-agx";
   if (sscanf(n ? n : "3.3", "%d.%d", &v->version_major, &v->version_minor) != 2) DRY("RAW_DRY_VERSION is not x.y");
   const size_t len = strlen(name); memcpy(v->name, name, len < v->name_len ? len : v->name_len); v->name_len = len; return 0;
}

static int
info(struct drm_aurora_device_info *i)
{
   if (getenv("RAW_DRY_LARGER_INFO")) { errno = EINVAL; return -1; } /* what a kernel whose structure has grown says */
   *i = (struct drm_aurora_device_info){.size = sizeof(*i), .gpu_generation = chip->gen, .gpu_variant = chip->variant, .hal_generation = chip->hal, .sched_tier = chip->tier, .num_dies = chip->dies, .num_clusters_total = chip->clusters,
      .num_cores_per_cluster = chip->cores, .num_cores_total = chip->clusters * chip->cores, .vm_page_size = RAW_PAGE, .max_tile_buffer_bytes = chip->tile, .vm_start = 0x4000, .vm_end = VM_END, .timestamp_freq_hz = 1000000000,
      .feat_compat = chip->feat | DRM_AURORA_FEAT_COMPUTE_NO_QUERY_ACCESS | DRM_AURORA_FEAT_VM_STATUS_ERROR | DRM_AURORA_FEAT_COMPUTE_RENDER_PRIOR};
   for (uint32_t c = 0; c < chip->clusters; c++) i->core_masks[c] = (1ull << chip->cores) - 1;
   return 0;
}

static int
g18(const struct drm_aurora_g18_compute_resources *g) /* hal400.rs, ComputeDemand::from_uapi, for programs without a constant part */
{
   const uint64_t threads = (uint64_t)g->local_size[0] * g->local_size[1] * g->local_size[2];
   if (g->version != 2 || g->flags != 1 || g->reserved || !g->registers_16 || g->registers_16 > 256 || g->staging_16 > 0xffff || g->imageblock_stride || g->constant_registers_16 || g->constant_scratch_bytes || g->constant_staging_16 ||
       !threads || threads > 1024 || g->local_bytes + g->variable_shared_bytes > 32768) return refuse(EINVAL, "sizes of the program");
   return 0;
}

/* Not a rule of the kernel, which does not look: on the M6 every launch must have the strong barrier behind it (NOTES-agx3.md). */
static void
check_stream_m6(uint64_t va, uint64_t end)
{
   for (bool open = false; va < end;) {
      uint32_t w = 0; for (uint32_t i = 0; i < map_count; i++) if (va >= maps[i].va && va + 4 <= maps[i].va + maps[i].size) get(maps[i].at + va - maps[i].va, &w, 4);
      if (w >> 29 == 3) { if ((w & ~0x1cu) != 0x60001560) DRY("barrier %x on the M6", w); open = false; va += 4; }
      else if (open) DRY("a launch without a barrier on the M6");
      else if (w >> 29 == 2) return;
      else if (w >> 27) DRY("word %x on the M6", w);
      else { open = true; va += 40; }
   }
   DRY("a stream without an end");
}

/* ring.rs, RenderLimits::of() and check(). The M3 and M4 may mark a mesh, the M1 and M2 a vertex shader that spills; we do neither. */
static uint32_t compute_flags(void)
{
   if (chip->tier != NEW3) return DRM_AURORA_COMPUTE_NO_QUERY_ACCESS | (chip->gen >= 15 ? DRM_AURORA_COMPUTE_AS_BUILD : 0);
   return DRM_AURORA_COMPUTE_NO_QUERY_ACCESS | DRM_AURORA_COMPUTE_USES_MATRIX | DRM_AURORA_COMPUTE_VISIBLE_COMPLETION | (chip->feat & EARLY ? 7 * DRM_AURORA_COMPUTE_COST_AUTO : 0);
}

static int
render(const struct drm_aurora_pkt_render *c)
{
   const uint32_t flags = DRM_AURORA_RENDER_PROCESS_EMPTY_TILES | DRM_AURORA_RENDER_DBIAS_IS_INT | DRM_AURORA_RENDER_FEW_PRIMITIVES | (chip->tier == NEW3 ? DRM_AURORA_RENDER_SHADER_WRITES | DRM_AURORA_RENDER_WHOLE_ATTACHMENTS : 0);
   const uint32_t w = c->utile_width_px, h = c->utile_height_px, n = c->samples, most = n > 1 && chip->tile > 98304 ? 98304 : chip->tile; const uint64_t before = chip->feat & PAIRS ? UINT32_MAX : 1;
   if (!c->width_px || !c->height_px || c->width_px > 16384 || c->height_px > 16384 || !c->layers || c->layers > 2048) return refuse(EINVAL, "size of the target");
   if (c->render_flags & ~flags) return refuse(EINVAL, "render flags");
   if (c->ta_prior_compute > UINT32_MAX || c->frag_prior_compute > UINT32_MAX || c->ta_prior_render > before || c->frag_prior_render > before) return refuse(EINVAL, "render waits");
   if (c->sampler_count > 0x10000 || c->pad_sampler || c->bg.pad || c->eot.pad || c->partial_bg.pad || c->partial_eot.pad) return refuse(EINVAL, "render packet");
   if ((n != 1 && n != 2 && n != 4 && (n != 8 || chip->hal < 300)) || !((w == 16 && h == 16) || (w == 32 && (h == 16 || h == 32))) || (uint64_t)c->sample_size_bytes * w * h * n > most) return refuse(EINVAL, "tile");
   if (!c->vdm_ctrl_stream_base || c->vdm_ctrl_stream_base & 3 || !c->isp_scissor_base || c->isp_scissor_base & (chip->tier == CLASSIC ? 3 : 7)) return refuse(EINVAL, "render addresses");
   if (chip->tier == CLASSIC && (c->ppp_ctrl & ~0x203u || c->isp_zls_pixels >> 30)) return refuse(EINVAL, "ppp_ctrl or depth size");
   if (c->zls_ctrl) return refuse(EINVAL, "depth, which this file does not check"); /* we never use any */
   return 0;
}

static int
packet(const uint8_t *p, uint32_t size)
{
   struct drm_aurora_pkt_hdr h; memcpy(&h, p, sizeof(h)); uint32_t at = sizeof(h); bool programs = false, listed = false;
   printf("PACKET "); for (uint32_t i = 0; i < size; i++) printf("%02x", p[i]);
   putchar('\n');
   if (h.flags) return refuse(EINVAL, "packet flags");
   if (h.type == DRM_AURORA_PKT_COMPUTE) {
      struct drm_aurora_pkt_compute c; memcpy(&c, p + at, sizeof(c)); at += sizeof(c); const uint32_t cost = c.compute_flags & (7 * DRM_AURORA_COMPUTE_COST_AUTO);
      if (!c.cdm_ctrl_stream_base || c.cdm_ctrl_stream_base & 3 || c.cdm_ctrl_stream_end & 3 || c.cdm_ctrl_stream_end <= c.cdm_ctrl_stream_base) return refuse(EINVAL, "stream range");
      if (cost & (cost - 1) || (!cost && c.prior_compute > 1) || c.pad || c.pad1 || c.sampler_count > 0x10000 || c.compute_flags & ~compute_flags()) return refuse(EINVAL, "compute packet");
      if (getenv("RAW_DRY_KIT") && c.cdm_ctrl_stream_end - c.cdm_ctrl_stream_base < NO_LAUNCH) return refuse(EINVAL, "a packet with only a barrier, which never ends on some chips"); /* not the kernel's rule but ours, for Macs of other people */
      if (chip->hal == 400) check_stream_m6(c.cdm_ctrl_stream_base, c.cdm_ctrl_stream_end);
   } else if (h.type == DRM_AURORA_PKT_RENDER) {
      struct drm_aurora_pkt_render c; memcpy(&c, p + at, sizeof(c)); at += sizeof(c); if (render(&c)) return -1;
   } else return refuse(EINVAL, "packet type");
   while (at < size) {
      struct drm_aurora_sub_hdr s; if (size - at < sizeof(s)) return refuse(EINVAL, "sub-block");
      memcpy(&s, p + at, sizeof(s)); const uint8_t *body = p + at + sizeof(s); const uint32_t len = s.size_bytes - sizeof(s); if (s.size_bytes < sizeof(s) || s.size_bytes & 7 || s.size_bytes > size - at) return refuse(EINVAL, "sub-block size");
      const bool compute = h.type == DRM_AURORA_PKT_COMPUTE; at += s.size_bytes;
      switch (s.type) {
      case DRM_AURORA_SUB_TIMESTAMPS: if (s.count > 1 || len != sizeof(struct drm_aurora_sub_timestamps)) return refuse(EINVAL, "times"); break;
      case DRM_AURORA_SUB_RESOURCES:
         if (!compute || !(chip->feat & DRM_AURORA_FEAT_COMPUTE_RESOURCES)) return refuse(EOPNOTSUPP, "program list");
         if (programs || !s.count || len != s.count * sizeof(struct drm_aurora_compute_program)) return refuse(EINVAL, "program list");
         for (uint32_t i = 0; i < s.count; i++) { struct drm_aurora_compute_program c; memcpy(&c, body + i * sizeof(c), sizeof(c)); if (c.flags || c.pad || c.threads > 1024 || c.threadgroup_bytes > 32768) return refuse(EINVAL, "program list entry"); }
         programs = true; break;
      case DRM_AURORA_SUB_RENDER_PROGRAMS_V2: if (compute || !(chip->feat & DRM_AURORA_FEAT_RENDER_RESOURCES_V2)) return refuse(EOPNOTSUPP, "render program list");
         if (programs || !s.count || len != s.count * sizeof(struct drm_aurora_render_program_v2)) return refuse(EINVAL, "render program list");
         programs = true; break;
      case DRM_AURORA_SUB_ATTACHMENTS: if (!(chip->feat & (compute ? DRM_AURORA_FEAT_COMPUTE_ATTACHMENTS : LIST))) return refuse(EOPNOTSUPP, "attachments");
         if (listed || !s.count || s.count > DRM_AURORA_MAX_ATTACHMENTS || len != s.count * sizeof(struct drm_aurora_attachment)) return refuse(EINVAL, "number of attachments");
         for (uint32_t i = 0; i < s.count; i++) { struct drm_aurora_attachment c; memcpy(&c, body + i * sizeof(c), sizeof(c)); const uint64_t end = c.pointer + c.size;
            if (c.pad || c.flags || !c.size || end < c.pointer || (compute && (end + 0x7f) / 0x80 >= 1ull << 41)) return refuse(EINVAL, "attachment"); }
         listed = true; break;
      case DRM_AURORA_SUB_G18_COMPUTE_RESOURCES: { struct drm_aurora_g18_compute_resources g;
         if (!compute || !(chip->feat & DRM_AURORA_FEAT_G18_COMPUTE_RESOURCES)) return refuse(EOPNOTSUPP, "M6 program sizes");
         if (programs || s.count != 1 || len != sizeof(g)) return refuse(EINVAL, "M6 program sizes");
         memcpy(&g, body, sizeof(g)); if (g18(&g)) return -1;
         programs = true; break; }
      default: return refuse(EINVAL, "sub-block type");
      }
   }
   return 0;
}

static void
dump(void)
{
   static bool done; const char *dir = getenv("RAW_DRY_DUMP"); if (done || !dir) return;
   done = true; char path[4096]; snprintf(path, sizeof(path), "%s/maps", dir); FILE *m = fopen(path, "w"); if (!m) DRY("cannot write %s", path);
   for (uint32_t i = 0; i < map_count; i++) { /* address, size, buffer, offset in it, access, flags of the buffer */
      const struct bo *o = &bos[maps[i].bo]; fprintf(m, "%llx %llx %u %llx %x %x\n", (unsigned long long)maps[i].va, (unsigned long long)maps[i].size, maps[i].bo, (unsigned long long)(maps[i].at - o->at), maps[i].prot, o->flags);
      snprintf(path, sizeof(path), "%s/bytes-%llx-1.bin", dir, (unsigned long long)maps[i].va); FILE *f = fopen(path, "wb"); uint8_t *b = malloc(maps[i].size); if (!f || !b) DRY("cannot write %s", path);
      get(maps[i].at, b, maps[i].size); if (fwrite(b, 1, maps[i].size, f) != maps[i].size || fclose(f)) DRY("cannot write %s", path);
      free(b);
   }
   if (fclose(m)) DRY("cannot write the list of mappings");
}

static int
kick(const struct drm_aurora_kick *k)
{
   if (!k->queue_id || k->queue_id > queue_count) { errno = ENOENT; return -1; }
   struct queue *q = &queues[k->queue_id - 1]; int e = 0;
   while (!e && q->cons != k->prod_bytes) {
      uint8_t p[DRM_AURORA_MAX_PKT_BYTES]; struct drm_aurora_pkt_hdr h; const uint32_t left = k->prod_bytes - q->cons; if (left < sizeof(h)) return refuse(EINVAL, "end of the ring");
      for (uint32_t i = 0; i < sizeof(h); i++) get(q->ring + ((q->cons + i) & (RING - 1)), p + i, 1);
      memcpy(&h, p, sizeof(h)); if (h.size_bytes < sizeof(h) || h.size_bytes & 7 || h.size_bytes > left || h.size_bytes > sizeof(p)) return refuse(EINVAL, "packet size");
      for (uint32_t i = 0; i < h.size_bytes; i++) get(q->ring + ((q->cons + i) & (RING - 1)), p + i, 1);
      if (!(e = packet(p, h.size_bytes))) q->cons += h.size_bytes;
   }
   if (pwrite(fake, &q->cons, 4, q->progress + offsetof(struct drm_aurora_queue_progress, ring_cons)) != 4) DRY("write");
   dump(); if (e || !getenv("RAW_DRY_BLIND")) return e;
   const struct drm_aurora_sync *s = (const void *)(uintptr_t)k->syncs_ptr; const bool blind = k->queue_id % 3 == (uint32_t)atoi(getenv("RAW_DRY_BLIND")); q->behind = 0; /* first what it waits for, then its own */
   for (uint32_t i = 1; i <= queue_count; i++) if (i != k->queue_id && queues[i - 1].busy && (blind || (k->in_sync_count && queues[i - 1].sync == s[0].handle))) q->behind = i;
   q->sync = k->out_sync_count ? s[k->in_sync_count].handle : 0; q->busy = true; return 0;
}
static void finish(struct queue *q) { const uint32_t i = q->behind; q->busy = false; q->behind = 0; if (i) finish(&queues[i - 1]); }
static int
sync_wait(const struct drm_syncobj_wait *w)
{
   const uint32_t handle = *(const uint32_t *)(uintptr_t)w->handles; const bool patient = w->timeout_nsec > (int64_t)((raw_now() + 0.001) * 1e9);
   for (uint32_t i = 0; i < queue_count; i++) if (queues[i].busy && queues[i].sync == handle) { if (!patient) { errno = ETIME; return -1; } finish(&queues[i]); }
   return 0;
}

static int
bind(const struct drm_aurora_vm_bind *b)
{
   for (uint32_t i = 0; i < b->num_ops; i++) {
      const struct drm_aurora_vm_bind_op *o = (const void *)(uintptr_t)(b->ops_ptr + i * b->op_stride);
      if (taken(o->va, o->size)) return refuse(EINVAL, "an address of the kernel's");
      if (o->op == DRM_AURORA_VM_BIND_OP_MAP) { maps[map_count++] = (struct map){o->va, o->size, bos[o->handle].at + o->bo_offset, o->handle, o->prot}; continue; }
      for (uint32_t j = 0; j < map_count; j++) if (maps[j].va >= o->va && maps[j].va < o->va + o->size) maps[j--] = maps[--map_count];
   }
   return 0;
}

int
ioctl(int fd, unsigned long req, ...)
{
   va_list l; va_start(l, req); void *a = va_arg(l, void *); va_end(l);
   if (fake >= 0 && req == SYNC_IOC_FILE_INFO) { const char *lost = getenv("RAW_DRY_LOST"); ((struct sync_file_info *)a)->status = lost ? -atoi(lost) : 1; return 0; } /* asked of the dup() below */
   if (fd != fake || fd < 0) return syscall(SYS_ioctl, fd, req, a);
   switch (req) {
   case DRM_IOCTL_VERSION: return version(a);
   case DRM_IOCTL_AURORA_GET_INFO: return info(a);
   case DRM_IOCTL_AURORA_VM_CREATE: ((struct drm_aurora_vm_create *)a)->vm_id = 1; ((struct drm_aurora_vm_create *)a)->status_mmap_offset = 0; return 0;
   case DRM_IOCTL_AURORA_GEM_CREATE: { struct drm_aurora_gem_create *g = a; if (bo_count + 1 == 65536 || map_count == 65536) DRY("too many buffers");
      if (g->flags & DRM_AURORA_GEM_BIND_ON_CREATE && taken(g->bind_va, g->size)) return refuse(EINVAL, "an address of the kernel's");
      const uint32_t h = ++bo_count; bos[h] = (struct bo){take(g->size), g->size, g->flags}; g->handle = h; if (g->flags & DRM_AURORA_GEM_BIND_ON_CREATE) maps[map_count++] = (struct map){g->bind_va, g->size, bos[h].at, h, g->bind_prot};
      return 0; }
   case DRM_IOCTL_AURORA_GEM_MMAP_OFFSET: ((struct drm_aurora_gem_mmap_offset *)a)->offset = bos[((struct drm_aurora_gem_mmap_offset *)a)->handle].at; return 0;
   case DRM_IOCTL_AURORA_VM_BIND: return bind(a);
   case DRM_IOCTL_AURORA_QUEUE_CREATE: { struct drm_aurora_queue_create *c = a;
      uint32_t idx = 0; while (idx < queue_count && queues[idx].ring) idx++;
      if (idx == 64) { errno = ENOSPC; return -1; }
      if (idx == queue_count) queue_count++;
      struct queue *q = &queues[idx]; *q = (struct queue){.ring = take(RING), .progress = take(RAW_PAGE)}; c->queue_id = idx + 1; c->ring_bytes = RING; c->ring_mmap_offset = q->ring; c->progress_mmap_offset = q->progress; return 0; }
   case DRM_IOCTL_AURORA_QUEUE_DESTROY: { struct drm_aurora_queue_destroy *d = a;
      if (d->queue_id && d->queue_id <= queue_count) queues[d->queue_id - 1] = (struct queue){0};
      return 0; }
   case DRM_IOCTL_AURORA_KICK: return kick(a);
   case DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD: ((struct drm_syncobj_handle *)a)->fd = dup(fake); return 0;
   case DRM_IOCTL_SYNCOBJ_CREATE: ((struct drm_syncobj_create *)a)->handle = ++sync_count; return 0;
   case DRM_IOCTL_SYNCOBJ_WAIT: return sync_wait(a);
   case DRM_IOCTL_SYNCOBJ_RESET: case DRM_IOCTL_SYNCOBJ_DESTROY: case DRM_IOCTL_GEM_CLOSE: return 0;
   }
   DRY("a request this file does not know: %lx", req);
}

int
uname(struct utsname *u)
{
   const char *is = getenv("RAW_DRY_RELEASE"); const int e = syscall(SYS_uname, u); if (is) snprintf(u->release, sizeof(u->release), "%s", is);
   return e;
}
