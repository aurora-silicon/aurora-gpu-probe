/* gpu-collect: runs the test programs of hw/ one after the other and writes one results file. The contract is DESIGN.md.
 *
 * The first process is the supervisor. It never touches the GPU beyond asking what it is. Every step is this same executable
 * started again as `gpu-collect --step <program> <arguments>`, as the user who called sudo, so a crash or hang ends only that step.
 *
 * All of the results file is written here: the rows of a step as they come, and between them the lines with a "collect" key.
 *
 * A second process, the guard, only waits. When the supervisor is gone, however it ended, the guard gives the fans back and removes what is left.
 *
 * Built with -DFLEET this is gpu-fleet, for Macs that are not ours: fixed plans, no options that go around a check. fleet/RUNNER.md. */
#define _GNU_SOURCE
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <glob.h>
#include <grp.h>
#include <math.h>
#include <poll.h>
#include <signal.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/un.h>
#include <sys/utsname.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include "drm.h"
#include "raw.h"

#define N(a) (sizeof(a) / sizeof((a)[0]))
#ifdef FLEET
enum { FLEET_ = 1 };
#define NAME "aurora-gpu-probe"
#else
enum { FLEET_ = 0 };
#define NAME "gpu-collect"
#endif
static int results = -1; /* the results file */
/* Before the results file exists nothing has happened yet: for the fleet that is "blocked", in one line. */
static void __attribute__((noreturn, format(printf, 1, 2)))
die(const char *f, ...)
{
   char b[1200]; va_list a; va_start(a, f); vsnprintf(b, sizeof(b), f, a); va_end(a);
   if (!FLEET_) { printf("\n" NAME ": %s\n", b); exit(1); }
   for (char *c = b; *c; c++) if (*c == '\n') *c = ' ';
   printf("%s: %s%s\n", results < 0 ? "BLOCKED" : "FAIL", b, results < 0 ? ". Nothing was run." : ""); exit(results < 0 ? 2 : 1);
}
#define DIE(...) die(__VA_ARGS__)
/* No driver or interface that these programs know. For the fleet that is neither a pass nor a fail nor something a runner could mend: a verdict of its own. */
#define NOT_HERE(...) do { if (!FLEET_) DIE(__VA_ARGS__); printf("NOT SUPPORTED HERE: "); printf(__VA_ARGS__); printf(" Nothing was run.\n"); exit(4); } while (0)
#define FMT(size, name, ...) char name[size]; snprintf(name, size, __VA_ARGS__)

int raw_cases_main(int, char **), measure_main(int, char **), litmus_main(int, char **), litmus_render_main(int, char **), litmus_gen_main(int, char **), measure_render_main(int, char **), test_render_main(int, char **), peaks_main(int, char **), peaks_render_main(int, char **);
#ifdef TEST
int fake_main(int, char **);
static const char * /* the tests put a tree of their own in the place of /proc and /sys */
at_(const char *path)
{
   static char b[8][400]; static int n; const char *t = getenv("FAKE_TREE"); if (!t || (strncmp(path, "/proc/", 6) && strncmp(path, "/sys/", 5))) return path;
   n = (n + 1) % 8; snprintf(b[n], sizeof(b[n]), "%s%s", t, path); return b[n];
}
#define AT(path) at_(path)
#else
#define AT(path) (path)
#endif
static const struct program { const char *name; int (*main)(int, char **); bool traced; int mb; /* memory it takes, at most */ bool external; } programs[] = {
   {"raw_cases", raw_cases_main, false, 50, false}, {"measure", measure_main, false, 900, false}, {"litmus", litmus_main, false, 200, false}, {"litmus_render", litmus_render_main, true, 200, false}, {"litmus_gen", litmus_gen_main, false, 200, false}, {"measure_render", measure_render_main, false, 200, false},
   {"test_render", test_render_main, false, 200, false}, {"peaks", peaks_main, false, 1250 /* "owner", not in the plan: 1600 */, false}, {"peaks_render", peaks_render_main, false, 1100, false},
   {"vk_spill", NULL, false, 512, true}, {"vk_tex", NULL, false, 512, true}, {"vk_occ", NULL, false, 512, true}, {"vk_gfx", NULL, false, 512, true}, {"vk_rt", NULL, false, 512, true}, {"vk_render_micro", NULL, false, 512, true},
#ifdef TEST
   {"fake", fake_main, true, 10, false}, {"fake_render", fake_main, true, 10, false}, {"fake_big", fake_main, true, 1 << 30, false},
#endif
};
#define EMBED(name, file) extern const char name[]; __asm__(".pushsection .rodata\n.global " #name "\n" #name ":\n.incbin \"" file "\"\n.byte 0\n.popsection\n")
#ifdef FLEET
EMBED(all_text, "plans/all.txt"); EMBED(ultra_text, "plans/ultra.txt");
EMBED(check_text, "plans/check.txt"); EMBED(more_text, "plans/more.txt"); EMBED(render_first_text, "plans/render-first.txt");
EMBED(first_text, "plans/first.txt"); EMBED(second_text, "plans/second.txt"); EMBED(reads_text, "plans/reads.txt"); EMBED(images_text, "plans/images.txt"); EMBED(dies_text, "plans/dies.txt");
/* seconds: the whole run ends then, whatever happens */
static const struct fleet { const char *name, *text; int seconds; /* the end of a run, 7 s of listening come on top */ const char *needs; /* the plan that must have passed */ bool fans, small; /* its first renders are those of "render-first" */ } fleets[] = {
   {"all", all_text, 2400, NULL, .fans = true, .small = true},
   {"ultra", ultra_text, 360, NULL, .fans = true},
   {"check", check_text, 120}, {"first", first_text, 285, "check"}, {"second", second_text, 345, "first", .small = true}, {"reads", reads_text, 60, "check"}, {"images", images_text, 60, "check"}, {"dies", dies_text, 140, "check"},
   {"more", more_text, 1500, "check", .fans = true}, {"render-first", render_first_text, 120, "check", .small = true}};
#else
EMBED(plan_text, "plans/all.txt");
#endif

static double clock_s(clockid_t c) { struct timespec t; clock_gettime(c, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static double started; static double at(void) { return clock_s(CLOCK_MONOTONIC) - started; }
static volatile sig_atomic_t stop; /* Ctrl-C and the like */
static void on_signal(int s) { stop = s; }

/* ---- who we are: root for the fans, the kernel log and the trace; the person's own user for everything else ---- */
static bool root; static uid_t uid; static gid_t gid; static gid_t groups[64]; static int group_n; static char user[64];
static void
find_user(void)
{
   root = geteuid() == 0; uid = getuid(); gid = getgid();
#ifdef TEST
   if (getenv("FAKE_ROOT")) { root = true; uid = 0; }
#endif
   const char *u = getenv("SUDO_UID"), *g = getenv("SUDO_GID"), *name = getenv("SUDO_USER"); if (!name) name = getenv("LOGNAME");
   snprintf(user, sizeof(user), "%s", name ? name : ""); if (!root || !u || !g) return;
   uid = strtoul(u, NULL, 10); gid = strtoul(g, NULL, 10); groups[group_n++] = gid;
   FILE *f = fopen("/etc/group", "re"); char line[4096]; /* read by hand: a static program cannot use the C library's lookup */
   while (f && fgets(line, sizeof(line), f)) {
      line[strcspn(line, "\n")] = 0; char *p = line; strsep(&p, ":"); if (p) strsep(&p, ":"); char *id = p ? strsep(&p, ":") : NULL, *m; if (!id || !p) continue;
      while ((m = strsep(&p, ","))) if (!strcmp(m, user) && group_n < (int)N(groups)) groups[group_n++] = strtoul(id, NULL, 10);
   }
   if (f) fclose(f);
}
static bool lowers(void) { return root && uid != 0; }
static void become_user(void) /* for good */
{ if (lowers() && (setgroups(group_n, groups) || setresgid(gid, gid, gid) || setresuid(uid, uid, uid))) { perror("changing user"); _exit(126); } }
static void
need_user(void)
{
#ifdef TEST
   if (getenv("FAKE_ALLOW_ROOT")) return;
#endif
   if (root && !uid) DIE("this would run as root, because no other user is known. Log in as an ordinary user and start it with sudo");
}
static void as_user(bool on) /* for opening files: what we create is theirs, what they may not open we do not open for them */
{
   if (!lowers()) return;
   if (on ? setgroups(group_n, groups) || setegid(gid) || seteuid(uid) : seteuid(0) || setegid(0) || setgroups(0, NULL)) { perror("changing user"); _exit(1); }
}

/* ---- text that may leave the machine ---- */
static char hidden[3][64]; /* host name, user name, serial number */
static void
read_real(const char *path, char *out, size_t size) /* a path that glob found */
{
   FILE *f = fopen(path, "re"); size_t n = f ? fread(out, 1, size - 1, f) : 0; out[n] = 0; out[strcspn(out, "\n")] = 0; if (f) fclose(f);
}
static void read_line(const char *path, char *out, size_t size) { read_real(AT(path), out, size); }
static void /* the driver ends one message, a refused kick, with " [program:pid]". A program may have any name, also one with brackets, so all of it goes from the first one on */
no_program(char *s)
{
   const size_t n = strlen(s); size_t d = n ? n - 1 : 0; while (d && isdigit((unsigned char)s[d - 1])) d--;
   const bool pid = n > 2 && s[n - 1] == ']' && d < n - 1 && d && s[d - 1] == ':'; char *name = pid || !strncmp(s, "KICK ", 5) ? strstr(s, " [") : NULL; if (name) *name = 0;
}
static bool word(char c) { return isalnum((unsigned char)c) || c == '_'; }
static void
scrub(char *out, size_t size, const char *in) /* takes out names, home directories and what looks like a serial number */
{
   size_t n = 0; const char *begin = in;
#define PUT(s) do { const char *s_ = (s); while (*s_ && n + 1 < size) out[n++] = *s_++; } while (0)
   while (*in) {
      const bool edge = in == begin || !word(in[-1]); bool cut = false;
      for (uint32_t i = 0; i < N(hidden) && edge && !cut; i++) { const size_t l = strlen(hidden[i]); if (l && !strncasecmp(in, hidden[i], l) && !word(in[l])) { PUT("[hidden]"); in += l; cut = true; } }
      if (!cut && (!strncmp(in, "/home/", 6) || !strncmp(in, "/root/", 6) || !strncmp(in, "/Users/", 7))) { PUT("[path]"); while (*in && !isspace((unsigned char)*in)) in++; cut = true; }
      if (!cut && edge) { size_t l = 0, letters = 0, digits = 0; while (isupper((unsigned char)in[l]) || isdigit((unsigned char)in[l])) { if (isdigit((unsigned char)in[l++])) digits++; else letters++; } if (l >= 10 && l <= 18 && letters > 2 && digits && !word(in[l])) { PUT("[hidden]"); in += l; cut = true; } }
      if (!cut && n + 1 < size) out[n++] = *in; if (!cut) in++;
   }
   out[n] = 0;
}
struct text { char *s; size_t n, cap; };
static void
add(struct text *t, const char *f, ...)
{
   va_list a; va_start(a, f); char b[2048]; int l = vsnprintf(b, sizeof(b), f, a); va_end(a); if (l >= (int)sizeof(b)) l = sizeof(b) - 1;
   if (t->n + l + 1 > t->cap) { t->cap = (t->n + l + 1) * 2; t->s = realloc(t->s, t->cap); if (!t->s) DIE("out of memory"); }
   memcpy(t->s + t->n, b, l + 1); t->n += l;
}
static void
add_string(struct text *t, const char *raw) /* scrubbed, as a JSON string */
{
   char s[600]; scrub(s, sizeof(s), raw); add(t, "\"");
   for (const char *c = s; *c; c++) if (*c == '"' || *c == '\\') add(t, "\\%c", *c); else add(t, "%c", *c >= 32 && *c < 127 ? *c : '?');
   add(t, "\"");
}

/* ---- the two files ---- */
static size_t written; static FILE *local; static char results_path[512], local_path[512]; static bool ended, trouble; /* trouble: a step of this run has gone wrong */
/* A full disk is no crash, but it would leave a file without an end, like one. An end cannot be written either, so the file's name says it: that takes no room. */
#define FULL "-disk-full.jsonl"
static void __attribute__((noreturn))
disk_full(off_t whole)
{
   const int e = errno; if (ftruncate(results, whole)) {} /* no half a row */
   if (trouble) DIE("%s cannot be written: %s", results_path, strerror(e)); /* the file keeps its name, and nothing more runs here */
   char to[540]; const int n = strlen(results_path), cut = n > 6 && !strcmp(results_path + n - 6, ".jsonl") ? n - 6 : n; snprintf(to, sizeof(to), "%.*s" FULL, cut, results_path); if (rename(results_path, to)) snprintf(to, sizeof(to), "%s", results_path);
   ended = true; printf("\n%s: the disk is full, so the results cannot be kept (%s). The GPU had no error until then. What there is: %s\n", FLEET_ ? "VERDICT stopped" : NAME, strerror(e), to); exit(FLEET_ ? 3 : 1);
}
static void
row(const char *line, size_t n) /* one whole line, on disk before we go on */
{
   struct text t = {0}; add(&t, ""); t.s = realloc(t.s, n + 2); if (!t.s) DIE("out of memory"); memcpy(t.s, line, n); t.s[n] = '\n';
   const off_t before = lseek(results, 0, SEEK_END);
#ifdef TEST
   if (getenv("FAKE_DISK") && written + n + 1 > strtoul(getenv("FAKE_DISK"), NULL, 0)) { write(results, t.s, n / 2); errno = ENOSPC; disk_full(before); }
#endif
   for (size_t done = 0; done < n + 1;) { const ssize_t w = write(results, t.s + done, n + 1 - done); if (w < 0 && errno == EINTR) continue; if (w <= 0 && (errno == ENOSPC || errno == EDQUOT)) disk_full(before); if (w <= 0) DIE("cannot write %s: %s", results_path, strerror(errno)); done += w; }
#ifndef TEST /* the tests write floods of rows, on whatever disk */
   if (fdatasync(results)) { if (errno == ENOSPC || errno == EDQUOT) disk_full(before); DIE("cannot write %s: %s", results_path, strerror(errno)); }
#endif
   free(t.s); written += n + 1;
}
static void note(const char *f, ...) { if (!local) return; fprintf(local, "[%9.3f] ", at()); va_list a; va_start(a, f); vfprintf(local, f, a); va_end(a); fputc('\n', local); fflush(local); }

/* ---- the plan ---- */
struct step { char command[160], name[192], about[120]; double seconds; const struct program *program; struct text cases; const char *status; /* in the file we resume */ bool done, left_out, uncleared, any /* cleared for chips that take only strong barriers */, optional /* a chip may refuse it and still pass the check */, r2; /* opt-in R2 tiler-overflow step, single-die G16-G17 only */ };
static struct step steps[256]; static uint32_t step_n;
static const char r2_plan_text[] =
   "litmus_render R2 4 512 1 256 allow-overflow # 8s [opt] [r2] tiler-memory overflow partial-render waits (opt-in, G16-G17 only)\n"
   "litmus_render R2 4 512 2 256 allow-overflow # 8s [opt] [r2] tiler-memory overflow partial-render waits (opt-in, G16-G17 only)\n"
   "litmus_render R2 4 512 3 256 allow-overflow # 8s [opt] [r2] tiler-memory overflow partial-render waits (opt-in, G16-G17 only)\n"
   "litmus_render R2 4 512 4 256 allow-overflow # 8s [opt] [r2] tiler-memory overflow partial-render waits (opt-in, G16-G17 only)\n";
static bool r2_allowed(const struct drm_aurora_device_info *i) { return i->gpu_generation >= 16 && i->gpu_generation <= 17 && i->hal_generation >= 200 && i->hal_generation < 400 && i->num_dies == 1; }
#define R2_BLOCKED "R2 tiler-overflow test is disabled on pre-G16 (G13/G14/G15), G18+, and multi-die chips for firmware safety; single-die G16-G17 only"
static void
read_plan(const char *text, const char *from)
{
   int number = 0;
   while (*text) {
      number++; const size_t len = strcspn(text, "\n"); FMT(1200, line, "%.*s", (int)len, text); if (len >= sizeof(line)) DIE("%s line %d is too long", from, number); text += len + (text[len] == '\n');
      char *s = line + strspn(line, " \t"); for (char *c = s; *c; c++) if (*c == '\t' || *c == '\r') *c = ' ';
      struct step *p = &steps[step_n];
      if (!strncmp(s, "case ", 5)) { if (!step_n || strcmp(p[-1].command, "measure cases")) DIE("%s line %d: a case must follow \"measure cases\"", from, number); s[strcspn(s, "#")] = 0; add(&p[-1].cases, "%s\n", s + 5); continue; }
      char *about = strchr(s, '#'); if (about) *about++ = 0; for (size_t n = strlen(s); n && s[n - 1] == ' ';) s[--n] = 0; if (!*s) continue;
      if (step_n == N(steps) || strlen(s) >= sizeof(p->command)) DIE("%s line %d: too long a plan", from, number);
      for (char *c = s; *c; c++) if (*c < 32 || *c > 126 || *c == '"' || *c == '\\') DIE("%s line %d: strange character", from, number);
      snprintf(p->command, sizeof(p->command), "%s", s); const size_t w = strcspn(s, " "); for (uint32_t i = 0; i < N(programs); i++) if (strlen(programs[i].name) == w && !strncmp(s, programs[i].name, w)) p->program = &programs[i];
      if (!p->program) DIE("%s line %d: there is no program %.*s here", from, number, (int)w, s);
      if (about) { char *end; p->seconds = strtod(about, &end); if (*end == 's' && end != about) end++; else { p->seconds = 0; end = about; } end += strspn(end, " "); for (;;) { if (!strncmp(end, "[any] ", 6)) { p->any = true; end += 6; } else if (!strncmp(end, "[opt] ", 6)) { p->optional = true; end += 6; } else if (!strncmp(end, "[r2] ", 5)) { p->r2 = true; end += 5; } else break; } snprintf(p->about, sizeof(p->about), "%s", end); }
      if (!p->seconds) p->seconds = 20;
      step_n++;
   }
   for (uint32_t i = 0; i < step_n; i++) { /* names must differ, and cases that differ must not look like the same step */
      struct step *p = &steps[i]; uint32_t before = 0, h = 2166136261u; for (uint32_t k = 0; k < i; k++) before += !strcmp(steps[k].command, p->command) && (!p->cases.n || (steps[k].cases.n && !strcmp(steps[k].cases.s, p->cases.s)));
      for (size_t k = 0; k < p->cases.n; k++) h = (h ^ (uint8_t)p->cases.s[k]) * 16777619u;
      int n = snprintf(p->name, sizeof(p->name), "%s", p->command); if (p->cases.n) n += snprintf(p->name + n, sizeof(p->name) - n, " %08x", h); if (before) snprintf(p->name + n, sizeof(p->name) - n, " #%u", before + 1);
   }
   if (!step_n) DIE("%s holds no steps", from);
}
static char *
read_file(const char *path, size_t *size)
{
   as_user(true); FILE *f = fopen(path, "re"); as_user(false); if (!f) DIE("cannot read %s: %s", path, strerror(errno));
   struct text t = {0}; add(&t, ""); char b[65536]; for (size_t n; (n = fread(b, 1, sizeof(b), f));) { t.s = realloc(t.s, t.n + n + 1); if (!t.s) DIE("out of memory"); memcpy(t.s + t.n, b, n); t.n += n; t.s[t.n] = 0; }
   fclose(f); if (size) *size = t.n; return t.s;
}

/* ---- fans, trace, kernel log: only as root ---- */
static bool our_fans = true; /* false: this plan needs none, or somebody else has set them */
static bool
fans(bool full) /* the driver takes them back after two or three minutes, so this is called before every step */
{
   glob_t g = {0}; bool any = false; if (!root || !our_fans || glob(AT("/sys/class/hwmon/hwmon*/fan*_target"), 0, NULL, &g)) return false;
   for (size_t i = 0; i < g.gl_pathc; i++) {
      char v[32] = "0"; if (full) { FMT(400, most, "%.*s_max", (int)(strlen(g.gl_pathv[i]) - strlen("_target")), g.gl_pathv[i]); read_real(most, v, sizeof(v)); if (!*v) continue; }
      const int f = open(g.gl_pathv[i], O_WRONLY | O_TRUNC | O_CLOEXEC); if (f < 0) continue; any |= write(f, v, strlen(v)) > 0; close(f);
   }
   globfree(&g); return any;
}
static bool
fans_held(void)
{
   glob_t g = {0}; bool held = false; if (glob(AT("/sys/class/hwmon/hwmon*/fan*_target"), 0, NULL, &g)) return false;
   for (size_t k = 0; k < g.gl_pathc; k++) { char v[32]; read_real(g.gl_pathv[k], v, sizeof(v)); held |= atoi(v) > 0; }
   globfree(&g); return held;
}
static void
fans_back(void) /* and look whether they took it: the value can lag, or a write can get lost */
{
   if (!our_fans) return;
   for (int i = 0; i < 15; i++) {
      bool held = false; fans(false); held = fans_held(); if (!held) return; usleep(200000);
   }
   printf("The fans have not gone back to automatic yet; the kernel takes them back within a few minutes.\n");
}
#define TRACE "/sys/kernel/tracing/instances/gpu-collect"
static bool tracing;
static bool
trace_open(void)
{
   if (!root || (mkdir(AT(TRACE), 0700) && errno != EEXIST)) return false;
   const int f = open(AT(TRACE "/events/aurora/aurora_publish/enable"), O_WRONLY | O_CLOEXEC); const bool ok = f >= 0 && write(f, "1", 1) == 1; if (f >= 0) close(f);
   if (!ok) rmdir(AT(TRACE)); return ok;
}
static int kmsg = -1; static struct text kernel_lines; static uint32_t kernel_n; static bool kernel_error; /* since the step began */
static char * /* the text of a record of /dev/kmsg if the GPU driver wrote it, without its prefix and without a program's name; else NULL. Whatever else mentions a GPU is not ours to read */
driver_line(char *record)
{
   char *s = strchr(record, ';'), *end; const unsigned long from = strtoul(record, &end, 10); if (!isdigit((unsigned char)*record) || *end != ',' || !s || from >= 8 /* not from the kernel: a program can write there, too */) return NULL;
   static const char name[] = "drm_aurora"; if (strncmp(++s, name, sizeof(name) - 1)) return NULL;
   s += sizeof(name) - 1; if (*s == ' ') { const size_t n = strspn(s + 1, "0123456789abcdef"); if (!n || strncmp(s + 1 + n, ".gpu", 4)) return NULL; s += 1 + n + 4; }
   if (strncmp(s, ": ", 2)) return NULL;
   s += 2; if (!strncmp(s, "RTKit: syslog", 13)) return NULL; /* the firmware's own words */
   no_program(s); return s;
}
static bool
bad_line(const char *s) /* the driver's words for a fault, a hang, lost work or a recovery, on every generation. The one list, for before, during and after a run; test.sh has the messages */
{
   static const char *const words[] = {"recover", "fail-stop", "timed out", "timed-out", "timeout", "client failed", "lost device", "device lost", "channel error", "channelerror", "wedged", "unhealthy", "unusable", "crash", "fw event",
      "unexpected firmware event", "stall", "no completion-stamp progress", "did not retire", "gave up", "quarantin", "dropped unexecuted", "closed for its open client", "pinned closed", "fault"};
   for (uint32_t i = 0; i < N(words); i++) for (const char *p = s; (p = strcasestr(p, words[i])); p++) if (strcmp(words[i], "fault") || p < s + 2 || strncasecmp(p - 2, "de", 2)) return true; /* not "default" */
   return false;
}
static ssize_t /* EPIPE: the log is full, and records that we have not read are gone */
read_log(int log, char *b, size_t size)
{
   ssize_t n; do n = read(log, b, size - 1); while (n < 0 && errno == EINTR); b[n > 0 ? n : 0] = 0;
#ifdef TEST
   if (strstr(b, "LOST\n")) { errno = EPIPE; return -1; }
#endif
   return n;
}
static char first_bad[300]; static bool log_whole = true; /* did we see everything since the Mac was started? */
static bool
is_first_bad(char *record) { const char *m = driver_line(record); if (!m || !bad_line(m)) return false; if (!*first_bad) scrub(first_bad, sizeof(first_bad), m); return true; }
static bool /* the same question to the journal, which keeps what a full log has dropped. Sets log_whole if it answers */
failed_in_journal(void)
{
   const char *tool = "/usr/bin/journalctl"; int p[2]; bool bad = false, any = false;
#ifdef TEST
   tool = getenv("FAKE_JOURNAL") ?: "/nowhere";
#endif
   if (pipe2(p, O_CLOEXEC)) return false; fflush(NULL); const pid_t pid = fork(); if (pid < 0) { close(p[0]); close(p[1]); return false; }
   if (!pid) {
      const int nothing = open("/dev/null", O_RDWR); dup2(nothing, 0); dup2(p[1], 1); dup2(nothing, 2); alarm(20);
      execve(tool, (char *[]){"journalctl", "-b", "-o", "cat", "--no-pager", "_TRANSPORT=kernel", "SYSLOG_IDENTIFIER=kernel", NULL}, (char *[]){"LC_ALL=C", NULL}); _exit(127);
   }
   close(p[1]); FILE *f = fdopen(p[0], "r"); char *line = NULL; size_t size = 0; int state = 1; if (!f) DIE("fdopen: %s", strerror(errno));
   for (ssize_t n; (n = getline(&line, &size, f)) > 0; any = true) { if (line[n - 1] == '\n') line[n - 1] = 0; struct text t = {0}; add(&t, "3,0,0,-;"); add(&t, "%s", line); bad |= is_first_bad(t.s); free(t.s); }
   free(line); fclose(f); while (waitpid(pid, &state, 0) < 0 && errno == EINTR) { } log_whole = any && WIFEXITED(state) && !WEXITSTATUS(state); return bad;
}
static bool /* did the driver give work up since the Mac was started? */
failed_before(int log)
{
   bool bad = false, first = true; char b[8192]; first_bad[0] = 0; log_whole = true;
   for (ssize_t n; (n = read_log(log, b, sizeof(b))) > 0 || (n < 0 && errno == EPIPE);) {
      if (n < 0) { log_whole = false; continue; }
      const char *number = strchr(b, ','); if (first && number && strtoull(number + 1, NULL, 10)) log_whole = false; first = false; /* the first record since the start has number 0 */
      for (char *p = b, *l; (l = strsep(&p, "\n"));) bad |= is_first_bad(l);
   }
   return bad || (!log_whole && failed_in_journal());
}
static void
open_log(bool after)
{
   int log = open("/dev/kmsg", O_RDONLY | O_NONBLOCK | O_CLOEXEC);
#ifdef TEST
   if (getenv("FAKE_KMSG")) { if (log >= 0) close(log); log = open(getenv("FAKE_KMSG"), O_RDONLY | O_CLOEXEC); }
#endif
   if (log < 0) { if (FLEET_) DIE("the kernel's messages cannot be read, so a GPU error could go unnoticed; start this with sudo"); return; }
   if (failed_before(log) && !after) DIE("the GPU has already failed since this Mac was started; restart it first%s. The kernel said: %s", FLEET_ ? "" : ", or add --after-recovery", first_bad);
   kmsg = log; /* from here on nothing is missed */
}
static void
read_kernel(void)
{
   if (kmsg < 0) return;
   for (;;) {
      char b[8192], *p = b, *l; const ssize_t n = read_log(kmsg, b, sizeof(b));
      if (n < 0 && errno == EPIPE) { static const char gone[] = "messages of the kernel were lost before they were read"; note("%s", gone); kernel_error = trouble = true; if (kernel_n++ < 20) { if (kernel_lines.n) add(&kernel_lines, ","); add_string(&kernel_lines, gone); } continue; } /* one of them may have told of an error */
      if (n <= 0) return;
      while ((l = strsep(&p, "\n"))) {
         const char *m = driver_line(l); if (!m) continue; note("kernel: %s", m); /* the rest of the log is nobody's business, not even in the file that stays here */
         if (bad_line(m)) kernel_error = trouble = true;
         if (kernel_n++ < 20) { if (kernel_lines.n) add(&kernel_lines, ","); add_string(&kernel_lines, m); }
      }
   }
}
static void forget_kernel(void) { kernel_lines.n = 0; if (kernel_lines.s) *kernel_lines.s = 0; kernel_n = 0; kernel_error = false; }

/* ---- the GPU's clock, where the kernel tells: agx_stats has it on the M4, a performance state on the M5, neither on the M1 ---- */
static char node[64], stats_path[400]; static uint32_t clocks[64], clock_n; /* MHz by performance state, from the device tree; state 0 is off */
static struct { uint32_t mhz[4096], n; int state; } clock_seen; /* during one step */
static void
find_clocks(void)
{
   const char *name = strrchr(node, '/'), *tree = ""; if (!name) return;
#ifdef TEST
   if (getenv("FAKE_TREE")) tree = getenv("FAKE_TREE");
#endif
   snprintf(stats_path, sizeof(stats_path), "%s/sys/class/drm%s/device/agx_stats", tree, name);
   FMT(200, want, "%s/sys/class/drm%s/device/of_node/operating-points-v2", tree, name);
   uint8_t a[4], b[4], hz[8]; glob_t g = {0}; const int f = open(want, O_RDONLY | O_CLOEXEC);
   if (f >= 0) {
      const bool ok = read(f, a, 4) == 4; close(f);
      FMT(200, opp_glob, "%s/proc/device-tree/opp-table*/opp*/opp-hz", tree);
      const size_t prefix = strlen(tree) + strlen("/proc/device-tree/");
      if (ok && !glob(opp_glob, 0, NULL, &g)) { /* sorted: opp00, opp01 ... */
         for (size_t i = 0; i < g.gl_pathc && clock_n < N(clocks); i++) {
            char *path = g.gl_pathv[i]; char *slash = strchr(path + prefix, '/'); if (!slash) continue;
            FMT(360, table, "%.*s/phandle", (int)(slash - path), path); int t = open(table, O_RDONLY | O_CLOEXEC); if (t < 0) continue;
            const bool ours = read(t, b, 4) == 4 && !memcmp(a, b, 4); close(t); if (!ours || (t = open(path, O_RDONLY | O_CLOEXEC)) < 0) continue;
            if (read(t, hz, 8) == 8) { uint64_t v = 0; for (int k = 0; k < 8; k++) v = v << 8 | hz[k]; clocks[clock_n++] = v / 1000000; } close(t);
         }
         globfree(&g);
      }
   }
   if (clock_n) return;
   FMT(200, df_glob, "%s/sys/class/drm%s/device/devfreq/*/available_frequencies", tree, name);
   if (!glob(df_glob, 0, NULL, &g)) {
      FILE *df = g.gl_pathc ? fopen(g.gl_pathv[0], "re") : NULL;
      unsigned long long v = 0;
      /* devfreq emits active freq_table entries without state 0 (off); keep clocks[0] = 0 so clocks[pstate] matches read_clock(). */
      while (df && clock_n < N(clocks) && fscanf(df, "%llu", &v) == 1) {
         const uint32_t mhz = v / 1000000;
         if (!clock_n && mhz) clocks[clock_n++] = 0;
         if (clock_n < N(clocks)) clocks[clock_n++] = mhz;
      }
      if (df) fclose(df);
      globfree(&g);
   }
}
static void
read_clock(void)
{
   FILE *f = *stats_path ? fopen(stats_path, "re") : NULL; char l[128]; unsigned long long hz = 0; int state = -1; if (!f) return;
   while (fgets(l, sizeof(l), f)) { sscanf(l, "achieved_frequency_hz %llu", &hz); sscanf(l, "pstate %d", &state); }
   fclose(f); uint32_t mhz = hz / 1000000; if (!mhz && state > 0 && state < (int)clock_n) mhz = clocks[state];
   if (state > clock_seen.state) clock_seen.state = state; if (mhz && clock_seen.n < N(clock_seen.mhz)) clock_seen.mhz[clock_seen.n++] = mhz; /* off between two launches is not a clock */
}
static int cmp_mhz(const void *a, const void *b) { const uint32_t x = *(uint32_t *)a, y = *(uint32_t *)b; return (x > y) - (x < y); }
static void
add_clock(struct text *t)
{
   const uint32_t n = clock_seen.n, *m = clock_seen.mhz; qsort(clock_seen.mhz, n, sizeof(*m), cmp_mhz);
   if (n) add(t, ",\"clock\":{\"mhz_min\":%u,\"mhz_median\":%u,\"mhz_max\":%u,\"samples\":%u}", m[0], m[n / 2], m[n - 1], n); else add(t, ",\"clock\":null");
}

enum { SPARE_MB = 500 }; /* left to the rest of the computer */
static int /* memory a step takes, at most: with "busy" or "+load" every CPU works through some of its own */
step_mb(const struct step *p)
{
   const size_t n = strlen(p->command); const bool loads = (n > 5 && !strcmp(p->command + n - 5, " busy")) || strstr(p->command, "+load"); const long most = 64 * sysconf(_SC_NPROCESSORS_ONLN);
   return p->program->mb + (loads ? most < LOAD_MB ? most : LOAD_MB : 0);
}
static long
memory_mb(void)
{
   FILE *f = fopen(AT("/proc/meminfo"), "re"); char l[128]; long kb = 0; while (f && fgets(l, sizeof(l), f)) if (sscanf(l, "MemAvailable: %ld", &kb) == 1) break; if (f) fclose(f); return kb / 1024;
}

/* ---- one step ---- */
static char work[64]; static bool work_made, opens; /* opens: "check" found nothing wrong, the longer plans may run */ static pid_t child, guard; static int life = -1; static double run_end = 1e18;
static void
tidy(void) /* can be done twice */
{
   if (root) fans_back();
   if (tracing) for (int i = 0; i < 20 && rmdir(AT(TRACE)) && errno == EBUSY; i++) usleep(100000); /* until the last reader is gone */
   if (work_made) { FMT(96, a, "%s/hw/cases.txt", work); FMT(96, b, "%s/hw", work); as_user(true); unlink(a); rmdir(b); rmdir(work); as_user(false); } /* it is their folder: root would follow a link they put there */
   tracing = work_made = false;
}
static void
cleanup(void)
{
   if (child > 0) { kill(-child, SIGKILL); waitpid(child, NULL, WNOHANG); }
   child = 0; tidy();
   if (life >= 0) { if (ended) write(life, "d", 1); close(life); life = -1; waitpid(guard, NULL, 0); }
}
static void
end_row(const char *verdict, const char *why, uint32_t good, uint32_t chosen, bool gpu_error)
{
   struct text t = {0}; add(&t, "{\"collect\":\"end\",\"verdict\":\"%s\",\"gpu_error\":%s,\"opens\":%s,\"done\":%u,\"steps\":%u,\"at\":%.1f,\"why\":", verdict, gpu_error ? "true" : "false", opens ? "true" : "false", good, chosen, at()); add_string(&t, why);
   add(&t, ",\"kernel_lines\":["); if (kernel_n) for (size_t i = 0; i < kernel_lines.n; i += 1000) add(&t, "%.1000s", kernel_lines.s + i); add(&t, "]}"); row(t.s, t.n); free(t.s); ended = true;
}
/* A process of its own that hears when the supervisor is gone, by a pipe that only the supervisor holds open. Nothing else sees a SIGKILL.
 * seconds: after that long it ends the run itself; 0 for never. traces: remove the trace instance too. */
static void
start_guard(double seconds, bool traces)
{
   int p[2]; if (pipe2(p, O_CLOEXEC)) DIE("pipe: %s", strerror(errno)); fflush(NULL); const pid_t parent = getpid(); guard = fork(); if (guard < 0) DIE("fork: %s", strerror(errno));
   if (guard) { close(p[0]); life = p[1]; return; }
   close(p[1]); setsid(); child = 0; static const int no[] = {SIGINT, SIGTERM, SIGHUP, SIGQUIT, SIGPIPE, SIGTSTP}; for (uint32_t i = 0; i < N(no); i++) signal(no[i], SIG_IGN);
   const double end = seconds ? at() + seconds : 1e18; bool late = false; char c = 0, last = '\n'; ssize_t n = 0;
   for (;;) {
      struct pollfd f = {p[0], POLLIN, 0}; const int e = poll(&f, 1, 1000); if (e > 0) { n = read(p[0], &c, 1); if (n >= 0) break; }
      if (at() > end && !late) { late = true; kill(parent, SIGKILL); } /* it still holds the pipe, so this is still the same process */
   }
   if (n == 1) _exit(0);
   usleep(300000); tracing = traces; tidy(); /* the step was killed with its supervisor */
   const off_t size = lseek(results, 0, SEEK_END); if (size > 0 && pread(results, &last, 1, size - 1) == 1 && last != '\n') row("", 0);
   end_row(FLEET_ || late ? "fail" : "stopped", late ? "the program did not end in time and was killed" : "the program was killed", 0, 0, false); _exit(0);
}
static void
prepare_cases(const struct step *p)
{
   FMT(96, path, "%s/hw/cases.txt", work); as_user(true); FILE *f = fopen(path, "we"); as_user(false); if (!f || fputs(p->cases.s ? p->cases.s : "", f) < 0 || fclose(f)) DIE("cannot write %s", path);
}
static struct drm_aurora_device_info info; static char board[64];
static void
soc_label(char *out, size_t size)
{
   const char *suf = (info.chip_id == 0x6050 && info.gpu_variant == 'S') ? "s"
                   : (info.chip_id == 0x6050 && info.gpu_variant == 'D') ? "d" : "";
   snprintf(out, size, "t%x%s", info.chip_id, suf);
}
static void
spill_helper(char *out, size_t size)
{
   *out = 0;
#ifdef TEST
   const char *fake = getenv("FAKE_SPILL");
   if (fake) { snprintf(out, size, "%s", fake); return; }
#endif
   char self[480]; const ssize_t n = readlink("/proc/self/exe", self, sizeof(self) - 1);
   if (n > 0) { self[n] = 0; char *slash = strrchr(self, '/'); if (slash) *slash = 0; snprintf(out, size, "%s/aurora-gpu-spill", self); }
}
static char vk_driver[256], vk_driver_info[256];
static void
find_vulkan(void)
{
   vk_driver[0] = vk_driver_info[0] = 0;
#ifdef TEST
   if (!getenv("FAKE_SPILL")) return;
#endif
   char helper[512]; spill_helper(helper, sizeof(helper));
   if (!*helper || access(helper, X_OK)) return;
   int p[2]; if (pipe2(p, O_CLOEXEC)) return;
   fflush(NULL); const pid_t pid = fork(); if (pid < 0) { close(p[0]); close(p[1]); return; }
   if (!pid) {
      const int nothing = open("/dev/null", O_RDWR);
      if (nothing >= 0) { dup2(nothing, 0); dup2(nothing, 2); close(nothing); }
      dup2(p[1], 1); close(p[0]); close(p[1]);
      for (int s = 1; s < 32; s++) signal(s, SIG_DFL);
      alarm(5); become_user();
      prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0);
      setrlimit(RLIMIT_CORE, &(struct rlimit){0, 0});
      char *argv_ext[] = {"aurora-gpu-spill", "--driver-info", NULL};
      char *env_ext[8]; int en = 0;
      env_ext[en++] = "MESA_SHADER_CACHE_DISABLE=1";
      env_ext[en++] = "HOME=/nonexistent";
      static const char *const pass_env[] = {"VK_ICD_FILENAMES", "VK_DRIVER_FILES", "XDG_DATA_DIRS"};
      char env_buf[3][512];
      for (uint32_t k = 0; k < N(pass_env); k++) {
         const char *v = getenv(pass_env[k]);
         if (v && *v) { snprintf(env_buf[k], sizeof(env_buf[k]), "%s=%s", pass_env[k], v); env_ext[en++] = env_buf[k]; }
      }
      env_ext[en] = NULL;
      execve(helper, argv_ext, env_ext);
      _exit(127);
   }
   close(p[1]);
   char buf[1024]; size_t have = 0;
   while (have + 1 < sizeof(buf)) {
      const ssize_t n = read(p[0], buf + have, sizeof(buf) - 1 - have);
      if (n > 0) have += n;
      else if (n < 0 && errno == EINTR) continue;
      else break;
   }
   buf[have] = 0; close(p[0]);
   int state = 0; while (waitpid(pid, &state, 0) < 0 && errno == EINTR) { }
   if (!WIFEXITED(state) || WEXITSTATUS(state)) return;
   for (char *s = buf, *l; (l = strsep(&s, "\n"));) {
      if (!strncmp(l, "DRIVER_NAME\t", 12)) snprintf(vk_driver, sizeof(vk_driver), "%s", l + 12);
      else if (!strncmp(l, "DRIVER_INFO\t", 12)) snprintf(vk_driver_info, sizeof(vk_driver_info), "%s", l + 12);
   }
}
#define STARTED NAME ": a step" /* the name the supervisor gives the process of a step */
static pid_t
start(const struct step *p, int out[2], int err[2])
{
   if (pipe2(out, O_CLOEXEC) || pipe2(err, O_CLOEXEC)) DIE("pipe: %s", strerror(errno));
   char helper[512] = "";
   if (p->program->external) spill_helper(helper, sizeof(helper));
   const int trace = tracing && p->program->traced ? open(TRACE "/trace_pipe", O_RDONLY | O_CLOEXEC) : -1, nothing = open("/dev/null", O_RDONLY | O_CLOEXEC); const pid_t parent = getpid(), pid = fork();
   if (pid < 0) DIE("fork: %s", strerror(errno));
   if (pid) { setpgid(pid, pid); close(out[1]); close(err[1]); if (trace >= 0) close(trace); close(nothing); return pid; }
   setpgid(0, 0); /* so that Ctrl-C reaches only the supervisor */
   dup2(nothing, 0); dup2(out[1], 1); dup2(err[1], 2); if (trace >= 0) { dup2(trace, 3); fcntl(3, F_SETFD, 0); } else fcntl(3, F_SETFD, FD_CLOEXEC);
   for (int s = 1; s < 32; s++) signal(s, SIG_DFL);
   const int oom = open("/proc/self/oom_score_adj", O_WRONLY | O_CLOEXEC); if (oom >= 0) { write(oom, "1000", 4); close(oom); } /* when memory runs out, take this process and no other */
   become_user();
   if (p->program->external) {
      /* External Vulkan helper: disable Mesa disk shader cache, allow small anonymous memfd/shm. */
      setrlimit(RLIMIT_FSIZE, &(struct rlimit){16 << 20, 16 << 20});
      prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0);
      setrlimit(RLIMIT_CORE, &(struct rlimit){0, 0}); prctl(PR_SET_PDEATHSIG, SIGKILL); if (getppid() != parent) _exit(126);
      if (chdir(work)) { perror(work); _exit(126); }
      const char *suite = !strcmp(p->program->name, "vk_tex") ? "tex"
                        : !strcmp(p->program->name, "vk_occ") ? "occ"
                        : !strcmp(p->program->name, "vk_gfx") ? "gfx"
                        : !strcmp(p->program->name, "vk_rt") ? "rt"
                        : !strcmp(p->program->name, "vk_render_micro") ? "render_micro" : NULL;
      if (!*helper || access(helper, X_OK)) { fprintf(stderr, "aurora-gpu-spill not found beside %s; skipping Vulkan %s sweep\n", NAME, suite ? suite : "spill"); _exit(RAW_REFUSED); }
      char chip[32]; soc_label(chip, sizeof(chip));
      char *argv_spill[] = {"aurora-gpu-spill", "--chip", chip, NULL};
      char *argv_suite[] = {"aurora-gpu-spill", "--suite", (char *)suite, "--chip", chip, NULL};
      char **argv_ext = suite ? argv_suite : argv_spill;
      char *env_ext[8]; int en = 0;
      env_ext[en++] = "MESA_SHADER_CACHE_DISABLE=1";
      env_ext[en++] = "HOME=/nonexistent";
      static const char *const pass_env[] = {"VK_ICD_FILENAMES", "VK_DRIVER_FILES", "XDG_DATA_DIRS"};
      char env_buf[3][512];
      for (uint32_t k = 0; k < N(pass_env); k++) {
         const char *v = getenv(pass_env[k]);
         if (v && *v) { snprintf(env_buf[k], sizeof(env_buf[k]), "%s=%s", pass_env[k], v); env_ext[en++] = env_buf[k]; }
      }
      env_ext[en] = NULL;
      execve(helper, argv_ext, env_ext);
      fprintf(stderr, "cannot start aurora-gpu-spill: %s\n", strerror(errno)); _exit(RAW_REFUSED);
   }
#ifdef TEST
   setrlimit(RLIMIT_FSIZE, &(struct rlimit){0, RLIM_INFINITY}); /* the fake program plays the kernel, too */
#else
   setrlimit(RLIMIT_FSIZE, &(struct rlimit){0, 0}); /* a step has no business writing files */
#endif
   prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0);
   setrlimit(RLIMIT_CORE, &(struct rlimit){0, 0}); prctl(PR_SET_PDEATHSIG, SIGKILL); if (getppid() != parent) _exit(126);
   if (chdir(work)) { perror(work); _exit(126); }
   char text[160], *words[24] = {STARTED, "--step"}, *s = text, *w; int n = 2; snprintf(text, sizeof(text), "%s", p->command); while ((w = strsep(&s, " "))) if (*w && n < 23) words[n++] = w;
#ifdef TEST
   execv("/proc/self/exe", words);
#else
   execve("/proc/self/exe", words, (char *[]){NULL}); /* some test programs have switches in the environment */
#endif
   perror("cannot start the step"); _exit(126);
}
struct stream { int fd; char b[1 << 16]; size_t n; };
enum { MOST = FLEET_ ? 2 << 20 : 8 << 20 }; /* bytes one step may print; the largest real one prints about half a megabyte */
struct run { uint32_t rows; bool lost, refused, stopped; /* by the user, before it had an end of its own */ size_t bytes; char last[300]; };
static void
take(const struct step *p, struct run *r, const char *line, size_t n, bool is_error)
{
   if (!n) return;
   if (is_error) {
      note("%s: %s", p->command, line); snprintf(r->last, sizeof(r->last), "%s", line); const char *g = strstr(line, "GPU work failed"); int e = 0, error = 0; unsigned status = 0;
      if (g && sscanf(g, "GPU work failed: %d, status %u error %d", &e, &status, &error) == 3 && !status && !error && (e == -EINVAL || e == -EOPNOTSUPP || e == -ENOMEM)) r->refused |= e == -EOPNOTSUPP; /* the kernel would not take it; nothing ran */
      else if (g || strstr(line, "GPU PROBLEM")) r->lost = trouble = true;
      return;
   }
   r->rows++; const char *k = strstr(line, ": kick "); int kick, wait; if (strstr(line, "GPU PROBLEM") || (k && sscanf(k, ": kick %d, wait %d", &kick, &wait) == 2 && ((!kick && wait) || strstr(k, "GPU lost")))) r->lost = trouble = true; /* taken, but it did not end well */
   /* A row is copied as it is. Anything a JSON reader would choke on is kept as text instead. */
   if (*line == '{' && line[n - 1] == '}' && !strstr(line, ":nan") && !strstr(line, ":-nan") && !strstr(line, ":inf") && !strstr(line, ":-inf") && !strstr(line, "[nan") && !strstr(line, "[-nan") && !strstr(line, "[inf")) { row(line, n); return; }
   struct text t = {0}; add(&t, "{\"collect\":\"text\",\"line\":"); add_string(&t, line); add(&t, "}"); row(t.s, t.n); free(t.s); if (r->rows) snprintf(r->last, sizeof(r->last), "%s", line);
}
static bool /* false: end of file */
drain(const struct step *p, struct run *r, struct stream *s, bool is_error)
{
   for (int i = 0; i < 16; i++) { /* then the caller looks at the clock */
      if (s->fd < 0) return false;
      const ssize_t n = read(s->fd, s->b + s->n, sizeof(s->b) - 1 - s->n); if (n > 0) r->bytes += n; if (r->bytes > MOST) return true; /* it is about to be stopped */
      if (n < 0) return errno == EAGAIN || errno == EINTR;
      if (!n) { if (s->n) { s->b[s->n] = 0; if (is_error) take(p, r, s->b, s->n, true); else note("half a line: %s", s->b); } close(s->fd); s->fd = -1; return false; } /* half a row is not a row */
      s->n += n; s->b[s->n] = 0; char *line = s->b, *end; while ((end = memchr(line, '\n', s->b + s->n - line))) { *end = 0; take(p, r, line, end - line, is_error); line = end + 1; }
      s->n -= line - s->b; memmove(s->b, line, s->n); if (s->n == sizeof(s->b) - 1) s->n = 0; /* no line is that long */
   }
   return true;
}
static const char *
run_step(struct step *p, struct run *r)
{
   static struct stream out, err; int o[2], e[2]; const double slept = clock_s(CLOCK_BOOTTIME) - clock_s(CLOCK_MONOTONIC);
   fans(true); prepare_cases(p); { struct text t = {0}; add(&t, "{\"collect\":\"step\",\"step\":\"%s\",\"status\":\"start\",\"at\":%.1f}", p->name, at()); row(t.s, t.n); free(t.s); } note("step %s", p->name);
   child = start(p, o, e); out.fd = o[0]; err.fd = e[0]; out.n = err.n = 0; fcntl(out.fd, F_SETFL, O_NONBLOCK); fcntl(err.fd, F_SETFL, O_NONBLOCK);
#ifdef TEST
   enum { SETTLE = 12 };
   const double own = at() + 2 + 10 * p->seconds, limit = fmin(run_end, own);
#else
   enum { SETTLE = 70 }; /* tenths of a second. The driver gives work up after two to five seconds, some tests after one */
   const double own = at() + (FLEET_ ? 20 + 3 * p->seconds : 60 + 10 * p->seconds), limit = fmin(run_end, own);
#endif
   const double begun = at(); double kill_at = 0; int state = 0; bool late = false, flood = false, user_stop = false, stuck = false; pid_t got = 0;
   clock_seen.n = 0; clock_seen.state = -1; const long free_mb = memory_mb(); long least_mb = free_mb; double looked = at() + 0.2;
   while (!got) {
      struct pollfd f[2] = {{out.fd, POLLIN, 0}, {err.fd, POLLIN, 0}}; poll(f, 2, 100); drain(p, r, &out, false); drain(p, r, &err, true); read_kernel(); if (at() > looked) { read_clock(); const long mb = memory_mb(); if (mb < least_mb) least_mb = mb; looked = at() + 0.2; }
      if (at() > limit && !user_stop) late = true; if (stop && !late) user_stop = true; if (r->bytes > MOST) flood = true;
      if (!kill_at && (user_stop || late || flood)) { kill(-child, SIGKILL); kill_at = at(); }
      if (!kill_at && (kernel_error || r->lost)) kill_at = at() + 3; /* it should notice by itself */
      if (kill_at && at() > kill_at) kill(-child, SIGKILL);
      if (kill_at && at() > kill_at + 15) { stuck = true; break; }
      got = waitpid(child, &state, WNOHANG);
   }
   if (!stuck) child = 0;
   if (!stuck && WIFEXITED(state)) late = false; /* it ended by itself just before the cut: its own answer counts */
   /* Cut off by the end of the plan is no fault of the step, unless it was long overdue: that may be a hang the kernel says nothing about */
   const bool cut = late && run_end < own && kill_at - begun <= 2 * p->seconds + 1;
   drain(p, r, &out, false); drain(p, r, &err, true); if (out.fd >= 0) close(out.fd); if (err.fd >= 0) close(err.fd);
   const int code = WIFEXITED(state) ? WEXITSTATUS(state) : -1; const bool refused = r->refused || code == RAW_REFUSED; r->stopped = user_stop && (code < 0 ? WTERMSIG(state) == SIGKILL : !code || refused);
   const bool well = !stuck && !late && !flood && !r->lost && (!code || refused || r->stopped);
   for (int i = 0, n = well ? 3 : SETTLE; i < n; i++) { usleep(100000); const bool known = kernel_error; read_kernel(); if (kernel_error && !known && i + 10 < n) n = i + 10; } /* the kernel may speak later: what it says belongs to this step, not to the next */
   char why[400] = "", signal_[80] = ""; const bool nap = clock_s(CLOCK_BOOTTIME) - clock_s(CLOCK_MONOTONIC) - slept > 0.5;
   if (WIFSIGNALED(state)) snprintf(signal_, sizeof(signal_), "ended by signal %d (%s)", WTERMSIG(state), strsignal(WTERMSIG(state)));
   const char *status = stuck || kernel_error || r->lost ? "gpu_error" : r->stopped ? "failed" : cut ? "skipped" : late ? "timeout" : nap || flood ? "failed" : !code ? "done" : refused ? "refused" : "failed";
   trouble |= strcmp(status, "done") && strcmp(status, "refused") && strcmp(status, "skipped") && !r->stopped;
   if (strcmp(status, "done")) snprintf(why, sizeof(why), "%s", stuck ? "the process cannot be ended, the kernel holds it" : r->stopped ? "stopped by the user" : cut ? "no time left" : late ? "took too long" : flood ? "printed without end" : nap ? "the computer slept" : *signal_ ? signal_ : r->last);
   struct text t = {0}; add(&t, "{\"collect\":\"step\",\"step\":\"%s\",\"status\":\"%s\",\"at\":%.1f,\"exit\":%d,\"kernel_lines\":[", p->name, status, at(), code); if (kernel_n) for (size_t i = 0; i < kernel_lines.n; i += 1000) add(&t, "%.1000s", kernel_lines.s + i);
   add(&t, "]"); add_clock(&t); if (*why) { add(&t, ",\"why\":"); add_string(&t, why); } add(&t, "}"); row(t.s, t.n); free(t.s); note("%s: %s %s, took %ld MB of memory", p->name, status, why, free_mb - least_mb);
   scrub(r->last, sizeof(r->last), why); /* the screen gets copied, too */ forget_kernel(); if (stuck) { fans(false); child = 0; } return status;
}

/* ---- before the first step ---- */
enum { UAPI_MAJOR = 3 };
static void
find_gpu(void)
{
#ifdef TEST
   info = (struct drm_aurora_device_info){.gpu_generation = 13, .gpu_variant = 'G', .gpu_revision = 0x11, .hal_generation = 100, .chip_id = 0x8103, .fw_abi_major = 27, .num_dies = 1, .num_clusters_total = 1, .num_cores_total = 8, .timestamp_freq_hz = 24000000, .sched_tier = DRM_AURORA_TIER_CLASSIC};
   const char *is = getenv("FAKE_GPU"); if (!is) return;
   unsigned gen, hal, dies, tier = DRM_AURORA_TIER_CLASSIC; char v; if (sscanf(is, "%u%c %u %u %u", &gen, &v, &hal, &dies, &tier) >= 4) { info.sched_tier = tier; info.gpu_generation = gen; info.gpu_variant = v; info.hal_generation = hal; info.num_dies = dies; snprintf(node, sizeof(node), "/dev/dri/renderD128"); return; }
#endif
   int denied = 0, other = 0; char name[32] = "", seen[32] = "";
   as_user(true); /* the steps run as this user, so what counts is what they may open */
   for (int i = 128; i < 192 && !*node; i++) {
      FMT(64, path, "/dev/dri/renderD%d", i); const int f = open(path, O_RDWR | O_CLOEXEC); if (f < 0) { denied += errno == EACCES || errno == EPERM; continue; }
      struct drm_version v = {.name = name, .name_len = sizeof(name) - 1}; memset(name, 0, sizeof(name));
      if (!ioctl(f, DRM_IOCTL_VERSION, &v) && !strncmp(name, "aurora", 6)) {
         if (v.version_major != UAPI_MAJOR) { as_user(false); NOT_HERE("the GPU driver has interface %d, this program needs %d.", v.version_major, UAPI_MAJOR); }
         info.size = sizeof(info); if (ioctl(f, DRM_IOCTL_AURORA_GET_INFO, &info) || !info.num_cores_total || !info.timestamp_freq_hz) { as_user(false); NOT_HERE("the GPU driver is there (%s), but this program was made for another version of its interface.", path); }
         snprintf(node, sizeof(node), "%s", path);
      } else if (*name) { other++; snprintf(seen, sizeof(seen), "%.31s", name); }
      close(f);
   }
   as_user(false);
#ifdef TEST
   denied = !strcmp(is, "denied"); other = !strcmp(is, "asahi"); snprintf(seen, sizeof(seen), "asahi"); *node = 0; if (!strcmp(is, "old")) NOT_HERE("the GPU driver has interface %d, this program needs %d.", 2, UAPI_MAJOR);
#endif
   if (*node) return;
   if (denied && FLEET_) DIE("this user may not use the GPU: /dev/dri/renderD* cannot be opened (group render)");
   if (denied) DIE("there is a GPU, but user %s may not use it (/dev/dri/renderD128: permission denied).\nAdd yourself to its group, log out and in again, then retry:  sudo usermod -aG render %s", *user ? user : "you", *user ? user : "$USER");
   if (other) NOT_HERE("found a GPU driver called \"%s\". This program needs the Aurora driver (drm/aurora).", seen);
   NOT_HERE("found no GPU (/dev/dri/renderD*). This program needs an Apple silicon Mac running a kernel with the Aurora GPU driver.");
}
static int
other_users(bool show) /* programs that have the GPU open. Their names go to the screen only */
{
   DIR *d = opendir(AT("/proc/")); struct dirent *e; int n = 0; char names[1000] = ", "; if (!d) return 0;
   while ((e = readdir(d))) {
      if (!isdigit((unsigned char)*e->d_name) || atoi(e->d_name) == getpid()) continue;
      FMT(300, dir, "/proc/%s/fd", e->d_name); DIR *fds = opendir(AT(dir)); struct dirent *f; bool uses = false; if (!fds) continue;
      while (!uses && (f = readdir(fds))) { FMT(600, link, "%s/%s", AT(dir), f->d_name); char to[64] = ""; if (readlink(link, to, sizeof(to) - 1) > 0) uses = !strcmp(to, node); }
      closedir(fds); if (!uses) continue;
      if (show) { FMT(300, c, "/proc/%s/comm", e->d_name); char name[32], one[36]; read_line(c, name, sizeof(name)); snprintf(one, sizeof(one), ", %s,", name); if (!strstr(names, one) && strlen(names) + 40 < sizeof(names)) { printf("%s%s", n ? ", " : "", name); strcat(names, name); strcat(names, ", "); } }
      n++;
   }
   closedir(d); return n;
}
static double
engine_ns(int *seen) /* time the GPU has worked for all programs we may look at; seen: how many told */
{
   struct { char name[16]; double ns; } sum[8] = {0}; static char ids[4096][24]; uint32_t id_n = 0; double most = 0; *seen = 0;
   FILE *s = *stats_path ? fopen(stats_path, "re") : NULL; char l[256]; double ns; while (s && fgets(l, sizeof(l), s)) if (sscanf(l, "busy_ns %lf", &ns) == 1) { most = ns; ++*seen; } if (s) fclose(s);
   DIR *d = *seen ? NULL : opendir(AT("/proc/")); struct dirent *e; /* the driver's own sum, where it has one, needs no root */
   while (d && (e = readdir(d))) {
      if (!isdigit((unsigned char)*e->d_name) || atoi(e->d_name) == getpid()) continue;
      FMT(300, dir, "/proc/%s/fd", e->d_name); DIR *fds = opendir(AT(dir)); struct dirent *f; if (!fds) continue;
      while ((f = readdir(fds))) {
         FMT(600, link, "%s/%s", AT(dir), f->d_name); char to[64] = "", id[24] = ""; if (readlink(link, to, sizeof(to) - 1) <= 0 || strncmp(to, "/dev/dri/", 9)) continue;
         FMT(600, path, "/proc/%s/fdinfo/%s", e->d_name, f->d_name); FILE *i = fopen(AT(path), "re"); bool again = false, ours = false;
         while (i && fgets(l, sizeof(l), i)) {
            char name[16]; unsigned long long v; if (!strncmp(l, "drm-driver:", 11)) ours = strstr(l, "aurora") != NULL;
            if (sscanf(l, "drm-client-id: %23s", id) == 1) { for (uint32_t k = 0; k < id_n; k++) again |= !strcmp(ids[k], id); if (!again && id_n < N(ids)) strcpy(ids[id_n++], id); }
            if (!ours || again || sscanf(l, "drm-engine-%15[^:]: %llu ns", name, &v) != 2) continue;
            ++*seen; for (uint32_t k = 0; k < N(sum); k++) if (!*sum[k].name || !strcmp(sum[k].name, name)) { strcpy(sum[k].name, name); sum[k].ns += v; break; }
         }
         if (i) fclose(i);
      }
      closedir(fds);
   }
   if (d) closedir(d);
   for (uint32_t k = 0; k < N(sum); k++) most = fmax(most, sum[k].ns);
   return most;
}
#ifdef TEST
enum { WINDOW_US = 300000, GUARD_S = 3 };
#else
enum { WINDOW_US = 2000000, GUARD_S = 60 };
#endif
static int
busy_percent(void) /* how much others use the GPU, over two seconds; -1 when nothing tells */
{
   for (int i = 0; i < 4; i++) {
      int a, b; const double t = at(), before = engine_ns(&a); usleep(WINDOW_US); const double after = engine_ns(&b), p = (after - before) / ((at() - t) * 1e7);
      if (!a && !b) return root ? 0 : -1;
      if (a && b && p >= 0) return p > 100 ? 100 : (int)p; /* else a program came or went, and its time with it */
   }
   return 100; /* programs come and go all the time: not a quiet Mac */
}
static void
power(bool *mains, int *battery) /* battery: percent, -1 for a Mac without one */
{
   *mains = false; *battery = -1; glob_t g = {0}; if (glob(AT("/sys/class/power_supply/*"), 0, NULL, &g)) return;
   for (size_t i = 0; i < g.gl_pathc; i++) {
      char scope[32]; FMT(400, scope_path, "%s/scope", g.gl_pathv[i]); read_real(scope_path, scope, sizeof(scope)); if (!strcmp(scope, "Device")) continue; /* a wireless keyboard or mouse */
      char v[32]; FMT(400, type, "%s/type", g.gl_pathv[i]); read_real(type, v, sizeof(v)); const bool b = !strcmp(v, "Battery"); FMT(400, value, "%s/%s", g.gl_pathv[i], b ? "capacity" : "online"); read_real(value, v, sizeof(v)); if (!*v) continue;
      if (b) *battery = atoi(v); else *mains |= atoi(v) > 0;
   }
   globfree(&g); if (*battery < 0) *mains = true;
}
static void
info_row(bool have_fans, const char *plan, int busy)
{
   struct utsname u; uname(&u);
   find_vulkan();
#ifdef TEST
   if (getenv("FAKE_RELEASE")) snprintf(u.release, sizeof(u.release), "%s", getenv("FAKE_RELEASE"));
#endif
   struct text t = {0}; char model[128]; read_line("/proc/device-tree/model", model, sizeof(model)); bool mains; int battery; power(&mains, &battery); const unsigned rev = info.gpu_revision;
   add(&t, "{\"collect\":\"info\",\"format\":1,\"generation\":%u,\"variant\":\"%c\",\"revision\":\"%c%u\",\"chip_id\":\"0x%x\",\"hal\":%u,\"dies\":%u,\"clusters\":%u,\"cores\":%u", info.gpu_generation, (char)info.gpu_variant, 'A' + (rev >> 4 & 15), rev & 15, info.chip_id, info.hal_generation, info.num_dies, info.num_clusters_total, info.num_cores_total);
   add(&t, ",\"cores_per_cluster\":%u,\"sched_tier\":%u,\"caps\":\"0x%llx\",\"feat_compat\":\"0x%llx\",\"firmware\":\"%u.%u.%u\"", info.num_cores_per_cluster, info.sched_tier, (unsigned long long)info.caps, (unsigned long long)info.feat_compat, info.fw_abi_major, info.fw_abi_minor, info.fw_abi_patch);
   /* The rest of the release is a name somebody gave a build of their own. Only a commit says more than the version, and only of a clean tree. */
   const char *g = u.release; int hex = 0; while ((g = strstr(g, "-g"))) { hex = strspn(g + 2, "0123456789abcdef"); if (hex >= 7 && hex <= 40 && !g[2 + hex]) break; g++; }
   add(&t, ",\"kernel\":\"%.*s\",\"kernel_commit\":\"%.*s\"", (int)strspn(u.release, "0123456789."), u.release, g ? hex : 0, g ? g + 2 : "");
   /* Which driver was it? Its source version, if the kernel has one, and the number that the linker made from the module's contents: both are hashes, neither is a name. */
   char source[64], id[64] = ""; uint8_t note_[64]; read_line("/sys/module/drm_aurora/srcversion", source, sizeof(source)); source[strspn(source, "0123456789ABCDEFabcdef")] = 0;
   FILE *f = fopen(AT("/sys/module/drm_aurora/notes/.note.gnu.build-id"), "re"); const size_t got = f ? fread(note_, 1, sizeof(note_), f) : 0; if (f) fclose(f);
   if (got > 16 && !memcmp(note_ + 12, "GNU", 4)) for (size_t i = 16; i < got && i < 36; i++) snprintf(id + 2 * (i - 16), 3, "%02x", note_[i]);
   add(&t, ",\"driver_srcversion\":\"%s\",\"driver_id\":\"%s\"", source, id);
   add(&t, ",\"vulkan_driver\":"); add_string(&t, vk_driver);
   add(&t, ",\"mesa_version\":"); add_string(&t, vk_driver_info);
   add(&t, ",\"timestamp_hz\":%llu,\"root\":%s,\"fans\":%s,\"trace\":%s,\"kernel_log\":%s,\"kernel_log_whole\":%s,\"built\":\"" BUILT "\",\"model\":", (unsigned long long)info.timestamp_freq_hz, root ? "true" : "false", have_fans ? "true" : "false", tracing ? "true" : "false", kmsg >= 0 ? "true" : "false", kmsg >= 0 && log_whole ? "true" : "false"); add_string(&t, model);
   add(&t, ",\"board\":"); add_string(&t, board); add(&t, ",\"mains\":%s,\"battery\":%d,\"memory_free_mb\":%ld,\"gpu_busy_percent\":%d,\"plan\":\"%s\",\"steps\":%u,\"clocks_mhz\":[", mains ? "true" : "false", battery, memory_mb(), busy, plan, step_n);
   for (uint32_t i = 0; i < clock_n; i++) add(&t, i ? ",%u" : "%u", clocks[i]); add(&t, "]}"); row(t.s, t.n); free(t.s);
}
static void
read_old(const char *path) /* what the file we resume already holds */
{
   char *text = read_file(path, NULL), *p = text, *l; bool any = false; FMT(64, chip, "\"chip_id\":\"0x%x\"", info.chip_id);
   while ((l = strsep(&p, "\n"))) {
      if (!strncmp(l, "{\"collect\":\"info\"", 17)) { any = true; if (!strstr(l, chip)) DIE("%s comes from another chip than this one", path); }
      char name[192], status[16]; if (sscanf(l, "{\"collect\":\"step\",\"step\":\"%191[^\"]\",\"status\":\"%15[^\"]\"", name, status) != 2) continue;
      for (uint32_t i = 0; i < step_n; i++) if (!strcmp(steps[i].name, name)) { steps[i].status = strdup(status); steps[i].done |= !strcmp(status, "done"); }
   }
   if (!any && *text) DIE("%s is not a gpu-collect file", path);
   free(text);
}
static void
open_files(const char *resume, const char *plan_name)
{
   char last = '\n'; as_user(true);
   if (resume) { snprintf(results_path, sizeof(results_path), "%s", resume); results = open(resume, O_RDWR | O_APPEND | O_CLOEXEC); const off_t n = results < 0 ? 0 : lseek(results, 0, SEEK_END); if (n > 0 && pread(results, &last, 1, n - 1) != 1) last = 0; }
   else { const time_t now = time(NULL); char when[32]; strftime(when, sizeof(when), "%Y%m%d-%H%M%S", localtime(&now)); if (FLEET_) snprintf(results_path, sizeof(results_path), NAME "-%s-t%x-%s.jsonl", plan_name, info.chip_id, when); else snprintf(results_path, sizeof(results_path), NAME "-t%x-%s.jsonl", info.chip_id, when); results = open(results_path, O_RDWR | O_APPEND | O_CREAT | O_EXCL | O_CLOEXEC, 0644); }
   const int e = errno, len = strlen(results_path); const bool ends = len > 6 && !strcmp(results_path + len - 6, ".jsonl"); snprintf(local_path, sizeof(local_path), "%.*s.log", ends ? len - 6 : len, results_path); const int l = results < 0 ? -1 : open(local_path, O_WRONLY | O_APPEND | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0600); local = l < 0 ? NULL : fdopen(l, "a"); as_user(false);
   if (results < 0) DIE("cannot %s %s: %s\nStart this program in a directory you can write to.", resume ? "open" : "create", results_path, strerror(e));
   if (last != '\n') row("", 0); /* the last line was cut off by a crash: end it, so that the next one stands alone */
}

static char raw_unsupported[300]; /* why raw DRM steps cannot run on this chip; Vulkan steps may still run */
static const struct step *
gate(uint32_t i) /* a check that did not pass makes the steps that rest on it worthless */
{
   const char *p = steps[i].program->name; const bool render = strstr(p, "render") && strcmp(p, "test_render");
   for (uint32_t k = 0; k < i; k++) if (steps[k].status && !steps[k].done && (!strcmp(steps[k].command, "measure verify") || (!strcmp(steps[k].program->name, "raw_cases") && !(steps[k].optional && !strcmp(steps[k].status, "refused"))) || (!strcmp(steps[k].command, "peaks verify") && !strcmp(p, "peaks")) || (render && !strcmp(steps[k].program->name, "test_render"))))
      if (!strcmp(steps[k].status, "failed") || !strcmp(steps[k].status, "refused") || !strcmp(steps[k].status, "timeout") || !strcmp(steps[k].status, "gpu_error") || !strcmp(steps[k].status, "skipped")) {
         if (steps[i].program->external && !strcmp(steps[k].status, "refused")) continue; /* Vulkan probes do not depend on raw DRM encoders */
         return &steps[k];
      }
   return NULL;
}
static double left(uint32_t i) { double s = 0; for (; i < step_n; i++) if (!steps[i].left_out && !steps[i].uncleared && !(steps[i].r2 && info.gpu_generation && !r2_allowed(&info)) && !(*raw_unsupported && !steps[i].program->external)) s += steps[i].seconds + 0.5; return s; }

#define UNCLEARED "not testable on this chip: it gets only strong barriers, and this test needs others"
/* ---- the fleet: what must be true before anything runs on a Mac that is not ours ---- */
#ifdef FLEET
enum { BATTERY_START = 30, BATTERY_GO_ON = 20, MEMORY_MB = 2000, DISK_MB = 30, BUSY = 30, FILE_MAX = 16000000 };
static const char *
fleet_text(const struct fleet *f)
{
#ifdef TEST
   if (getenv("FAKE_PLAN")) return read_file(getenv("FAKE_PLAN"), NULL);
#endif
   return f->text;
}
static bool
fleet_step(int argc, char **argv) /* is this a step of a built-in plan? Nothing else is ever started */
{
   char want[160] = ""; for (int i = 0; i < argc; i++) { const size_t n = strlen(want); snprintf(want + n, sizeof(want) - n, "%s%s", i ? " " : "", argv[i]); }
   for (uint32_t k = 0; k < N(fleets); k++) { step_n = 0; memset(steps, 0, sizeof(steps)); read_plan(fleet_text(&fleets[k]), fleets[k].name); for (uint32_t i = 0; i < step_n; i++) if (!strcmp(steps[i].command, want)) return true; }
   step_n = 0; memset(steps, 0, sizeof(steps)); read_plan(r2_plan_text, "with-r2"); for (uint32_t i = 0; i < step_n; i++) if (!strcmp(steps[i].command, want)) return true;
   return false;
}
static char unsupported[300]; /* why no step can run on this chip */
static void
ask_chip(void) /* would the test programs refuse this chip? They look at it in a process of its own; no GPU work */
{
   int p[2], state = 0; char why[300] = ""; if (pipe2(p, O_CLOEXEC)) DIE("pipe: %s", strerror(errno)); fflush(NULL); const pid_t pid = fork(); if (pid < 0) DIE("fork: %s", strerror(errno));
   if (!pid) {
      dup2(p[1], 2); alarm(10); become_user();
#ifdef TEST
      const char *ref = getenv("FAKE_REFUSE");
      if (ref) { fprintf(stderr, "%s\n", strcmp(ref, "1") ? ref : "G18G, HAL400: this command format is not done"); _exit(RAW_REFUSED); }
#else
      static struct raw r; raw_open(&r);
#endif
      _exit(0);
   }
   close(p[1]); for (ssize_t n, have = 0; (n = read(p[0], why + have, sizeof(why) - 1 - have)) > 0;) have += n;
   close(p[0]); waitpid(pid, &state, 0); why[strcspn(why, "\n")] = 0; if (WIFEXITED(state) && !WEXITSTATUS(state)) return;
   if (WIFEXITED(state) && WEXITSTATUS(state) == RAW_REFUSED) { snprintf(raw_unsupported, sizeof(raw_unsupported), "%s", *why ? why : "the test programs refuse it"); return; }
   DIE("the GPU driver does not work with this program (%s)", *why ? why : "no answer");
}
static bool passed[N(fleets)]; /* with this program and since the Mac started */
static bool has_passed(const char *plan) { for (uint32_t k = 0; k < N(fleets); k++) if (!strcmp(fleets[k].name, plan)) return passed[k]; return false; }
static void
history(void) /* earlier runs in this folder */
{
   glob_t g = {0}; FMT(64, chip, "\"chip_id\":\"0x%x\"", info.chip_id); if (glob(NAME "-*.jsonl", 0, NULL, &g)) return;
   const time_t boot = time(NULL) - (time_t)clock_s(CLOCK_BOOTTIME);
   for (size_t i = 0; i < g.gl_pathc; i++) {
      const char *path = g.gl_pathv[i]; struct stat st; const size_t long_ = strlen(path), full = strlen(FULL); const bool no_room = long_ > full && !strcmp(path + long_ - full, FULL); char *text = read_file(path, NULL); if (stat(path, &st) || !strstr(text, chip)) { free(text); continue; }
      if (strstr(text, "\"status\":\"gpu_error\"") || strstr(text, "\"status\":\"timeout\"") || strstr(text, "\"gpu_error\":true") || strstr(text, "\"verdict\":\"fail\"")) DIE("an earlier run failed here, see %s. Send that file; nothing more should run on this Mac", path);
      if (no_room) { free(text); continue; } /* it stopped for want of room, and nothing had failed by then */
      if (!strstr(text, "{\"collect\":\"end\"")) DIE("%s stops in the middle, so the Mac may have crashed during that run. Send that file; nothing more should run on this Mac", path);
      const bool counts = strstr(text, "\"built\":\"" BUILT "\"") && st.st_mtime >= boot;
      for (uint32_t k = 0; k < N(fleets); k++) { FMT(64, plan, "\"plan\":\"%s\"", fleets[k].name); passed[k] |= counts && strstr(text, plan) && strstr(text, strcmp(fleets[k].name, "check") ? "\"verdict\":\"pass\"" : "\"opens\":true"); }
      free(text);
   }
   globfree(&g);
}
static const char *
power_bad(int least) /* NULL when there is enough */
{
   static char why[120]; char model[128]; bool mains; int battery; power(&mains, &battery); read_line("/proc/device-tree/model", model, sizeof(model));
   if (battery < 0 && strstr(model, "MacBook")) return "this is a MacBook, but the kernel shows no battery, so its charge cannot be checked";
   if (!mains) return "the charger is not connected";
   if (battery >= 0 && battery < least) { snprintf(why, sizeof(why), "the battery is at %d%%, at least %d%% is needed", battery, least); return why; }
   return NULL;
}
static const char *
power_wait(int least, const char *without) /* the same, but a charger that is gone gets a while to come back: with the plug in, the kernel can call it offline for some seconds while the two agree on the power */
{
   bool mains; int battery; power(&mains, &battery); if (mains || battery < 0) return power_bad(least);
   int seconds = 15;
#ifdef TEST
   seconds = getenv("FAKE_WAIT") ? atoi(getenv("FAKE_WAIT")) : 1;
#endif
   printf("The charger is not connected, and this plan does not %s without it. Looking again for up to %d s ...\n", without, seconds); fflush(stdout); note("no charger");
   for (const double end = at() + seconds; !mains && !stop && !kernel_error && at() < end;) { usleep(200000); read_kernel(); power(&mains, &battery); }
   if (mains) { printf("The charger is back.\n"); fflush(stdout); note("the charger is back"); }
   return power_bad(least);
}
static bool two_dies; /* the request says that a chip with two dies may run. Only one has, an M5 Ultra, and not all of them: fleet/TWO-DIES.md */
static int /* how busy the GPU is */
preflight(const struct fleet *f)
{
   const char g = info.gpu_variant; FMT(16, chip, "G%u%c", info.gpu_generation, g);
   if (info.gpu_generation < 13 || info.gpu_generation > 18 || !strchr(info.num_dies == 2 ? "D" : "PGSC", g) || !g || info.num_dies > 2) { snprintf(unsupported, sizeof(unsupported), "this chip (%s, %u dies) is not one that these tests were made for", chip, info.num_dies); return -1; }
   if (info.num_dies == 2 && !two_dies) { snprintf(unsupported, sizeof(unsupported), "the %s has two dies, and these tests are new on such chips; pass --two-dies to run the safe two-die plan", chip); return -1; }
   if (info.num_dies == 2 && strcmp(f->name, "ultra") && strcmp(f->name, "check") && strcmp(f->name, "dies") && strcmp(f->name, "first")) { snprintf(unsupported, sizeof(unsupported), "on a chip with two dies (%s) only ultra, check, dies and first may run so far", chip); return -1; }
   uint32_t n = 0, raw_n = 0, ext_n = 0;
   for (uint32_t i = 0; i < step_n; i++) if (!steps[i].left_out && !steps[i].uncleared && !(steps[i].r2 && !r2_allowed(&info))) {
      n++; if (steps[i].program->external) ext_n++; else raw_n++;
   }
   if (!n) snprintf(unsupported, sizeof(unsupported), "%s", UNCLEARED);
   else if (raw_n) {
      ask_chip();
      if (*raw_unsupported && !ext_n) snprintf(unsupported, sizeof(unsupported), "%s", raw_unsupported);
   }
   if (*unsupported) return -1; /* nothing will run, so nothing else matters */
   open_log(false);
   history(); if (f->needs && !has_passed("check")) DIE("run \"" NAME " check\" first; it has not opened the way in this folder since the Mac was started");
   if (f->needs && !has_passed(f->needs)) DIE("run \"" NAME " %s\" first; it has not passed in this folder since the Mac was started", f->needs);
   if (info.num_dies == 2 && !strcmp(f->name, "first") && !has_passed("dies")) DIE("run \"" NAME " dies --two-dies\" first; it has not passed in this folder since the Mac was started");
   bool renders = false; for (uint32_t i = 0; i < step_n; i++) renders |= !steps[i].left_out && !steps[i].uncleared && !(steps[i].r2 && !r2_allowed(&info)) && !(*raw_unsupported && !steps[i].program->external) && strstr(steps[i].program->name, "render");
   if (renders && raw_render_context(&info) && !has_passed("render-first") && !has_passed("second") && !f->small) /* the render context is ours only on paper */
      DIE("nobody has run our renders on this kind of chip yet. Run \"" NAME " render-first\" first, or add --no-render to leave the rendering out; \"render-first\" has not passed in this folder since the Mac was started");
   const char *p = power_wait(BATTERY_START, "start"); if (p) DIE("%s", p);
   const long mb = memory_mb(); if (mb < MEMORY_MB) DIE("only %ld MB of memory are free, at least %d are needed", mb, MEMORY_MB);
   struct statvfs disk; long long room = statvfs(".", &disk) ? 1 << 30 : (long long)disk.f_bavail * disk.f_frsize;
#ifdef TEST
   if (getenv("FAKE_ROOM")) room = atoll(getenv("FAKE_ROOM"));
#endif
   if (room < DISK_MB << 20) DIE("only %lld MB are free on the disk of this folder, at least %d are needed", room >> 20, DISK_MB);
   const int busy = busy_percent(); if (busy > BUSY) DIE("other programs keep the GPU busy %d%% of the time, at most %d%% is fine; close them", busy, BUSY);
   if (busy < 0) printf("Cannot tell whether other programs use the GPU; close games, videos and browsers.\n");
   return busy;
}
static const char usage[] =
   "usage: sudo ./" NAME " [plan] [options]     measures this Mac's GPU and writes one results file here.\n"
   "  (default)      all: one-shot probe (~15-19 min) — check, Vulkan spill/texture/occupancy/graphics/RT/render-micro sweeps, compute/render timings & peaks, and safe ordering tests\n"
   "  --two-dies     for two-die Ultra chips: defaults to the safe two-die plan (ultra: check, Vulkan spill/texture/occupancy/RT sweeps, single-queue compute ordering)\n"
   "  --no-render    skip rendering steps\n"
   "  --with-r2      opt-in: append gated R2 tiler-overflow steps (single-die G16-G17 only; refused on G13-G15/G18+/Ultra)\n"
   "  --list         show the steps of the plan and exit\n"
   "  --yes          do not prompt before starting\n"
   "Individual sub-plans (if requested): check, first, second, more, dies, reads, images, render-first, ultra\n"
   "exit code: 0 pass, 1 fail, 2 blocked (nothing was run), 3 stopped, 4 not supported here (nothing was run), 5 partial\n";
#else
static const char usage[] =
   "usage: sudo ./gpu-collect [options]     measures this Mac's GPU and writes one results file here\n"
   "  --list             show the steps and stop\n"
   "  --only TEXT        only the steps that begin with TEXT; can be given several times\n"
   "  --resume FILE      go on with an earlier run and add to its file\n"
   "  --after-recovery   start although the GPU has failed since the Mac was started, and do not stop when it has to be reset\n"
   "  --plan FILE        run other steps than the built-in ones\n"
   "  --with-r2          opt-in: append gated R2 tiler-overflow steps (single-die G16-G17 only; refused on G13-G15/G18+/Ultra)\n"
   "  --yes              do not ask before starting\n";
#endif

int
main(int argc, char **argv)
{
   const char *plan = NULL, *resume = NULL, *only[16]; uint32_t only_n = 0; bool list = false, after = false, yes = false, traces = false; int busy = -1; setvbuf(stdout, NULL, _IOLBF, 0);
   if (argc > 2 && !strcmp(argv[1], "--step")) {
#ifdef FLEET
      if (strcmp(argv[0], STARTED)) DIE("a step runs only as part of a plan, where the GPU, the kernel's messages and earlier runs are checked first");
      if (!fleet_step(argc - 2, argv + 2)) DIE("not a step of these plans");
#endif
      find_user(); need_user(); become_user();
      for (uint32_t i = 0; i < N(programs); i++) if (!strcmp(argv[2], programs[i].name)) return programs[i].main(argc - 2, argv + 2);
      return 126;
   }
   for (int f = 0; f < 3; f++) if (fcntl(f, F_GETFD) < 0) open("/dev/null", O_RDWR);
   started = clock_s(CLOCK_MONOTONIC); find_user();
#ifdef FLEET
   const struct fleet *fleet = NULL; bool render = true, with_r2 = false; (void)only;
   for (int i = 1; i < argc; i++) {
      const char *a = argv[i]; bool known = false; for (uint32_t k = 0; k < N(fleets) && !fleet; k++) if (!strcmp(a, fleets[k].name)) { fleet = &fleets[k]; known = true; }
      if (!strcmp(a, "--list")) list = true; else if (!strcmp(a, "--yes")) yes = true; else if (!strcmp(a, "--no-render")) render = false; else if (!strcmp(a, "--two-dies")) two_dies = true; else if (!strcmp(a, "--with-r2")) with_r2 = true; else if (!known) { fputs(usage, stdout); return strcmp(a, "--help") && strcmp(a, "-h") ? 2 : 0; }
   }
   if (!fleet) {
      const char *def = two_dies ? "ultra" : "all";
      for (uint32_t k = 0; k < N(fleets); k++) if (!strcmp(fleets[k].name, def)) { fleet = &fleets[k]; break; }
   }
   plan = fleet->name; read_plan(fleet_text(fleet), plan); our_fans = fleet->fans;
   if (with_r2 && render && !two_dies && strcmp(plan, "ultra") && strcmp(plan, "dies")) read_plan(r2_plan_text, "with-r2");
   uint32_t chosen = 0; for (uint32_t i = 0; i < step_n; i++) { steps[i].left_out = !render && (strstr(steps[i].program->name, "render") || !strcmp(steps[i].program->name, "vk_gfx")); chosen += !steps[i].left_out; }
#else
   bool with_r2 = false;
   for (int i = 1; i < argc; i++) {
      const bool more = i + 1 < argc; const char *a = argv[i];
      if (!strcmp(a, "--list")) list = true; else if (!strcmp(a, "--after-recovery")) after = true; else if (!strcmp(a, "--yes")) yes = true; else if (!strcmp(a, "--with-r2")) with_r2 = true;
      else if (!strcmp(a, "--plan") && more) plan = argv[++i]; else if (!strcmp(a, "--resume") && more) resume = argv[++i]; else if (!strcmp(a, "--only") && more && only_n < N(only)) only[only_n++] = argv[++i];
      else { fputs(usage, stdout); return strcmp(a, "--help") && strcmp(a, "-h"); }
   }
   read_plan(plan ? read_file(plan, NULL) : plan_text, plan ? plan : "the plan"); if (plan) plan = "other"; else plan = "built-in";
   if (with_r2) read_plan(r2_plan_text, "with-r2");
   uint32_t chosen = 0; for (uint32_t i = 0; i < step_n; i++) { struct step *p = &steps[i]; p->left_out = only_n; for (uint32_t k = 0; k < only_n; k++) if (!strncmp(p->name, only[k], strlen(only[k]))) p->left_out = false; chosen += !p->left_out; }
#endif
   if (!chosen) DIE(FLEET_ ? "every step of this plan renders, so --no-render leaves nothing to do" : "no step begins like that; --list shows them");
   if (list) { for (uint32_t i = 0; i < step_n; i++) if (!steps[i].left_out) printf("%-32s %3.0f s  %s\n", steps[i].name, steps[i].seconds, steps[i].about); printf("%u steps, about %.0f min\n", chosen, ceil(left(0) / 60)); return 0; }

   { struct utsname u; uname(&u); snprintf(hidden[0], 64, "%.63s", u.nodename); hidden[0][strcspn(hidden[0], ".")] = 0; if (strcmp(user, "root")) snprintf(hidden[1], 64, "%s", user); read_line("/proc/device-tree/serial-number", hidden[2], 64); }
   read_line("/proc/device-tree/compatible", board, sizeof(board)); if (!strncmp(board, "apple,", 6)) memmove(board, board + 6, strlen(board + 6) + 1);
   need_user(); find_gpu(); find_clocks();
   for (uint32_t i = 0; i < step_n; i++) steps[i].uncleared = info.hal_generation >= 400 && !steps[i].any && (FLEET_ || !strncmp(steps[i].program->name, "litmus", 6)); /* the M6: "weak" is the strong barrier there, so every test of it would look good */
   const int one = socket(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0); struct sockaddr_un only_one = {.sun_family = AF_UNIX, .sun_path = "\0gpu-collect"};
#ifdef TEST
   if (getenv("FAKE_LOCK")) snprintf(only_one.sun_path + 1, 64, "%s", getenv("FAKE_LOCK"));
#endif
   if (bind(one, (const void *)&only_one, sizeof(only_one))) DIE("another " NAME " is running");
#ifdef FLEET
   busy = preflight(fleet);
   if (*unsupported) { /* a result of its own, with the chip and kernel in its file. No GPU work */
      open_files(NULL, plan); info_row(false, plan, busy); if (local) fclose(local); as_user(true); unlink(local_path); as_user(false);
      for (uint32_t i = 0; i < step_n; i++) if (!steps[i].left_out) { struct text t = {0}; add(&t, "{\"collect\":\"step\",\"step\":\"%s\",\"status\":\"refused\",\"at\":%.1f,\"why\":", steps[i].name, at()); add_string(&t, unsupported); add(&t, "}"); row(t.s, t.n); free(t.s); }
      end_row("unsupported", unsupported, 0, chosen, false); printf("VERDICT unsupported: no step can run on this chip (%s). Nothing was run.\nResults file, to be sent back: %s\n", unsupported, results_path); return 4;
   }
#else
   if (info.num_dies > 1) DIE("this chip has two dies, and most of these tests have never run on one. Use gpu-fleet, and only if you were asked to: fleet/TWO-DIES.md");
   open_log(after);
#endif
   int most = 0; for (uint32_t i = 0; i < step_n; i++) if (!steps[i].left_out && step_mb(&steps[i]) > most && step_mb(&steps[i]) < 1 << 20) most = step_mb(&steps[i]);
   const long mb = memory_mb(); if (mb < 900 + SPARE_MB) DIE("only %ld MB of memory are free, the tests need %d. Close some programs and try again.", mb, 900 + SPARE_MB);

   if (resume) read_old(resume);
   for (uint32_t i = 0; i < step_n && resume && !only_n; i++) {
      struct step *p = &steps[i]; if (p->done) p->left_out = true; else if (!p->status) continue;
      else if (!strcmp(p->status, "start") || !strcmp(p->status, "gpu_error") || !strcmp(p->status, "refused")) { p->left_out = true; printf("Not repeating \"%s\": it %s last time. To repeat it, add  --only \"%s\"\n", p->name, !strcmp(p->status, "start") ? "was cut off, perhaps by a crash" : !strcmp(p->status, "refused") ? "did not support this chip" : "upset the GPU", p->name); }
   }
   chosen = 0; for (uint32_t i = 0; i < step_n; i++) { chosen += !steps[i].left_out; traces |= !steps[i].left_out && !steps[i].uncleared && !(steps[i].r2 && !r2_allowed(&info)) && !(*raw_unsupported && !steps[i].program->external) && steps[i].program->traced; } if (!chosen) { printf("Nothing left to do in %s.\n", resume ? resume : "this plan"); return 0; }

   bool mains; int battery; power(&mains, &battery);
   bool loads = false; for (uint32_t i = 0; i < step_n; i++) loads |= !steps[i].left_out && (strstr(steps[i].command, "+load") || strstr(steps[i].command, " busy"));
   printf("%s%s%sGPU: G%u%c, %u cores. %u steps, %s %.0f min.\n\n", FLEET_ ? "Plan: " : "", FLEET_ ? plan : "", FLEET_ ? ". " : "", info.gpu_generation, (char)info.gpu_variant, info.num_cores_total, chosen, FLEET_ ? "up to" : "about", ceil(left(0) / 60));
   printf("WARNING: these tests give the GPU unusual work. It can hang or be reset. Then the screen may freeze, programs that\n"
          "use the GPU can crash and lose their work, and you may have to restart the Mac. Save your work first.\n"
          "You need not run this, and Ctrl-C stops it at any time.\n"
          "If the Mac freezes: wait two minutes. If it does not come back, hold the power button until it is off, start it again,\n"
          "and run no more of this test.\n"
          "The results are one text file: the Mac's model, its GPU and kernel version, battery and memory level, the measurements and messages\n"
          "of the GPU driver. No names, no serial number and none of your files. This program sends nothing anywhere%s.\n\n", FLEET_ ? ";\nwhoever runs it for you sends the file to whoever asked for the test" : "");
   if (!FLEET_) { printf("Programs using the GPU now: "); if (!other_users(true)) printf(root ? "none" : "cannot tell without sudo"); printf(".\n"); } /* a runner might copy the names */
   printf("Close what you can (browsers, games, videos) and leave the Mac alone until the end: other work %s.\n%s", FLEET_ ? "spoils the results" : "makes the times wrong",
      FLEET_ && loads ? "For part of the time every CPU core is kept busy and the Mac is slow. That is meant to be.\n" : "");
   if (!mains && !FLEET_) printf("The Mac runs on battery%s. Plug it in for better results.\n", battery < 20 ? ", which is nearly empty" : "");
   if (mb < most + SPARE_MB) printf("Only %ld MB of memory are free. Some steps need %d and will be left out unless you close some programs.\n", mb, most + SPARE_MB);
   if (!root) printf("Not started with sudo. Missing will be: %s, full fan speed, and which render ring was used.\n", access("/dev/kmsg", R_OK) ? "the kernel's messages" : "perhaps the kernel's messages");
   if (!root && traces && info.num_clusters_total >= 4) printf("On this chip that matters: without the kernel's trace, for which root is needed, the tests of renders in one ring prove nothing. Please use sudo.\n");
   if (kmsg >= 0 && !log_whole) printf("The kernel's log no longer reaches back to the start of this Mac. If the GPU has failed since then, restart the Mac first.\n");
   if (!yes) { if (!isatty(0)) DIE("nobody to ask; add --yes to start"); printf("\nPress Enter to start, Ctrl-C to leave. "); fflush(stdout); int c; while ((c = getchar()) != '\n') if (c == EOF) return FLEET_ ? 2 : 1; }

#ifdef FLEET
   const char *p = power_wait(BATTERY_START, "start"); if (p) DIE("%s", p); /* it may have gone since the first look, or while nobody pressed Enter */
#else
   busy = busy_percent();
#endif
   read_kernel(); if (kernel_error && !after) DIE("the GPU failed just now, before anything was run"); trouble = false; forget_kernel();
   if (our_fans && fans_held()) { our_fans = false; printf("Somebody has set the fans already; they stay as they are.\n"); }
   open_files(resume, plan); struct sigaction sa = {.sa_handler = on_signal}; static const int signals[] = {SIGINT, SIGTERM, SIGHUP, SIGQUIT}; for (uint32_t i = 0; i < N(signals); i++) sigaction(signals[i], &sa, NULL);
   signal(SIGPIPE, SIG_IGN); signal(SIGTSTP, SIG_IGN);
   as_user(true); snprintf(work, sizeof(work), "gpu-work-XXXXXX"); work_made = mkdtemp(work); if (work_made) { FMT(96, hw, "%s/hw", work); work_made = !mkdir(hw, 0700); } as_user(false); if (!work_made) DIE("cannot make a folder here: %s", strerror(errno));
   atexit(cleanup);
#ifdef FLEET
   run_end = at() + fleet->seconds;
#ifdef TEST
   if (getenv("FAKE_SECONDS")) run_end = at() + atof(getenv("FAKE_SECONDS"));
#endif
   start_guard(run_end - at() + GUARD_S, traces);
#else
   start_guard(0, traces);
#endif
   tracing = traces && trace_open(); if (root && traces && !tracing) printf("This kernel offers no trace of the GPU's queues%s.\n", info.num_clusters_total >= 4 ? "; the tests of renders in one ring will prove nothing" : "");
   info_row(fans(true), plan, busy); note(NAME " " BUILT);

   uint32_t n = 0, good = 0, bad = 0, refused = 0; bool broke = false; char why_end[200] = ""; putchar('\n');
   for (uint32_t i = 0; i < step_n && !stop; i++) {
      struct step *p = &steps[i]; if (p->left_out) continue;
      const char *raw_skip = *raw_unsupported && !p->program->external ? raw_unsupported : NULL;
      const char *r2_skip = p->r2 && !r2_allowed(&info) ? R2_BLOCKED : NULL;
      const char *skip = r2_skip ? r2_skip : p->uncleared ? UNCLEARED : raw_skip;
#ifdef FLEET
      const char *power_now = power_wait(BATTERY_GO_ON, "go on"); if (stop) break; if (kernel_error && !after) { broke = true; break; } if (power_now) { snprintf(why_end, sizeof(why_end), "%s", power_now); break; }
      if (!skip) skip = at() + p->seconds > run_end ? "no time left" : written > FILE_MAX ? "the results file is full" : NULL;
#endif
      const double rest = left(i); const struct step *failed = gate(i); const bool cannot = p->uncleared || r2_skip != NULL || raw_skip != NULL || (!skip && failed && !strcmp(failed->status, "refused")); FMT(320, why, "%s%s", skip ? skip : failed ? failed->command : memory_mb() < step_mb(p) + SPARE_MB ? "too little free memory" : "", !skip && failed ? cannot ? " is not supported on this chip" : " did not pass" : ""); printf("[%2u/%u, %s%.0f min left] %s (%s) ... ", ++n, chosen, FLEET_ ? "at most " : "", ceil(rest / 60), *p->about ? p->about : "step", p->command); fflush(stdout);
      if (*why) { struct text t = {0}; add(&t, "{\"collect\":\"step\",\"step\":\"%s\",\"status\":\"%s\",\"at\":%.1f,\"why\":", p->name, cannot ? "refused" : "skipped", at()); add_string(&t, why); add(&t, "}"); row(t.s, t.n); free(t.s); p->status = cannot ? "refused" : "skipped"; printf("%s: %s\n", cannot ? "not supported" : "skipped", why); refused += cannot; continue; }
      struct run r = {0}; const double t0 = at(); p->status = run_step(p, &r); p->done = !strcmp(p->status, "done"); good += p->done; refused += !strcmp(p->status, "refused"); const bool wrong = !p->done && strcmp(p->status, "refused") && strcmp(p->status, "skipped") && !r.stopped; bad += wrong;
      if (p->done) printf("ok, %u result%s, %.0f s\n", r.rows, r.rows == 1 ? "" : "s", at() - t0); else printf("%s: %s\n", !strcmp(p->status, "refused") ? "not supported on this chip" : !strcmp(p->status, "gpu_error") ? "GPU ERROR" : p->status, r.last);
      if (!strcmp(p->status, "gpu_error") && !after) { broke = true; break; }
      if (FLEET_ && wrong) { snprintf(why_end, sizeof(why_end), "\"%s\" %s", p->command, strcmp(p->status, "timeout") ? "failed" : "did not end in time"); break; } /* perhaps a GPU error that nobody reported */
   }
#ifdef TEST
   const int tenths = 5;
#else
   const int tenths = 70; /* the driver gives work up after five seconds */
#endif
   if (FLEET_ && !broke) { for (int i = 0; i < tenths; i++) { usleep(100000); read_kernel(); } broke = kernel_error; }
   bool all = good == chosen; if (broke) snprintf(why_end, sizeof(why_end), "the GPU failed or was reset"); else if (stop && !bad) snprintf(why_end, sizeof(why_end), "stopped by a signal"); else if (bad && !*why_end) snprintf(why_end, sizeof(why_end), "%u steps failed", bad);
   else if (!all && !*why_end) snprintf(why_end, sizeof(why_end), "%u of %u steps not supported on this chip, %u skipped", refused, chosen, chosen - good - refused);
   const char *verdict = broke || bad ? "fail" : stop ? "stopped" : *why_end && !all && n < chosen ? "stopped" : all ? "pass" : good ? "partial" : refused ? "unsupported" : "blocked"; /* a pass is a plan of which every step ran */
   if (FLEET_ && !strcmp(plan, "check") && !broke && !stop && good) { opens = true; for (uint32_t i = 0; i < step_n; i++) opens &= steps[i].done || (steps[i].optional && steps[i].status && !strcmp(steps[i].status, "refused")); }
   end_row(verdict, why_end, good, chosen, broke); cleanup();
   if (FLEET_) {
      printf("\nVERDICT %s: %u of %u steps done in %.1f minutes%s%s.\nResults file (send this one, not the .log): %s\n",
         verdict, good, chosen, at() / 60, *why_end ? "; " : "", why_end, results_path);
      if (!strcmp(verdict, "fail")) {
         printf("Run nothing more on this Mac. Please attach the results file to a GitHub issue:\n"
                "  gzip -k %s\n"
                "  https://github.com/aurora-silicon/aurora-gpu-probe/issues/new?template=probe-results.yml\n", results_path);
      } else {
         if (opens) printf("OPEN: the other plans may run on this Mac now.\n");
         else if (!strcmp(plan, "check")) printf("CLOSED: the other plans do not start after this.\n");
         printf("\nTo submit your results via GitHub:\n"
                "  gzip -k %s\n"
                "Then attach %s.gz at:\n"
                "  https://github.com/aurora-silicon/aurora-gpu-probe/issues/new?template=probe-results.yml\n",
                results_path, results_path);
      }
      static const char *const codes[] = {"pass", "fail", "blocked", "stopped", "unsupported", "partial"}; int code = 0; while (strcmp(codes[code], verdict)) code++;
      return code;
   }
   printf("\n%u of %u steps done in %.1f minutes. The results are in\n\n   %s\n\n", good, chosen, at() / 60, results_path);
   if (broke) printf("The GPU failed or was reset, so the rest was not run. The file is useful as it is: please send it.\nIf you want to go on: restart the Mac, then\n   sudo %s --resume %s\nThe step that failed is not repeated.\n", argv[0], results_path);
   else if (stop) printf("Stopped. To go on later:\n   sudo %s --resume %s\n", argv[0], results_path);
   else printf("Please send that file back. It holds measurements and the GPU model, no names and no serial number.\n");
   printf("%s holds messages of the GPU driver and of the tests. It stays with you.\n", local_path);
   return good == chosen ? 0 : 1;
}
