/* A stand-in for a test program, only in the build that `build.sh test` makes: fake <what> [n] */
#include <signal.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <unistd.h>
int fake_main(int argc, char **argv);
static void
kernel_says(const char *text) /* the fake program plays the kernel, too */
{ setrlimit(RLIMIT_FSIZE, &(struct rlimit){RLIM_INFINITY, RLIM_INFINITY}); FILE *f = fopen(getenv("FAKE_KMSG"), "a"); fprintf(f, "%s\n", text); fclose(f); }
int
fake_main(int argc, char **argv)
{
   const char *w = argc > 1 ? argv[1] : ""; const int n = argc > 2 ? atoi(argv[2]) : 3;
   for (int i = 0; i < n; i++) { printf("{\"driver\":\"none\",\"test\":\"fake\",\"n\":%d}\n", i); if (n < 1000) fflush(stdout); if (!strcmp(w, "slow")) sleep(1); }
   if (!strcmp(w, "endless")) for (;;) fputs("no end of line ", stdout);
   if (!strcmp(w, "shout")) for (;;) fputs("the same complaint again\n", stderr);
   if (!strcmp(w, "text")) printf("clear, no draw   ok: 0 of 4096 pixels wrong\n{\"test\":\"fake\",\"x\":nan}\n");
   if (!strcmp(w, "crash")) { printf("{\"test\":\"fake\",\"half"); fflush(stdout); abort(); }
   if (!strcmp(w, "hang")) for (;;) pause();
   if (!strcmp(w, "refuse")) { fprintf(stderr, "G15S, HAL100: a launch with its size in memory is not supported, so it was not run\n"); return 3; }
   if (!strncmp(w, "case", 4)) { const bool lost = !strcmp(w, "case_lost"), kick = !strcmp(w, "case_kick"), late = !strcmp(w, "case_late"); printf("G13G, an empty shader: kick %d, wait %d, GPU %s, 0 wrong results, first words 0 0 0 0\n", kick ? -22 : 0, kick ? -22 : late ? -62 : 0, lost ? "lost" : "ok"); return lost || kick || late; }
   if (!strcmp(w, "wrong")) { fprintf(stderr, "wrong pixels in /home/someone/x\n"); return 1; }
   if (!strcmp(w, "lost")) { fprintf(stderr, "GPU work failed: -62, status 1 error -110\n"); return 1; }
   if (!strcmp(w, "write")) { FILE *f = fopen("stray", "w"); if (f && fputs("x", f) >= 0 && !fclose(f)) { fprintf(stderr, "wrote a file\n"); return 1; } }
   if (!strcmp(w, "env")) { fprintf(stderr, "memory score %d\n", ({ int v = 0; FILE *f = fopen("/proc/self/oom_score_adj", "r"); fscanf(f, "%d", &v); v; })); return 1; }
   if (!strcmp(w, "say")) { kernel_says(getenv("FAKE_SAY")); usleep(300000); }
   if (!strcmp(w, "late") || !strcmp(w, "wrong_late")) { if (!fork()) { setsid(); close(1); close(2); usleep(700000); kernel_says("3,8,2,-;drm_aurora 206400000.gpu: GPU work of a client failed (ETIMEDOUT)"); _exit(0); } return *w == 'w'; }
   if (!strcmp(w, "unplug")) { FILE *f = (setrlimit(RLIMIT_FSIZE, &(struct rlimit){RLIM_INFINITY, RLIM_INFINITY}), fopen(getenv("FAKE_AC"), "w")); fputs("0\n", f); fclose(f); }
   if (!strcmp(w, "kernel")) { char b[400]; snprintf(b, sizeof(b), "6,1,2,-;aurora-sep: some fault elsewhere\n SUBSYSTEM=x\n3,5,6,-;drm_aurora 206400000.gpu: GPU recovery: 3 commands in flight for C02ABCDEF123 on %s", getenv("FAKE_HOST")); kernel_says(b); sleep(1); }
   return 0;
}
