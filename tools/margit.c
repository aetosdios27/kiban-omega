// Linux-only process-local fault injector for the single-threaded probe.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <sys/syscall.h>
#include <unistd.h>

static atomic_int calls;
static int fault(char op) {
  int n = atomic_fetch_add(&calls, 1) + 1;
  syscall(SYS_write, 2, &op, 1);
  int target = atoi(getenv("FAIL_AT"));
  if (!target || n < target || (n > target && !atoi(getenv("STICKY"))))
    return 0;
  errno = atoi(getenv("ERR"));
  if (!errno && op != 'w' && op != 'p')
    return 0;
  return 1;
}
int fdatasync(int fd) { return fault('d') ? -1 : syscall(SYS_fdatasync, fd); }
int fsync(int fd) { return fault('s') ? -1 : syscall(SYS_fsync, fd); }
int rename(const char *a, const char *b) {
  return fault('r') ? -1 : syscall(SYS_renameat, AT_FDCWD, a, AT_FDCWD, b);
}
static size_t partial(size_t n) { return n > 1 ? n / 2 : n; }
ssize_t write(int fd, const void *p, size_t n) {
  if (fd > 2 && fault('w')) {
    if (errno)
      return -1;
    n = partial(n);
  }
  return syscall(SYS_write, fd, p, n);
}
ssize_t pwrite64(int fd, const void *p, size_t n, off64_t off) {
  if (fault('p')) {
    if (errno)
      return -1;
    n = partial(n);
  }
  return syscall(SYS_pwrite64, fd, p, n, off);
}
