/* Stands between a program and the system and makes reading a file harder. Build: cc -shared -fPIC -O1 shim.c -o shim.so -ldl
 * Use: LD_PRELOAD=./shim.so HARD=mode program ...
 *   none      changes nothing, only counts
 *   short     a read gives at most a few times 4096 bytes
 *   odd       a read gives 1000 bytes less than it could
 *   again     every second read is interrupted first
 *   some      every 7th read fails with EIO
 *   all       every read fails with EIO
 *   end       every 5th read says that the file ends here
 *   dirty     fills the buffer with rubbish, waits, then reads: whoever still uses the buffer, or uses it too early, gets the rubbish
 *   plain     the file cannot be opened for direct reading
 *   cached    mincore says at random that everything or nothing is in memory
 *   nowhere   mincore says that nothing is in memory
 *   blind     mincore fails
 * At the end it says on stderr how often it was asked. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <unistd.h>

static atomic_long reads, spoiled, asked, refused, direct;

static int mode(const char *name) {
    const char *m = getenv("HARD");
    return m && !strcmp(m, name);
}

static ssize_t real_read(int fd, void *to, size_t n, off64_t at) {
    static ssize_t (*real)(int, void *, size_t, off64_t);
    if (!real) real = dlsym(RTLD_NEXT, "pread64");
    return real(fd, to, n, at);
}

static ssize_t hard_read(int fd, void *to, size_t n, off64_t at) {
    long i = atomic_fetch_add(&reads, 1);
    if (mode("again") && i % 2 == 0) { spoiled++; errno = EINTR; return -1; }
    if (mode("all") || (mode("some") && i % 7 == 6)) { spoiled++; errno = EIO; return -1; }
    if (mode("end") && i % 5 == 4) { spoiled++; return 0; }
    if (mode("short") && n > 4096) {
        size_t few = 4096 * (1 + i % 60);
        if (few < n) { spoiled++; n = few; }
    }
    if (mode("dirty")) {
        spoiled++;
        memset(to, 0x7f, n);
        usleep(500 + i % 7 * 500);
    }
    ssize_t got = real_read(fd, to, n, at);
    if (mode("odd") && got > 5000) { spoiled++; got -= 1000; }
    return got;
}

ssize_t pread64(int fd, void *to, size_t n, off64_t at) { return hard_read(fd, to, n, at); }
ssize_t pread(int fd, void *to, size_t n, off_t at) { return hard_read(fd, to, n, at); }

int mincore(void *start, size_t length, unsigned char *pages) {
    static int (*real)(void *, size_t, unsigned char *);
    if (!real) real = dlsym(RTLD_NEXT, "mincore");
    long i = atomic_fetch_add(&asked, 1);
    if (mode("blind")) { errno = EAGAIN; return -1; }
    if (mode("cached") || mode("nowhere")) {
        memset(pages, mode("cached") && (i * 2654435761u >> 13) % 2, (length + 4095) / 4096);
        return 0;
    }
    return real(start, length, pages);
}

int open64(const char *path, int flags, ...) {
    static int (*real)(const char *, int, ...);
    if (!real) real = dlsym(RTLD_NEXT, "open64");
    va_list rest;
    va_start(rest, flags);
    mode_t rights = flags & O_CREAT ? va_arg(rest, mode_t) : 0;
    va_end(rest);
    if (flags & O_DIRECT) {
        if (mode("plain")) { refused++; errno = EINVAL; return -1; }
        direct++;
    }
    return real(path, flags, rights);
}

__attribute__((destructor)) static void say(void) {
    dprintf(2, "shim: %ld reads, %ld of them spoiled, mincore asked %ld times, %ld direct opens, %ld refused\n", (long)reads, (long)spoiled,
            (long)asked, (long)direct, (long)refused);
}
