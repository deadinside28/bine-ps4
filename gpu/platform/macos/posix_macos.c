// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: GPL-3.0-or-later
// macOS: the Linux interfaces of gpu/platform/macos/include/bine_macos.h. Written from
// bloodborne-runtime's src/platform.c by Pablo Souza (GPL-2.0-or-later there), licensed here under
// MPL-2.0 by its author.
#include <errno.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/random.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>
#undef mmap
#undef getrusage

void *bine_mmap(void *address, size_t size, int prot, int flags, int fd, off_t offset) {
    if (!(flags & MAP_FIXED_NOREPLACE)) return mmap(address, size, prot, flags, fd, offset);
    void *p = mmap(address, size, prot, flags & ~(MAP_FIXED_NOREPLACE | MAP_FIXED), fd, offset);
    if (p != MAP_FAILED && p != address) {
        munmap(p, size);
        errno = EEXIST;
        return MAP_FAILED;
    }
    return p;
}

int bine_getrusage(int who, struct rusage *usage) {
    if (who != RUSAGE_THREAD) return getrusage(who, usage);
    memset(usage, 0, sizeof(*usage));
    mach_port_t thread = mach_thread_self();
    thread_basic_info_data_t info;
    mach_msg_type_number_t count = THREAD_BASIC_INFO_COUNT;
    const kern_return_t kr = thread_info(thread, THREAD_BASIC_INFO, (thread_info_t)&info, &count);
    mach_port_deallocate(mach_task_self(), thread);
    if (kr != KERN_SUCCESS) {
        errno = EINVAL;
        return -1;
    }
    usage->ru_utime.tv_sec = info.user_time.seconds;
    usage->ru_utime.tv_usec = info.user_time.microseconds;
    usage->ru_stime.tv_sec = info.system_time.seconds;
    usage->ru_stime.tv_usec = info.system_time.microseconds;
    return 0;
}

int memfd_create(const char *name, unsigned int flags) {
    (void)name;
    static atomic_uint counter;
    char object[32]; /* PSHMNAMLEN is 31 */
    for (int tries = 0; tries < 64; ++tries) {
        snprintf(object, sizeof(object), "/bine.%d.%u", (int)getpid(), atomic_fetch_add(&counter, 1));
        const int fd = shm_open(object, O_RDWR | O_CREAT | O_EXCL, 0600);
        if (fd < 0) {
            if (errno == EEXIST) continue;
            return -1;
        }
        shm_unlink(object);
        if (flags & MFD_CLOEXEC) fcntl(fd, F_SETFD, FD_CLOEXEC);
        return fd;
    }
    errno = EEXIST;
    return -1;
}

int fallocate(int fd, int mode, off_t offset, off_t length) {
    if (!(mode & FALLOC_FL_PUNCH_HOLE)) {
        errno = EOPNOTSUPP;
        return -1;
    }
    if (length <= 0) return 0;
    const off_t page = (off_t)getpagesize();
    const off_t start = offset & ~(page - 1), end = offset + length;
    void *view = mmap(NULL, (size_t)(end - start), PROT_READ | PROT_WRITE, MAP_SHARED, fd, start);
    if (view == MAP_FAILED) return -1;
    memset((char *)view + (offset - start), 0, (size_t)length);
    munmap(view, (size_t)(end - start));
    return 0;
}

pid_t gettid(void) {
    uint64_t tid = 0;
    pthread_threadid_np(NULL, &tid);
    return (pid_t)tid;
}

/* This process only (the callers read their own memory, failing softly where it is unmapped). */
static ssize_t copy_vm(pid_t pid, const struct iovec *local, unsigned long local_count,
                       const struct iovec *remote, unsigned long remote_count, int write) {
    if (pid != getpid()) {
        errno = EPERM;
        return -1;
    }
    ssize_t done = 0;
    unsigned long li = 0;
    size_t loff = 0;
    for (unsigned long ri = 0; ri < remote_count && li < local_count; ++ri) {
        size_t roff = 0;
        while (roff < remote[ri].iov_len && li < local_count) {
            size_t n = remote[ri].iov_len - roff;
            if (n > local[li].iov_len - loff) n = local[li].iov_len - loff;
            const mach_vm_address_t raddr = (mach_vm_address_t)(uintptr_t)remote[ri].iov_base + roff;
            char *laddr = (char *)local[li].iov_base + loff;
            kern_return_t kr;
            if (write) {
                kr = mach_vm_write(mach_task_self(), raddr, (vm_offset_t)laddr, (mach_msg_type_number_t)n);
            } else {
                mach_vm_size_t got = 0;
                kr = mach_vm_read_overwrite(mach_task_self(), raddr, n, (mach_vm_address_t)(uintptr_t)laddr, &got);
                if (kr == KERN_SUCCESS) n = (size_t)got;
            }
            if (kr != KERN_SUCCESS) {
                if (done) return done;
                errno = EFAULT;
                return -1;
            }
            done += (ssize_t)n;
            roff += n;
            loff += n;
            if (loff == local[li].iov_len) {
                ++li;
                loff = 0;
            }
        }
    }
    return done;
}
ssize_t process_vm_readv(pid_t pid, const struct iovec *local, unsigned long local_count,
                         const struct iovec *remote, unsigned long remote_count, unsigned long flags) {
    (void)flags;
    return copy_vm(pid, local, local_count, remote, remote_count, 0);
}
ssize_t process_vm_writev(pid_t pid, const struct iovec *local, unsigned long local_count,
                          const struct iovec *remote, unsigned long remote_count, unsigned long flags) {
    (void)flags;
    return copy_vm(pid, local, local_count, remote, remote_count, 1);
}

ssize_t getrandom(void *buffer, size_t size, unsigned int flags) {
    (void)flags;
    size_t done = 0;
    while (done < size) {
        const size_t n = size - done > 256 ? 256 : size - done;
        if (getentropy((char *)buffer + done, n)) return done ? (ssize_t)done : -1;
        done += n;
    }
    return (ssize_t)done;
}

int clock_nanosleep(clockid_t clock, int flags, const struct timespec *request, struct timespec *remain) {
    struct timespec wait = *request;
    if (flags & TIMER_ABSTIME) {
        struct timespec now;
        if (clock_gettime(clock, &now)) return errno;
        long long ns = (long long)(request->tv_sec - now.tv_sec) * 1000000000LL + (request->tv_nsec - now.tv_nsec);
        if (ns <= 0) return 0;
        wait.tv_sec = (time_t)(ns / 1000000000LL);
        wait.tv_nsec = (long)(ns % 1000000000LL);
        remain = NULL;
    }
    return nanosleep(&wait, remain) ? errno : 0;
}

int pthread_condattr_setclock(pthread_condattr_t *attr, clockid_t clock) {
    (void)attr;
    return clock == CLOCK_REALTIME ? 0 : EINVAL;
}

/* A deadline passed (CLOCK_REALTIME). */
static int passed(const struct timespec *deadline) {
    struct timespec now;
    clock_gettime(CLOCK_REALTIME, &now);
    return now.tv_sec > deadline->tv_sec || (now.tv_sec == deadline->tv_sec && now.tv_nsec >= deadline->tv_nsec);
}
#define TIMED_LOCK(try_lock)                                                                        \
    for (unsigned spins = 0;; ++spins) {                                                            \
        const int e = try_lock;                                                                     \
        if (e != EBUSY) return e;                                                                   \
        if (passed(deadline)) return ETIMEDOUT;                                                     \
        if (spins < 64) sched_yield();                                                              \
        else {                                                                                      \
            const struct timespec pause = {0, 50000};                                               \
            nanosleep(&pause, NULL);                                                                \
        }                                                                                           \
    }
int pthread_mutex_timedlock(pthread_mutex_t *mutex, const struct timespec *deadline) {
    TIMED_LOCK(pthread_mutex_trylock(mutex))
}
int pthread_rwlock_timedrdlock(pthread_rwlock_t *lock, const struct timespec *deadline) {
    TIMED_LOCK(pthread_rwlock_tryrdlock(lock))
}
int pthread_rwlock_timedwrlock(pthread_rwlock_t *lock, const struct timespec *deadline) {
    TIMED_LOCK(pthread_rwlock_trywrlock(lock))
}

int pthread_getattr_np(pthread_t thread, pthread_attr_t *attr) {
    const int e = pthread_attr_init(attr);
    if (e) return e;
    char *top = (char *)pthread_get_stackaddr_np(thread);
    const size_t size = pthread_get_stacksize_np(thread);
    return pthread_attr_setstack(attr, top - size, size);
}
