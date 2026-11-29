// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: GPL-3.0-or-later
// macOS (force-included by CMakeLists.txt, as gpu/platform/win32/include/bbport_win32.h is on
// Windows): the Linux interfaces bine-ps4 uses, under their Linux names. Implementations in
// gpu/platform/macos/posix_macos.c. Written from bloodborne-runtime's src/platform.{c,h} by Pablo
// Souza (GPL-2.0-or-later there), licensed here under MPL-2.0 by its author.
#pragma once
#if defined(__APPLE__)
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

/* struct stat's times: st_atim/st_mtim/st_ctim are st_atimespec/... here. */
#define st_atim st_atimespec
#define st_mtim st_mtimespec
#define st_ctim st_ctimespec

/* No adaptive mutexes on macOS: a normal one (runtime_mutex.c still spins in user space first). */
#ifndef PTHREAD_MUTEX_ADAPTIVE_NP
#define PTHREAD_MUTEX_ADAPTIVE_NP PTHREAD_MUTEX_NORMAL
#endif
#ifndef PTHREAD_RECURSIVE_MUTEX_INITIALIZER_NP
#define PTHREAD_RECURSIVE_MUTEX_INITIALIZER_NP PTHREAD_RECURSIVE_MUTEX_INITIALIZER
#endif
#ifndef CLOCK_REALTIME_COARSE
#define CLOCK_REALTIME_COARSE CLOCK_REALTIME
#endif
#ifndef CLOCK_MONOTONIC_COARSE
#define CLOCK_MONOTONIC_COARSE CLOCK_MONOTONIC
#endif
#ifndef CLOCK_BOOTTIME
#define CLOCK_BOOTTIME CLOCK_MONOTONIC
#endif
#ifndef TIMER_ABSTIME
#define TIMER_ABSTIME 1
#endif

/* memfd_create: a shared memory object unlinked at once. Seals do not exist here: F_ADD_SEALS is
 * Linux's number, which fcntl refuses (EINVAL); callers ignore its result. */
#define MFD_CLOEXEC 0x0001U
#define MFD_ALLOW_SEALING 0x0002U
#define F_ADD_SEALS 1033
#define F_SEAL_SEAL 0x0001
#define F_SEAL_SHRINK 0x0002
#define F_SEAL_GROW 0x0004
#define F_SEAL_WRITE 0x0008

/* fallocate: only PUNCH_HOLE|KEEP_SIZE, which zeroes the range (macOS cannot release the pages of a
 * shared memory object; the contents are what matters to the callers). */
#define FALLOC_FL_KEEP_SIZE 0x01
#define FALLOC_FL_PUNCH_HOLE 0x02

/* MAP_FIXED_NOREPLACE: the address as a hint, refused (EEXIST) when the kernel put it elsewhere.
 * A bit macOS's mmap does not use; mmap is bine_mmap from here on. */
#define MAP_FIXED_NOREPLACE 0x100000
#define mmap bine_mmap

/* getrusage(RUSAGE_THREAD): the calling thread's times from Mach; getrusage is bine_getrusage. */
#define RUSAGE_THREAD 1
#define getrusage bine_getrusage

#define GRND_NONBLOCK 0x0001
#define GRND_RANDOM 0x0002

#ifdef __cplusplus
extern "C" {
#endif
void *bine_mmap(void *address, size_t size, int prot, int flags, int fd, off_t offset);
int bine_getrusage(int who, struct rusage *usage);
int memfd_create(const char *name, unsigned int flags);
int fallocate(int fd, int mode, off_t offset, off_t length);
pid_t gettid(void);
ssize_t process_vm_readv(pid_t pid, const struct iovec *local, unsigned long local_count,
                         const struct iovec *remote, unsigned long remote_count, unsigned long flags);
ssize_t process_vm_writev(pid_t pid, const struct iovec *local, unsigned long local_count,
                          const struct iovec *remote, unsigned long remote_count, unsigned long flags);
ssize_t getrandom(void *buffer, size_t size, unsigned int flags);
int clock_nanosleep(clockid_t clock, int flags, const struct timespec *request, struct timespec *remain);
/* Condition variables take CLOCK_REALTIME deadlines only (runtime.h's RUNTIME_COND_CLOCK). */
int pthread_condattr_setclock(pthread_condattr_t *attr, clockid_t clock);
/* Timed locks (CLOCK_REALTIME deadlines, as POSIX). */
int pthread_mutex_timedlock(pthread_mutex_t *mutex, const struct timespec *deadline);
int pthread_rwlock_timedrdlock(pthread_rwlock_t *lock, const struct timespec *deadline);
int pthread_rwlock_timedwrlock(pthread_rwlock_t *lock, const struct timespec *deadline);
/* A thread's stack in a pthread_attr_t (pthread_attr_getstack reads it). */
int pthread_getattr_np(pthread_t thread, pthread_attr_t *attr);
#ifdef __cplusplus
}
/* Linux's two-argument pthread_setname_np: macOS names only the calling thread. */
inline int pthread_setname_np(pthread_t thread, const char *name) {
    return pthread_equal(thread, pthread_self()) ? ::pthread_setname_np(name) : 0;
}
/* Linux's mincore takes unsigned char *. */
inline int mincore(void *address, size_t size, unsigned char *vector) {
    return ::mincore(address, size, reinterpret_cast<char *>(vector));
}
#endif
#endif
