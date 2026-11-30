// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
/* BB_WRITE_TRAP=address[:size] (diagnostics, off by default): page protection on a guest range
 * instead of a hardware watchpoint. A hardware watchpoint stops every thread on each store, and
 * some races disappear under it; here a store faults, the handler logs the instruction, its
 * registers and the game's call chain, makes the page writable for that one instruction (the trap
 * flag) and protects it again. Other threads keep running.
 *
 * BB_WRITE_TRAP_DUMP=reg+offset,... prints a qword at each place for every first store and every
 * large value (for example rbx+0xa0,rbx+0x90: the object behind the storing caller, whose rbx the
 * sender functions leave untouched).
 *
 * The log is bounded: every instruction that stores into the watched range is named once, with a
 * count, and a store that leaves a large value there prints that value, the pre-store registers,
 * the object dump and the call chain. Stores elsewhere in the same page are only counted. */
#define _GNU_SOURCE
#include <fcntl.h>
#include "gpu/common/guest_layout.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "runtime_env.h"

/* Linux: /proc/self/task, raw syscalls and the trap flag on the host CPU. Elsewhere unavailable. */
#if !defined(_WIN32) && !defined(__APPLE__)
#include <errno.h>
#include <pthread.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <ucontext.h>

#define TRAP_UNIQUE 256
#define TRAP_STEPS 256
#define TRAP_BIG_LOGS 16
#define TRAP_DUMPS 8
#define GUEST_BASE BINE_IMAGE_BASE

/* The registers a store leaves behind; the sender functions keep rbx (the caller's object) and the
 * argument registers as they were, so a store into the queue names the caller's object. */
struct Regsnap {
    greg_t rax, rbx, rcx, rdx, rsi, rdi, rbp, r8, r9, r12, r13, r14, r15;
};
static const char *const reg_names[13] = {"rax", "rbx", "rcx", "rdx", "rsi",  "rdi", "rbp",
                                          "r8",  "r9",  "r12", "r13", "r14", "r15"};
static greg_t reg_get(const struct Regsnap *r, int index) {
    const greg_t values[13] = {r->rax, r->rbx, r->rcx, r->rdx, r->rsi, r->rdi, r->rbp,
                               r->r8,  r->r9,  r->r12, r->r13, r->r14, r->r15};
    return values[index];
}

static uintptr_t trap_lo, trap_hi, trap_addr;
static size_t trap_size;
static _Atomic(int) trap_armed;
static _Atomic(int) arm_retrying;
static int page_mode; /* BB_WRITE_TRAP_PAGE: name every store site in the page, not only the range */
static struct sigaction trap_previous;
static long page_bytes;
static uint64_t arm_ms;
#define TRAP_ARM_WAIT_MS 120000 /* the game maps its GPU rings a second or two into the run */

struct Site {
    _Atomic(uintptr_t) rip;
    _Atomic(uint64_t) count;
};
static struct Site sites[TRAP_UNIQUE];
static _Atomic(uint64_t) site_slots;
static _Atomic(int) site_full_logged;
static _Atomic(uint64_t) big_logs;
static _Atomic(uint64_t) watched_stores;
static _Atomic(uint64_t) page_stores;

struct Step {
    _Atomic(pid_t) tid;
    uintptr_t rip;
    uintptr_t store_address;
    uint32_t before;
    int site_new;
    struct Regsnap pre;
};
static struct Step steps[TRAP_STEPS];

struct Dump {
    int reg; /* -1: an absolute address */
    long offset;
    long offset2; /* a qword read at reg+offset is the base of the second read */
    int indirect;
};
static struct Dump dumps[TRAP_DUMPS];
static int dump_count;

/* The runtime's view of guest memory: the host backing copy (the same path the GPU layer's own
 * ReadGuest uses), for pages the CPU may not touch at this moment (GPU-tracked, PROT_NONE). */
int runtime_memory_vma_info(uintptr_t address, int *prot, int *type, uintptr_t *end);
void runtime_memory_read_backing(uintptr_t address, void *data, uint64_t size);

/* Signal-safe: a fixed buffer and write(2). */
static void say(const char *text) {
    ssize_t n = write(2, text, strlen(text));
    (void)n;
}

static uint64_t now_ms(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts)) return 0;
    return (uint64_t)ts.tv_sec * 1000 + (uint64_t)ts.tv_nsec / 1000000;
}

/* The thread's name (the game names its threads), read with syscalls only. */
static void say_thread(pid_t tid) {
    char path[64], name[32];
    int at = snprintf(path, sizeof(path), "/proc/self/task/%d/comm", (int)tid);
    if (at <= 0 || (size_t)at >= sizeof(path)) return;
    int fd = (int)syscall(SYS_openat, AT_FDCWD, path, O_RDONLY | O_CLOEXEC, 0);
    if (fd < 0) return;
    ssize_t n = syscall(SYS_read, fd, name, sizeof(name) - 1);
    syscall(SYS_close, fd);
    if (n <= 0) return;
    for (ssize_t i = 0; i < n; ++i)
        if (name[i] == '\n') name[i] = 0;
    name[n] = 0;
    char line[96];
    snprintf(line, sizeof(line), " tid %d (%s)", (int)tid, name);
    say(line);
}

/* A qword at a place the trapped store's registers point to, read safely (a broken value cannot
 * fault the handler). 1: a direct read, 2: through the guest backing copy, 0: nowhere. */
static int safe_qword(uintptr_t address, uint64_t *value) {
    struct iovec local = {value, sizeof(*value)}, remote = {(void *)address, sizeof(*value)};
    if (process_vm_readv(getpid(), &local, 1, &remote, 1, 0) == (ssize_t)sizeof(*value)) return 1;
    int prot = 0, type = 0;
    uintptr_t end = 0;
    if (!runtime_memory_vma_info(address, &prot, &type, &end) || end < address + sizeof(*value))
        return 0;
    runtime_memory_read_backing(address, value, sizeof(*value));
    return 2;
}

static void say_dump(const struct Regsnap *regs) {
    if (!dump_count) return;
    char line[512];
    size_t at = (size_t)snprintf(line, sizeof(line), "Write trap: dump");
    for (int i = 0; i < dump_count && at + 48 < sizeof(line); ++i) {
        const uintptr_t base =
            dumps[i].reg < 0 ? 0 : (uintptr_t)reg_get(regs, dumps[i].reg);
        const uintptr_t address = base + (uintptr_t)dumps[i].offset;
        uint64_t value = 0;
        const int how = safe_qword(address, &value);
        if (!how)
            at += (size_t)snprintf(line + at, sizeof(line) - at, " %#llx=?",
                                   (unsigned long long)address);
        else if (!dumps[i].indirect)
            at += (size_t)snprintf(line + at, sizeof(line) - at, " %#llx%c%#llx",
                                   (unsigned long long)address, how == 1 ? '=' : '~',
                                   (unsigned long long)value);
        else {
            const uintptr_t second = (uintptr_t)value + (uintptr_t)dumps[i].offset2;
            uint64_t final = 0;
            const int how2 = safe_qword(second, &final);
            at += (size_t)snprintf(line + at, sizeof(line) - at, " %#llx%c%#llx->%#llx%c%#llx",
                                   (unsigned long long)address, how == 1 ? '=' : '~',
                                   (unsigned long long)value, (unsigned long long)second,
                                   how2 == 1 ? '=' : '~', (unsigned long long)final);
        }
    }
    snprintf(line + at, sizeof(line) - at, "\n");
    say(line);
}

/* The game's call chain along rbp, read with process_vm_readv (a broken chain cannot fault). */
static void say_calls(uintptr_t rbp) {
    char line[512];
    size_t at = (size_t)snprintf(line, sizeof(line), "Write trap: calls:");
    for (int i = 0; i < 16 && rbp && at + 24 < sizeof(line); ++i) {
        uintptr_t frame[2] = {0, 0};
        struct iovec local = {frame, sizeof(frame)}, remote = {(void *)rbp, sizeof(frame)};
        if (process_vm_readv(getpid(), &local, 1, &remote, 1, 0) != (ssize_t)sizeof(frame)) break;
        if (frame[1] - GUEST_BASE >= 0x10000000) break;
        at += (size_t)snprintf(line + at, sizeof(line) - at, " 0x%lx",
                               (unsigned long)(frame[1] - GUEST_BASE));
        if (frame[0] <= rbp) break;
        rbp = frame[0];
    }
    snprintf(line + at, sizeof(line) - at, "\n");
    say(line);
}

static void chain_trap(int sig, siginfo_t *info, void *context) {
    if (trap_previous.sa_flags & SA_SIGINFO) {
        if (trap_previous.sa_sigaction) {
            trap_previous.sa_sigaction(sig, info, context);
            return;
        }
    } else if (trap_previous.sa_handler != SIG_DFL && trap_previous.sa_handler != SIG_IGN &&
               trap_previous.sa_handler) {
        trap_previous.sa_handler(sig);
        return;
    }
    /* Nobody owns this trap: it is not a single step we armed (a guest int3, a step we lost).
     * Name it before the default action kills the process. */
    const ucontext_t *uc = context;
    char line[192];
    snprintf(line, sizeof(line),
             "Write trap: unexpected SIGTRAP rip=%#llx trap flag=%d at %llu ms",
             (unsigned long long)uc->uc_mcontext.gregs[REG_RIP],
             (uc->uc_mcontext.gregs[REG_EFL] & 0x100) != 0,
             (unsigned long long)(now_ms() - arm_ms));
    say(line);
    say_thread((pid_t)syscall(SYS_gettid));
    say("\n");
    signal(SIGTRAP, SIG_DFL);
    raise(SIGTRAP);
}

/* One slot per thread that is between its faulting store and the single-step trap. A plain search
 * for a free slot is not enough: two threads may pick the same one, and the loser's step then finds
 * another thread's tid and kills the process. Claim it with a compare-and-swap. */
static int claim_step(pid_t tid) {
    for (;;) {
        int free_slot = -1;
        for (int i = 0; i < TRAP_STEPS; ++i) {
            const pid_t owner = __atomic_load_n(&steps[i].tid, __ATOMIC_ACQUIRE);
            if (owner == tid) return i;
            if (owner == 0 && free_slot < 0) free_slot = i;
        }
        if (free_slot < 0) return -1;
        pid_t expected = 0;
        if (__atomic_compare_exchange_n(&steps[free_slot].tid, &expected, tid, 0,
                                        __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
            return free_slot;
    }
}

static void on_step_trap(int sig, siginfo_t *info, void *context) {
    (void)sig;
    (void)info;
    const pid_t tid = (pid_t)syscall(SYS_gettid);
    for (int i = 0; i < TRAP_STEPS; ++i) {
        if (__atomic_load_n(&steps[i].tid, __ATOMIC_ACQUIRE) != tid) continue;
        ucontext_t *uc = context;
        /* The slot is released below and another thread may claim it at once: take every field
         * this log needs first. */
        const uintptr_t rip = steps[i].rip;
        const uintptr_t store_address = steps[i].store_address;
        const int site_new = steps[i].site_new;
        const uint32_t before = steps[i].before;
        const struct Regsnap pre = steps[i].pre;
        uc->uc_mcontext.gregs[REG_EFL] &= ~0x100;
        mprotect((void *)trap_lo, (size_t)(trap_hi - trap_lo), PROT_READ);
        __atomic_store_n(&steps[i].tid, 0, __ATOMIC_RELEASE);
        uint64_t field = 0;
        if (trap_size >= 8)
            field = *(volatile uint64_t *)(uintptr_t)trap_addr;
        else
            field = *(volatile uint32_t *)(uintptr_t)trap_addr;
        if (field >= 0x1000 && !page_mode &&
            __atomic_fetch_add(&big_logs, 1, __ATOMIC_RELAXED) < TRAP_BIG_LOGS) {
            char line[320];
            snprintf(line, sizeof(line),
                     "Write trap: BIG value %#llx (was %#x) at %#llx, stored by rip %#llx "
                     "(guest+%#llx) at %llu ms (watched %llu, page %llu stores)",
                     (unsigned long long)field, before,
                     (unsigned long long)trap_addr, (unsigned long long)rip,
                     (unsigned long long)(rip - GUEST_BASE),
                     (unsigned long long)(now_ms() - arm_ms),
                     (unsigned long long)__atomic_load_n(&watched_stores, __ATOMIC_RELAXED),
                     (unsigned long long)__atomic_load_n(&page_stores, __ATOMIC_RELAXED));
            say(line);
            say_thread(tid);
            say("\n");
            say_dump(&pre);
            say_calls((uintptr_t)pre.rbp);
        }
        if (page_mode && site_new) {
            /* The store has run; the page is read-only again, so read the bytes it left at the
             * store address (bounded to this page, and '?' if they cannot be read). */
            uint64_t stored = 0;
            char value[32] = "?";
            const size_t room = (size_t)(trap_hi - store_address);
            if (room >= 8 && safe_qword(store_address, &stored)) snprintf(value, sizeof value, "%#llx", (unsigned long long)stored);
            char line[256];
            snprintf(line, sizeof(line),
                     "Write trap: page store at %#llx = %s by rip %#llx (guest+%#llx) at %llu ms",
                     (unsigned long long)store_address, value,
                     (unsigned long long)rip, (unsigned long long)(rip - GUEST_BASE),
                     (unsigned long long)(now_ms() - arm_ms));
            say(line);
            say_thread(tid);
            say("\n");
        }
        return;
    }
    chain_trap(sig, info, context);
}

static long page_size_now(void) {
    static long size;
    if (!size) size = sysconf(_SC_PAGESIZE);
    return size ? size : 4096;
}

/* "rbx+0xa0,r12+0x98,0x800e180e4,r15+0xf0@+0x28": a register plus an offset, or an absolute
 * address; "@+off" reads a qword at that place and then a qword at the value+off. */
static void parse_dumps(const char *spec) {
    const char *p = spec;
    while (p && *p && dump_count < TRAP_DUMPS) {
        while (*p == ',' || *p == ' ') ++p;
        if (!*p) break;
        const char *end = p;
        while (*end && *end != ',') ++end;
        const char *at_sign = NULL, *plus = NULL;
        for (const char *q = p; q < end; ++q) {
            if (*q == '@') at_sign = q;
            else if ((*q == '+' || *q == '-') && !(at_sign && q > at_sign)) plus = q;
        }
        const char *first_end = at_sign ? at_sign : end;
        int reg = -1;
        long offset = 0, offset2 = 0;
        if (plus) {
            const size_t len = (size_t)(plus - p);
            for (int i = 0; i < 13; ++i)
                if (strlen(reg_names[i]) == len && !strncmp(p, reg_names[i], len)) reg = i;
            if (reg >= 0) offset = (long)strtoll(plus, NULL, 0);
        }
        if (reg < 0) {
            char text[32];
            const size_t len = (size_t)(first_end - p);
            if (len >= sizeof(text)) return;
            memcpy(text, p, len);
            text[len] = 0;
            offset = (long)strtoll(text, NULL, 0);
        }
        if (at_sign) offset2 = (long)strtoll(at_sign + 1, NULL, 0);
        if (reg >= 0 || offset) {
            dumps[dump_count].reg = reg;
            dumps[dump_count].offset = offset;
            dumps[dump_count].offset2 = offset2;
            dumps[dump_count].indirect = at_sign != NULL;
            ++dump_count;
        }
        p = end;
    }
    if (dump_count) {
        char line[128];
        snprintf(line, sizeof(line), "Write trap: %d dump place(s) per store\n", dump_count);
        say(line);
    }
}

/* The arm can come before the game maps its GPU rings (the trap address is a heap slot that does
 * not exist at start): keep the handler installed and retry the protection until the page appears. */
static void *arm_retry_thread(void *unused) {
    (void)unused;
    for (;;) {
        struct timespec pause = {0, 2 * 1000 * 1000};
        nanosleep(&pause, NULL);
        /* Publish the arm before the page turns read-only: a store that faults right after
         * mprotect must be handled as ours, never as an ordinary guest fault. */
        __atomic_store_n(&trap_armed, 1, __ATOMIC_RELEASE);
        if (mprotect((void *)trap_lo, (size_t)(trap_hi - trap_lo), PROT_READ) == 0) {
            printf("Write trap: %#llx+%zu armed after %llu ms (pages %#llx..%#llx)\n",
                   (unsigned long long)trap_addr, trap_size,
                   (unsigned long long)(now_ms() - arm_ms), (unsigned long long)trap_lo,
                   (unsigned long long)trap_hi);
            fflush(stdout);
            return NULL;
        }
        __atomic_store_n(&trap_armed, 0, __ATOMIC_RELEASE);
        if (now_ms() - arm_ms > TRAP_ARM_WAIT_MS) {
            printf("Write trap: %#llx never became mapped, giving up\n",
                   (unsigned long long)trap_addr);
            fflush(stdout);
            sigaction(SIGTRAP, &trap_previous, NULL);
            __atomic_store_n(&arm_retrying, 0, __ATOMIC_RELEASE);
            return NULL;
        }
    }
}

void runtime_write_trap_arm(const char *spec) {
    if (!spec || !*spec || __atomic_load_n(&trap_armed, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&arm_retrying, __ATOMIC_ACQUIRE))
        return;
    char *end = NULL;
    const uintptr_t address = (uintptr_t)strtoull(spec, &end, 0);
    uint64_t size = (end && *end == ':') ? strtoull(end + 1, NULL, 0) : 4;
    if (!address) return;
    if (!size) size = 4;
    if (size > 8) size = 8;
    const char *dump = bb_env("BB_WRITE_TRAP_DUMP");
    if (dump && *dump) parse_dumps(dump);
    {
        const char *page_env = bb_env("BB_WRITE_TRAP_PAGE");
        page_mode = page_env && *page_env && strcmp(page_env, "0") != 0;
    }
    page_bytes = page_size_now();
    trap_lo = address & ~(uintptr_t)(page_bytes - 1);
    trap_hi = (address + size + (uintptr_t)page_bytes - 1) & ~(uintptr_t)(page_bytes - 1);
    trap_addr = address;
    trap_size = (size_t)size;
    arm_ms = now_ms();
    sigaction(SIGTRAP, NULL, &trap_previous);
    struct sigaction action = {0};
    action.sa_sigaction = on_step_trap;
    action.sa_flags = SA_SIGINFO | SA_RESTART;
    sigemptyset(&action.sa_mask);
    if (sigaction(SIGTRAP, &action, NULL)) return;
    __atomic_store_n(&trap_armed, 1, __ATOMIC_RELEASE);
    if (mprotect((void *)trap_lo, (size_t)(trap_hi - trap_lo), PROT_READ)) {
        __atomic_store_n(&trap_armed, 0, __ATOMIC_RELEASE);
        printf("Write trap: %#llx+%zu not mapped yet (%s), retrying\n",
               (unsigned long long)address, (size_t)size, strerror(errno));
        fflush(stdout);
        if (!__atomic_exchange_n(&arm_retrying, 1, __ATOMIC_ACQ_REL)) {
            pthread_t thread;
            if (pthread_create(&thread, NULL, arm_retry_thread, NULL) == 0) {
                pthread_detach(thread);
            } else {
                __atomic_store_n(&arm_retrying, 0, __ATOMIC_RELEASE);
            }
        }
        return;
    }
    __atomic_store_n(&trap_armed, 1, __ATOMIC_RELEASE);
    printf("Write trap: %#llx+%zu (pages %#llx..%#llx)\n", (unsigned long long)address, trap_size,
           (unsigned long long)trap_lo, (unsigned long long)trap_hi);
    fflush(stdout);
}

/* probe.c's fault handler calls this first for SIGSEGV/SIGBUS. 1: the fault was a store into the
 * trapped page, the page is writable for this instruction and the trap flag is set. */
int runtime_write_trap_fault(int sig, siginfo_t *info, void *context) {
    if (!trap_armed || (sig != SIGSEGV && sig != SIGBUS)) return 0;
    ucontext_t *uc = context;
    const uintptr_t address = (uintptr_t)info->si_addr;
    if (address < trap_lo || address >= trap_hi) return 0;
    if (!(uc->uc_mcontext.gregs[REG_ERR] & 2)) return 0; /* a read: the page stays readable */
    /* trap_armed is published before mprotect (a store right after the protection must be ours).
     * That leaves a window where the page is still unmapped and an ordinary guest fault lands here:
     * a successful PROT_READ means the page exists; if it does not, this is not our trap. */
    if (mprotect((void *)trap_lo, (size_t)(trap_hi - trap_lo), PROT_READ)) return 0;
    const pid_t tid = (pid_t)syscall(SYS_gettid);
    const int slot = claim_step(tid);
    if (slot < 0) return 0; /* too many threads in a step: let the fault be fatal */
    const uintptr_t rip = (uintptr_t)uc->uc_mcontext.gregs[REG_RIP];
    const greg_t *g = uc->uc_mcontext.gregs;
    const int in_guest = rip >= GUEST_BASE && rip < GUEST_BASE + 0x10000000ull;
    const int watched =
        page_mode || (address < trap_addr + trap_size && address + 1 > trap_addr);
    int new_site = 0;
    if (watched) {
        __atomic_fetch_add(&watched_stores, 1, __ATOMIC_RELAXED);
        int known = 0;
        for (int i = 0; i < TRAP_UNIQUE; ++i) {
            if (__atomic_load_n(&sites[i].rip, __ATOMIC_ACQUIRE) == rip) {
                __atomic_fetch_add(&sites[i].count, 1, __ATOMIC_RELAXED);
                known = 1;
                break;
            }
        }
        if (!known) {
            const uint64_t index = __atomic_fetch_add(&site_slots, 1, __ATOMIC_RELAXED);
            if (index < TRAP_UNIQUE) {
                new_site = 1;
                __atomic_store_n(&sites[index].rip, rip, __ATOMIC_RELEASE);
                __atomic_store_n(&sites[index].count, 1, __ATOMIC_RELAXED);
                char line[512];
                snprintf(line, sizeof(line),
                         "Write trap: store at %#llx from rip %#llx%s%#llx rax=%#llx rbx=%#llx "
                         "rcx=%#llx rdx=%#llx rsi=%#llx rdi=%#llx r8=%#llx r9=%#llx r12=%#llx "
                         "r13=%#llx r14=%#llx r15=%#llx rsp=%#llx rbp=%#llx",
                         (unsigned long long)address, (unsigned long long)rip,
                         in_guest ? " guest+" : "",
                         (unsigned long long)(in_guest ? rip - GUEST_BASE : rip),
                         (unsigned long long)g[REG_RAX], (unsigned long long)g[REG_RBX],
                         (unsigned long long)g[REG_RCX], (unsigned long long)g[REG_RDX],
                         (unsigned long long)g[REG_RSI], (unsigned long long)g[REG_RDI],
                         (unsigned long long)g[REG_R8], (unsigned long long)g[REG_R9],
                         (unsigned long long)g[REG_R12], (unsigned long long)g[REG_R13],
                         (unsigned long long)g[REG_R14], (unsigned long long)g[REG_R15],
                         (unsigned long long)g[REG_RSP], (unsigned long long)g[REG_RBP]);
                say(line);
                say_thread(tid);
                say("\n");
                struct Regsnap pre = {g[REG_RAX], g[REG_RBX], g[REG_RCX], g[REG_RDX],
                                      g[REG_RSI], g[REG_RDI], g[REG_RBP], g[REG_R8],
                                      g[REG_R9],  g[REG_R12], g[REG_R13], g[REG_R14],
                                      g[REG_R15]};
                say_dump(&pre);
                if (in_guest) say_calls((uintptr_t)g[REG_RBP]);
            } else if (!__atomic_exchange_n(&site_full_logged, 1, __ATOMIC_ACQ_REL)) {
                char line[96];
                snprintf(line, sizeof(line), "Write trap: site table full (%d), no new sites named\n",
                         TRAP_UNIQUE);
                say(line);
            }
        }
    } else {
        __atomic_fetch_add(&page_stores, 1, __ATOMIC_RELAXED);
    }
    struct Step *step = &steps[slot];
    step->rip = rip;
    step->store_address = address;
    step->site_new = new_site;
    step->before = *(volatile uint32_t *)(uintptr_t)trap_addr;
    step->pre.rax = g[REG_RAX];
    step->pre.rbx = g[REG_RBX];
    step->pre.rcx = g[REG_RCX];
    step->pre.rdx = g[REG_RDX];
    step->pre.rsi = g[REG_RSI];
    step->pre.rdi = g[REG_RDI];
    step->pre.rbp = g[REG_RBP];
    step->pre.r8 = g[REG_R8];
    step->pre.r9 = g[REG_R9];
    step->pre.r12 = g[REG_R12];
    step->pre.r13 = g[REG_R13];
    step->pre.r14 = g[REG_R14];
    step->pre.r15 = g[REG_R15];
    if (mprotect((void *)trap_lo, (size_t)(trap_hi - trap_lo), PROT_READ | PROT_WRITE)) {
        __atomic_store_n(&steps[slot].tid, 0, __ATOMIC_RELEASE);
        return 0; /* the page went away: let the ordinary guest fault handling take it */
    }
    uc->uc_mcontext.gregs[REG_EFL] |= 0x100; /* trap flag: protect the page again after the store */
    return 1;
}
#else
void runtime_write_trap_arm(const char *spec) { (void)spec; }
int runtime_write_trap_fault(int sig, siginfo_t *info, void *context) {
    (void)sig; (void)info; (void)context;
    return 0;
}
#endif
