// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
/* Reverse engineering aids, off unless their variables are set: a hardware watchpoint on the
 * game's memory, on every thread, through perf_event breakpoints of this process (no ptrace),
 * counting the instructions that touch it by address, every 5 s. Set from the pad reads
 * (runtime_pad.c; BB_RE_WATCH=<offset from the game's ScePadData buffer>: + 0x9c the right
 * stick's X; BB_RE_WATCH_ADDR=<address>) or asked for by the GPU library's probes once they know an
 * address (runtime_re_watch; gpu/games/bloodborne/hooks_probes.cpp, BB_RE_*). The native mouse look's
 * camera was found so. */
#define _GNU_SOURCE
#include <stdint.h>
#include "runtime_env.h"
#include "runtime_gpu_host.h"
#ifdef _WIN32
/* Windows: the same aid through the debug registers (Dr0, read/write of 4 bytes) of every thread
 * that exists when the watch starts, set by a helper thread while each is suspended; a vectored
 * handler counts the instructions after the accesses (a data breakpoint traps after it). Threads
 * made later are not watched. */
#include <windows.h>
#include <tlhelp32.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#define WIN_WATCH_SLOTS 256
static volatile LONG64 win_rip[WIN_WATCH_SLOTS], win_count[WIN_WATCH_SLOTS], win_samples;
static uint64_t win_address, win_requested;
static volatile LONG64 win_follow_to; /* BB_RE_WATCH_FOLLOW: where a host copy put the watched bytes */
static int win_started;
static LONG CALLBACK win_watch_handler(EXCEPTION_POINTERS *info) {
    if (info->ExceptionRecord->ExceptionCode != EXCEPTION_SINGLE_STEP || !(info->ContextRecord->Dr6 & 1))
        return EXCEPTION_CONTINUE_SEARCH;
    info->ContextRecord->Dr6 = 0;
    const LONG64 rip = (LONG64)info->ContextRecord->Rip;
    InterlockedIncrement64(&win_samples);
    /* A host copy (libc's memcpy for the game) of the watched bytes: rdi and rsi advance together,
     * so the copy's place is the watched address + (rdi - rsi). */
    static int follow = -1;
    if (follow < 0) { const char *e = bb_env("BB_RE_WATCH_FOLLOW"); follow = e ? atoi(e) : 0; }
    const CONTEXT *c = info->ContextRecord;
    if (follow && ((uint64_t)rip >> 40) && c->Rdi != c->Rsi && !win_follow_to)
        InterlockedCompareExchange64(&win_follow_to, (LONG64)(win_address + (c->Rdi - c->Rsi)), 0);
    for (unsigned i = 0; i < WIN_WATCH_SLOTS; ++i) {
        const unsigned k = ((unsigned)(((uint64_t)rip * 0x9E3779B97F4A7C15ull) >> 56) + i) & (WIN_WATCH_SLOTS - 1);
        const LONG64 seen = InterlockedCompareExchange64(&win_rip[k], rip, 0);
        if (seen == 0 || seen == rip) { InterlockedIncrement64(&win_count[k]); break; }
    }
    return EXCEPTION_CONTINUE_EXECUTION;
}
static DWORD WINAPI win_watch_arm(LPVOID unused) {
    (void)unused;
    const DWORD self = GetCurrentThreadId(), pid = GetCurrentProcessId();
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    THREADENTRY32 te = {.dwSize = sizeof te};
    int armed = 0, threads = 0;
    for (BOOL ok = Thread32First(snap, &te); ok; ok = Thread32Next(snap, &te)) {
        if (te.th32OwnerProcessID != pid || te.th32ThreadID == self) continue;
        ++threads;
        HANDLE t = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_SET_CONTEXT, FALSE, te.th32ThreadID);
        if (!t) continue;
        if (SuspendThread(t) != (DWORD)-1) {
            CONTEXT c = {.ContextFlags = CONTEXT_DEBUG_REGISTERS};
            if (GetThreadContext(t, &c)) {
                c.Dr0 = win_address;
                c.Dr7 = (c.Dr7 & ~0xf0003ull) | 1ull | (3ull << 16) | (3ull << 18); /* L0, RW=11, LEN=4 */
                if (SetThreadContext(t, &c)) ++armed;
            }
            ResumeThread(t);
        }
        CloseHandle(t);
    }
    CloseHandle(snap);
    printf("RE watch: %#llx on %d of %d threads (debug registers)\n", (unsigned long long)win_address, armed, threads);
    return 0;
}
static void win_watch_start(uint64_t address) {
    win_address = address;
    win_started = 1;
    AddVectoredExceptionHandler(1, win_watch_handler);
    HANDLE helper = CreateThread(NULL, 0, win_watch_arm, NULL, 0, NULL);
    if (helper) { WaitForSingleObject(helper, INFINITE); CloseHandle(helper); }
}
static void win_watch_print(int force) {
    static time_t printed;
    const time_t now = time(NULL);
    if (!force && now - printed < 5) return;
    printed = now;
    printf("RE watch %#llx: %lld samples; by the instruction after the access:", (unsigned long long)win_address,
           (long long)win_samples);
    for (unsigned i = 0; i < WIN_WATCH_SLOTS; ++i)
        if (win_rip[i]) printf(" %#llx:%lld", (unsigned long long)win_rip[i], (long long)InterlockedExchange64(&win_count[i], 0));
    printf("\n");
}
void runtime_re_watch_now(uint64_t address) { if (!win_started) win_watch_start(address); }
void runtime_re_watch_write_now(uint64_t address) { runtime_re_watch_now(address); }
/* BB_RE_WATCH_WRITES: the Windows aid watches one address; the first one of the list. */
void runtime_re_watch_writes(const char *list) {
    if (!list || !*list || win_started) return;
    win_watch_start(strtoull(list, NULL, 0));
}
void runtime_re_watch_report(void) { if (win_started) win_watch_print(1); }
void runtime_re_watch(uint64_t address) { if (!win_requested) win_requested = address; }
/* BB_RE_WATCH_FILE=<file>: an address in it (hex) watched from the moment it appears, again for
 * every new one (an address found in the running game: memscan). */
static void win_watch_file(void) {
    static const char *path; static int checked; static DWORD last_check;
    if (!checked) { path = bb_env("BB_RE_WATCH_FILE"); checked = 1; }
    if (!path || GetTickCount() - last_check < 1000) return;
    last_check = GetTickCount();
    FILE *f = fopen(path, "r");
    if (!f) return;
    char text[64] = {0};
    fgets(text, sizeof text, f);
    fclose(f);
    const uint64_t address = strtoull(text, NULL, 16);
    if (!address || address == win_address) return;
    for (unsigned i = 0; i < WIN_WATCH_SLOTS; ++i) { win_rip[i] = 0; win_count[i] = 0; }
    win_samples = 0;
    if (!win_started) { win_watch_start(address); return; }
    win_address = address;
    HANDLE helper = CreateThread(NULL, 0, win_watch_arm, NULL, 0, NULL);
    if (helper) { WaitForSingleObject(helper, INFINITE); CloseHandle(helper); }
}
void runtime_re_watch_tick(const void *pad_buffer, uint64_t reads) {
    win_watch_file();
    static long watch_at = -1;
    if (watch_at < 0) { const char *e = bb_env("BB_RE_WATCH_AT"); watch_at = e ? atol(e) : 3000; }
    if (win_requested && !win_started && (long)reads >= watch_at) win_watch_start(win_requested);
    if (win_started) {
        static int hops;
        const char *e = bb_env("BB_RE_WATCH_FOLLOW");
        const uint64_t to = (uint64_t)win_follow_to;
        if (to && to != win_address && e && hops < atoi(e)) {
            ++hops;
            printf("RE watch: copied from %#llx to %#llx: watching there\n", (unsigned long long)win_address,
                   (unsigned long long)to);
            for (unsigned i = 0; i < WIN_WATCH_SLOTS; ++i) { win_rip[i] = 0; win_count[i] = 0; }
            win_address = to;
            HANDLE helper = CreateThread(NULL, 0, win_watch_arm, NULL, 0, NULL);
            if (helper) { WaitForSingleObject(helper, INFINITE); CloseHandle(helper); }
            win_follow_to = 0;
        }
        win_watch_print(0);
        return;
    }
    static const char *watch_env, *watch_addr; static int checked;
    if (!checked) { watch_env = bb_env("BB_RE_WATCH"); watch_addr = bb_env("BB_RE_WATCH_ADDR"); checked = 1; }
    if ((watch_env || watch_addr) && (long)reads == watch_at)
        win_watch_start(watch_addr ? strtoull(watch_addr, NULL, 0) : (uint64_t)(uintptr_t)pad_buffer + strtoull(watch_env, NULL, 0));
}
/* A guest thread made after the watch started (host_start): a helper sets its debug registers
 * while it waits (a thread cannot set its own context reliably). */
static DWORD WINAPI win_watch_arm_thread(LPVOID target) {
    HANDLE t = (HANDLE)target;
    if (SuspendThread(t) != (DWORD)-1) {
        CONTEXT c = {.ContextFlags = CONTEXT_DEBUG_REGISTERS};
        if (GetThreadContext(t, &c)) {
            c.Dr0 = win_address;
            c.Dr7 = (c.Dr7 & ~0xf0003ull) | 1ull | (3ull << 16) | (3ull << 18);
            SetThreadContext(t, &c);
        }
        ResumeThread(t);
    }
    return 0;
}
void runtime_re_watch_thread(void) {
    if (!win_started) return;
    HANDLE self = NULL;
    if (!DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &self,
                         THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_SET_CONTEXT, FALSE, 0)) return;
    HANDLE helper = CreateThread(NULL, 0, win_watch_arm_thread, self, 0, NULL);
    if (helper) { WaitForSingleObject(helper, INFINITE); CloseHandle(helper); }
    CloseHandle(self);
}
#elif defined(__APPLE__)
/* macOS: no hardware watchpoints for a process on itself (perf_event is Linux's, the debug
 * registers are not reachable from user space), so BB_RE_WATCH is unavailable; field polling
 * (runtime_poll_fields, below) works as everywhere. */
#include <stdio.h>
static void watch_unavailable(void) {
    static int told;
    if (!told) {
        told = 1;
        fprintf(stderr, "Runtime: hardware watchpoints are not available on macOS (BB_RE_WATCH ignored)\n");
    }
}
void runtime_re_watch_thread(void) {}
void runtime_re_watch_now(uint64_t address) { (void)address; watch_unavailable(); }
void runtime_re_watch_write_now(uint64_t address) { (void)address; watch_unavailable(); }
void runtime_re_watch_writes(const char *list) { if (list && *list) watch_unavailable(); }
void runtime_re_watch_report(void) {}
void runtime_re_watch(uint64_t address) { (void)address; watch_unavailable(); }
void runtime_re_watch_tick(const void *pad_buffer, uint64_t reads) { (void)pad_buffer; (void)reads; }
#else
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <linux/perf_event.h>
#include <linux/hw_breakpoint.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <sys/uio.h>

/* BB_RE_WATCH=<offset> (reverse engineering): a hardware read/write watchpoint, on every thread,
 * on the 4 bytes at the game's ScePadData buffer + offset (its pad device keeps the sticks as
 * floats past it: + 0x9c the right stick's X), set at the 3000th read. Each access leaves a
 * sample (the instruction after it) in the thread's ring buffer, drained at every pad read:
 * counts by address every 5 s. */
#define WATCH_SLOTS 256
#define WATCH_ADDR_MAX 4
#define WATCH_MAX_RINGS 1024
#define WATCH_RING_PAGES 4
#define WATCH_STACK_WORDS 16
#define WATCH_LAST_WORDS (5 + WATCH_STACK_WORDS)
static uint64_t watch_rip[WATCH_SLOTS], watch_count[WATCH_SLOTS], watch_samples;
static uint64_t watch_last[WATCH_SLOTS][WATCH_LAST_WORDS]; /* rdx rsi rdi rbp rsp, up to 16 stack qwords */
static uint8_t watch_last_stack_words[WATCH_SLOTS];
static uint8_t watch_last_slot[WATCH_SLOTS];
static pid_t watch_last_tid[WATCH_SLOTS];
static struct perf_event_mmap_page *watch_rings[WATCH_MAX_RINGS];
static int watch_fds[WATCH_MAX_RINGS];
static pid_t watch_ring_tids[WATCH_MAX_RINGS];
static uint8_t watch_ring_slots[WATCH_MAX_RINGS];
static int watch_ring_count;
static uint64_t watch_addrs[WATCH_ADDR_MAX];
static int watch_addr_types[WATCH_ADDR_MAX];
static uint32_t watch_addr_lens[WATCH_ADDR_MAX];
static int watch_addr_count;
static uint64_t watch_address, watch_follow_to;
static int watch_started;
static int watch_immediate_prints;
static pthread_mutex_t watch_mutex = PTHREAD_MUTEX_INITIALIZER;

static void watch_thread_name(pid_t tid, char *out, size_t size) {
    snprintf(out, size, "?");
    if (tid <= 0) return;
    char path[64];
    snprintf(path, sizeof path, "/proc/self/task/%d/comm", (int)tid);
    FILE *f = fopen(path, "r");
    if (!f) return;
    if (fgets(out, (int)size, f)) {
        size_t len = strlen(out);
        while (len && (out[len - 1] == '\n' || out[len - 1] == '\r')) out[--len] = '\0';
    }
    fclose(f);
}

static void watch_print_details(uint64_t rip, const uint64_t *last, unsigned stack_words, pid_t tid) {
    char comm[32];
    watch_thread_name(tid, comm, sizeof comm);
    Dl_info info;
    if ((rip >> 40) && dladdr((void *)(uintptr_t)rip, &info) && info.dli_sname) {
        const unsigned long off = (unsigned long)(rip - (uintptr_t)info.dli_saddr);
        printf(" (%s+%#lx)", info.dli_sname, off);
    }
    printf(" [tid %d(%s) rdx %#llx rsi %#llx rdi %#llx rbp %#llx rsp %#llx; stack",
           (int)tid, comm,
           (unsigned long long)last[0], (unsigned long long)last[1],
           (unsigned long long)last[2], (unsigned long long)last[3],
           (unsigned long long)last[4]);
    for (unsigned j = 0; j < stack_words && j < WATCH_STACK_WORDS; ++j) {
        const uint64_t w = last[5 + j];
        printf(" %#llx", (unsigned long long)w);
        if ((w >> 40) && dladdr((void *)(uintptr_t)w, &info) && info.dli_sname) {
            printf("(%s+%#lx)", info.dli_sname, (unsigned long)(w - (uintptr_t)info.dli_saddr));
        }
    }
    printf("]");
}

/* The watched bytes as they are now: process_vm_readv answers EFAULT for an address this process
 * cannot read, where a plain load would fault (the watched field is not always mapped). */
static int watch_read_value(uint64_t address, uint64_t *value) {
    *value = 0;
    if (!address) return 0;
    struct iovec local = {value, sizeof *value}, remote = {(void *)(uintptr_t)address, sizeof *value};
    return process_vm_readv(getpid(), &local, 1, &remote, 1, 0) == (ssize_t)sizeof *value;
}
static void watch_note(uint64_t rip, const uint64_t *last, unsigned stack_words, pid_t tid, int slot) {
    ++watch_samples;
    /* Only a printed hit reads the field: the drain runs on a pad read (once a frame), and a
     * process_vm_readv per sample would add a syscall to every store of a hot field. The summary
     * and the fault report read it once per drain, which is where a large value must be seen. */
    if (slot >= 0 && slot < watch_addr_count && watch_addr_types[slot] == HW_BREAKPOINT_W &&
        watch_immediate_prints < 400) {
        ++watch_immediate_prints;
        uint64_t value;
        int have_value = watch_read_value(watch_addrs[slot], &value);
        /* A 4-byte watch reads its neighbour too: keep the field's own bytes only. */
        if (have_value && watch_addr_lens[slot] == 4) value &= 0xffffffffull;
        printf("RE watch WRITE hit [slot %d addr=%#llx+%u] rip=%#llx%s%#llx",
               slot, (unsigned long long)watch_addrs[slot], watch_addr_lens[slot], (unsigned long long)rip,
               have_value ? " value=" : " value=?", (unsigned long long)value);
        watch_print_details(rip, last, stack_words, tid);
        printf("\n");
        fflush(stdout);
    }
    for (unsigned i = 0; i < WATCH_SLOTS; ++i) {
        const unsigned k = ((unsigned)((rip * 0x9E3779B97F4A7C15ull) >> 56) + i) & (WATCH_SLOTS - 1);
        if (watch_rip[k] == rip || !watch_rip[k]) {
            watch_rip[k] = rip;
            ++watch_count[k];
            memcpy(watch_last[k], last, sizeof watch_last[k]);
            watch_last_stack_words[k] = (uint8_t)(stack_words < WATCH_STACK_WORDS ? stack_words : WATCH_STACK_WORDS);
            watch_last_slot[k] = (uint8_t)slot;
            watch_last_tid[k] = tid;
            /* BB_RE_WATCH_FOLLOW=1: a host copy (libc's memcpy for the game) reading the watched
               bytes moves the watch to where they are copied (the same distance from rdi). */
            static int follow = -1;
            if (follow < 0) { const char *e = bb_env("BB_RE_WATCH_FOLLOW"); follow = e ? atoi(e) : 0; }
            if (follow && (rip >> 40) && !watch_follow_to && last[1] != last[2])
                watch_follow_to = watch_address + (last[2] - last[1]);
            return;
        }
    }
}

static void watch_stop_locked(void) {
    for (int r = 0; r < watch_ring_count; ++r) {
        munmap(watch_rings[r], (1 + WATCH_RING_PAGES) * 4096);
        close(watch_fds[r]);
    }
    watch_ring_count = 0;
    watch_addr_count = 0;
    watch_address = 0;
    watch_immediate_prints = 0;
    memset(watch_rip, 0, sizeof watch_rip);
    memset(watch_count, 0, sizeof watch_count);
}

/* BB_RE_WATCH_WRITE=1: only stores. A read/write watch fires on every read of the range, which
 * buries the writer's samples under the readers' (a constant block is read every frame). Off:
 * reads and writes, as before. */
static int watch_bp_type(void) {
    static int type = -1;
    if (type < 0) { const char *e = bb_env("BB_RE_WATCH_WRITE"); type = e && e[0] == '1' ? HW_BREAKPOINT_W : HW_BREAKPOINT_RW; }
    return type;
}

static void watch_fill_attr(struct perf_event_attr *a, uint64_t address, int bp_type, uint32_t bp_len_bytes) {
    memset(a, 0, sizeof *a);
    a->type = PERF_TYPE_BREAKPOINT;
    a->size = sizeof *a;
    a->bp_type = (uint32_t)bp_type;
    a->bp_addr = address;
    a->bp_len = bp_len_bytes == 8 ? HW_BREAKPOINT_LEN_8 : HW_BREAKPOINT_LEN_4;
    a->sample_period = 1;
    a->exclude_kernel = 1;
    a->exclude_hv = 1;
    a->sample_type = PERF_SAMPLE_IP | PERF_SAMPLE_REGS_USER | PERF_SAMPLE_STACK_USER;
    a->sample_regs_user = (1ull << 3) | (1ull << 4) | (1ull << 5) | (1ull << 6) | (1ull << 7); /* dx si di bp sp */
    a->sample_stack_user = WATCH_STACK_WORDS * 8;
}

static int watch_open_locked(pid_t tid, int slot) {
    if (slot < 0 || slot >= watch_addr_count || watch_ring_count >= WATCH_MAX_RINGS) return 0;
    struct perf_event_attr a;
    watch_fill_attr(&a, watch_addrs[slot], watch_addr_types[slot], watch_addr_lens[slot]);
    const int fd = (int)syscall(SYS_perf_event_open, &a, tid, -1, -1, 0);
    if (fd < 0) return 0;
    void *ring = mmap(NULL, (1 + WATCH_RING_PAGES) * 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (ring != MAP_FAILED) {
        watch_fds[watch_ring_count] = fd;
        watch_rings[watch_ring_count] = ring;
        watch_ring_tids[watch_ring_count] = tid;
        watch_ring_slots[watch_ring_count] = (uint8_t)slot;
        ++watch_ring_count;
        return 1;
    }
    close(fd);
    return 0;
}

/* A thread made after the watch started (the loaders made on entering the world): watched too. */
void runtime_re_watch_thread(void) {
    if (!__atomic_load_n(&watch_started, __ATOMIC_ACQUIRE)) return;
    const pid_t tid = (pid_t)syscall(SYS_gettid);
    pthread_mutex_lock(&watch_mutex);
    for (int s = 0; s < watch_addr_count; ++s) {
        watch_open_locked(tid, s);
    }
    pthread_mutex_unlock(&watch_mutex);
}

static int watch_add_slot_locked(uint64_t address, int bp_type, uint32_t bp_len_bytes) {
    uint64_t aligned = address & ~(uint64_t)(bp_len_bytes - 1u);
    for (int s = 0; s < watch_addr_count; ++s) {
        if (address >= watch_addrs[s] && address < watch_addrs[s] + watch_addr_lens[s]) {
            return s;
        }
    }
    if (watch_addr_count >= WATCH_ADDR_MAX) {
        return -1;
    }
    const int slot = watch_addr_count;
    watch_addrs[slot] = aligned;
    watch_addr_types[slot] = bp_type;
    watch_addr_lens[slot] = bp_len_bytes;
    watch_addr_count = slot + 1;
    if (slot == 0) watch_address = aligned;

    int armed = 0, threads = 0;
    DIR *dir = opendir("/proc/self/task");
    if (bp_len_bytes == 8) {
        /* Fallback to 4-byte aligned watchpoint if kernel rejects 8-byte hw breakpoint. */
        struct perf_event_attr test_attr;
        watch_fill_attr(&test_attr, aligned, bp_type, 8);
        const int test_fd = (int)syscall(SYS_perf_event_open, &test_attr, (pid_t)syscall(SYS_gettid), -1, -1, 0);
        if (test_fd < 0 && (errno == EINVAL || errno == ENOTSUP)) {
            bp_len_bytes = 4;
            aligned = address & ~3ull;
            watch_addrs[slot] = aligned;
            watch_addr_lens[slot] = 4;
        } else if (test_fd >= 0) {
            close(test_fd);
        }
    }
    for (struct dirent *e; dir && (e = readdir(dir));) {
        if (e->d_name[0] == '.') continue;
        ++threads;
        if (watch_open_locked((pid_t)atoi(e->d_name), slot)) ++armed;
    }
    if (dir) closedir(dir);
    __atomic_store_n(&watch_started, 1, __ATOMIC_RELEASE);
    printf("RE watch [slot %d]: %#llx+%u on %d of %d threads (%s)\n",
           slot, (unsigned long long)aligned, bp_len_bytes, armed, threads,
           bp_type == HW_BREAKPOINT_W ? "writes only" : "reads and writes");
    fflush(stdout);
    return slot;
}

static void watch_drain(int force) {
    pthread_mutex_lock(&watch_mutex);
    for (int r = 0; r < watch_ring_count; ++r) {
        struct perf_event_mmap_page *page = watch_rings[r];
        const uint8_t *data = (const uint8_t *)page + 4096;
        const uint64_t size = WATCH_RING_PAGES * 4096, head = __atomic_load_n(&page->data_head, __ATOMIC_ACQUIRE);
        uint64_t tail = page->data_tail;
        while (tail < head) {
            struct perf_event_header h;
            for (unsigned i = 0; i < sizeof h; ++i) ((uint8_t *)&h)[i] = data[(tail + i) % size];
            if (h.size == 0) break;
            if (h.type == PERF_RECORD_SAMPLE && h.size >= sizeof h + 8 * 8) {
                /* ip, abi, 5 registers, stack_size, up to 16 stack qwords, dyn_size */
                uint64_t w[9 + WATCH_STACK_WORDS] = {0};
                const size_t max_q = sizeof w / sizeof w[0];
                const size_t avail_q = (h.size - sizeof h) / 8;
                const size_t n_q = avail_q < max_q ? avail_q : max_q;
                for (size_t j = 0; j < n_q; ++j)
                    for (unsigned i = 0; i < 8; ++i)
                        ((uint8_t *)&w[j])[i] = data[(tail + sizeof h + 8 * j + i) % size];
                uint64_t last[WATCH_LAST_WORDS] = {0};
                for (unsigned j = 0; j < 5; ++j) last[j] = w[2 + j];
                unsigned stack_words = 0;
                const uint64_t stack_bytes = w[7];
                if (n_q > 8 && stack_bytes >= 8) {
                    const size_t q_from_bytes = (size_t)(stack_bytes / 8);
                    const size_t q_avail = n_q - 8;
                    size_t take = q_from_bytes < q_avail ? q_from_bytes : q_avail;
                    if (take > WATCH_STACK_WORDS) take = WATCH_STACK_WORDS;
                    for (size_t j = 0; j < take; ++j) last[5 + j] = w[8 + j];
                    stack_words = (unsigned)take;
                }
                watch_note(w[0], last, stack_words, watch_ring_tids[r], watch_ring_slots[r]);
            }
            tail += h.size;
        }
        __atomic_store_n(&page->data_tail, head, __ATOMIC_RELEASE);
    }
    if (watch_follow_to && watch_follow_to != watch_address) {
        static int followed, hops = -1;
        if (hops < 0) { const char *e = bb_env("BB_RE_WATCH_FOLLOW"); hops = e ? atoi(e) : 0; }
        if (followed++ < hops) {
            printf("RE watch: copied from %#llx to %#llx: watching there\n",
                   (unsigned long long)watch_address, (unsigned long long)watch_follow_to);
            const uint64_t to = watch_follow_to;
            const int bp = watch_bp_type();
            watch_stop_locked();
            watch_follow_to = 0;
            watch_add_slot_locked(to, bp, 4);
            pthread_mutex_unlock(&watch_mutex);
            return;
        }
    }
    static time_t printed;
    const time_t now = time(NULL);
    if (!force && now - printed < 5) {
        pthread_mutex_unlock(&watch_mutex);
        return;
    }
    printed = now;
    printf("RE watch (slots=%d, slot0=%#llx): %llu samples; by the instruction after the access:",
           watch_addr_count, (unsigned long long)watch_address, (unsigned long long)watch_samples);
    for (int s = 0; s < watch_addr_count; ++s) {
        uint64_t value;
        if (watch_read_value(watch_addrs[s], &value)) printf(" [s%d]=%#llx", s, (unsigned long long)value);
    }
    printf(";");
    for (unsigned i = 0; i < WATCH_SLOTS; ++i) {
        if (watch_rip[i]) {
            printf(" [s%u]%#llx:%llu", (unsigned)watch_last_slot[i],
                   (unsigned long long)watch_rip[i], (unsigned long long)watch_count[i]);
            watch_count[i] = 0;
            watch_print_details(watch_rip[i], watch_last[i], watch_last_stack_words[i], watch_last_tid[i]);
        }
    }
    printf("\n");
    if (force) fflush(stdout);
    pthread_mutex_unlock(&watch_mutex);
}


/* BB_TLS_WATCH (runtime_thread.c): a watchpoint at once, before anything reads the pad; and what
 * touched it, printed when the game faults. */
void runtime_re_watch_now(uint64_t address) {
    if (__atomic_load_n(&watch_started, __ATOMIC_ACQUIRE)) return;
    pthread_mutex_lock(&watch_mutex);
    if (!watch_started) watch_add_slot_locked(address, watch_bp_type(), 4);
    pthread_mutex_unlock(&watch_mutex);
}
void runtime_re_watch_write_now(uint64_t address) {
    if (!address) return;
    pthread_mutex_lock(&watch_mutex);
    watch_add_slot_locked(address, HW_BREAKPOINT_W, 8);
    pthread_mutex_unlock(&watch_mutex);
}
/* BB_RE_WATCH_WRITES=<address>[:<4|8>][,<address>[:<4|8>]...] (reverse engineering): write
 * watchpoints armed before the game's entry, when it is too early for the pad-read trigger of
 * BB_RE_WATCH_ADDR and several fields are wanted at once (up to WATCH_ADDR_MAX). The default is
 * 8 bytes; a 4-byte field that lives beside other hot fields (the queue's ticket next to its index
 * and capacity) needs ":4", or their stores bury its samples. Each store prints the instruction
 * after it with its registers and stack words (watch_note). */
void runtime_re_watch_writes(const char *list) {
    if (!list || !*list) return;
    pthread_mutex_lock(&watch_mutex);
    for (const char *at=list; *at && watch_addr_count<WATCH_ADDR_MAX;) {
        while (*at==',' || *at==' ') ++at;
        char *end=NULL;
        const uint64_t address=strtoull(at,&end,0);
        if (end==at) break;
        at=end;
        uint32_t len=8;
        if (*at==':') {
            char *len_end=NULL;
            const unsigned long parsed=strtoul(at+1,&len_end,0);
            if (len_end!=at+1) { if (parsed==4 || parsed==8) len=(uint32_t)parsed; at=len_end; }
            else ++at; /* a bare colon: skip it instead of stopping the whole list */
        }
        if (address) watch_add_slot_locked(address, HW_BREAKPOINT_W, len);
    }
    pthread_mutex_unlock(&watch_mutex);
}
void runtime_re_watch_report(void) {
    if (__atomic_load_n(&watch_started, __ATOMIC_ACQUIRE)) watch_drain(1);
}

/* The GPU library's probes ask for a watchpoint once they know an address. */
static uint64_t watch_requested;
void runtime_re_watch(uint64_t address) { if (!watch_requested) watch_requested = address; }

void runtime_re_watch_tick(const void *pad_buffer, uint64_t reads) {
    /* BB_RE_WATCH_CAMSTATE=1: the current camera's aspect ratio (+0x54): who reads it. */
    static int camstate = -1;
    if (camstate < 0) { const char *e = bb_env("BB_RE_WATCH_CAMSTATE"); camstate = e && e[0] == '1'; }
    const uint64_t cam = (camstate == 1 && !watch_requested) ? runtime_gpu_camera_state() : 0;
    if (cam) runtime_re_watch(cam + 0x54);
    /* BB_RE_WATCH_AT=<reads>: not before that many pad reads (threads made later, entering the
       world, are not watched). */
    static long watch_at = -1;
    if (watch_at < 0) { const char *e = bb_env("BB_RE_WATCH_AT"); watch_at = e ? atol(e) : 3000; }
    if (watch_requested && !__atomic_load_n(&watch_started, __ATOMIC_ACQUIRE) && (long)reads >= watch_at) {
        pthread_mutex_lock(&watch_mutex);
        if (!watch_started) watch_add_slot_locked(watch_requested, watch_bp_type(), 4);
        pthread_mutex_unlock(&watch_mutex);
    }
    if (__atomic_load_n(&watch_started, __ATOMIC_ACQUIRE)) { watch_drain(0); return; }
    static const char *watch_env, *watch_addr; static int watch_checked;
    if (!watch_checked) { watch_env = bb_env("BB_RE_WATCH"); watch_addr = bb_env("BB_RE_WATCH_ADDR"); watch_checked = 1; }
    if (!watch_env && !watch_addr) return;
    if ((long)reads == watch_at) {
        const uint64_t target = watch_addr ? strtoull(watch_addr, NULL, 0)
                                           : (uint64_t)(uintptr_t)pad_buffer + strtoull(watch_env, NULL, 0);
        pthread_mutex_lock(&watch_mutex);
        if (!watch_started) watch_add_slot_locked(target, watch_bp_type(), 4);
        pthread_mutex_unlock(&watch_mutex);
    }
}
#endif

/* BB_POLL_FIELDS=<addr>[,<addr>...] (diagnostics, off by default): a sampling thread prints every
 * change of those guest qwords with the time since it started. A field whose writer must be known
 * but which is read much later (or in a run that does not fault at all) gets a timeline this way
 * without hardware watchpoints, whose events change the timing they would explain.
 * BB_POLL_US=N: the interval (default 200 microseconds). */
#ifndef _WIN32
#define POLL_FIELDS_MAX 16
static uint64_t poll_addresses[POLL_FIELDS_MAX];
static int poll_count;

static double poll_seconds(void) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (double)now.tv_sec + (double)now.tv_nsec * 1e-9;
}

static void *poll_fields_thread(void *unused) {
    (void)unused;
    const double t0 = poll_seconds();
    long interval_us = 200;
    {
        const char *e = bb_env("BB_POLL_US");
        if (e && *e) interval_us = atol(e);
        if (interval_us < 20) interval_us = 20;
    }
    uint64_t last[POLL_FIELDS_MAX];
    uint64_t changes[POLL_FIELDS_MAX] = {0};
    for (int i = 0; i < poll_count; ++i) {
        last[i] = __atomic_load_n((const uint64_t *)(uintptr_t)poll_addresses[i], __ATOMIC_RELAXED);
        printf("Poll: [%d] %#llx = %#llx at start\n", i, (unsigned long long)poll_addresses[i],
               (unsigned long long)last[i]);
    }
    fflush(stdout);
    /* tv_nsec must stay below 1e9, or nanosleep returns EINVAL at once and this thread spins. */
    if (interval_us > 3600L * 1000 * 1000) interval_us = 3600L * 1000 * 1000;
    const struct timespec pause = {interval_us / 1000000, (interval_us % 1000000) * 1000};
    for (;;) {
        nanosleep(&pause, NULL);
        for (int i = 0; i < poll_count; ++i) {
            const uint64_t value =
                __atomic_load_n((const uint64_t *)(uintptr_t)poll_addresses[i], __ATOMIC_RELAXED);
            if (value == last[i]) continue;
            last[i] = value;
            if (changes[i] < 4096) {
                printf("Poll: [%d] %#llx = %#llx after %.3f ms (change %llu)\n", i,
                       (unsigned long long)poll_addresses[i], (unsigned long long)value,
                       (poll_seconds() - t0) * 1e3, (unsigned long long)++changes[i]);
                fflush(stdout);
            }
        }
    }
    return NULL;
}

void runtime_poll_fields(const char *list) {
    if (!list || !*list) return;
    for (const char *at = list; *at && poll_count < POLL_FIELDS_MAX;) {
        while (*at == ',' || *at == ' ') ++at;
        char *end = NULL;
        const uint64_t address = strtoull(at, &end, 0);
        if (end == at) break;
        at = end;
        if (!address) continue;
        struct iovec local, remote;
        uint64_t probe = 0;
        local.iov_base = &probe;
        local.iov_len = sizeof probe;
        remote.iov_base = (void *)(uintptr_t)address;
        remote.iov_len = sizeof probe;
        if (process_vm_readv(getpid(), &local, 1, &remote, 1, 0) != (ssize_t)sizeof probe) {
            printf("Poll: %#llx is not readable, not polled\n", (unsigned long long)address);
            continue;
        }
        poll_addresses[poll_count++] = address;
    }
    if (!poll_count) return;
    pthread_t thread;
    if (pthread_create(&thread, NULL, poll_fields_thread, NULL) == 0) pthread_detach(thread);
}
#else
void runtime_poll_fields(const char *list) { (void)list; }
#endif
