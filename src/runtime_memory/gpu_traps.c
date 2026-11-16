// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
/* runtime_memory.c part: GPU hooks, CPU write notes and write traps, writes and reads through the backing view, region queries for the GPU, the report.
 * #included by runtime_memory.c in order (one translation unit: it shares that file's
 * statics); not compiled on its own. */
/* bbport BB_CHUNK_COHERENCE: the GPU side's per-64-KiB-chunk change counters (gpu/memory/chunk_epoch.h),
 * bumped wherever CPU-side data may have changed under a binding memo: every libc/file/host write
 * (before any watch bit is looked at), and each lift of a write trap (a store may follow it with
 * no fault). NULL until the GPU side installs it. */
static GpuRange hook_chunk_bump;
void runtime_memory_set_chunk_bump_hook(GpuRange hook) { __atomic_store_n(&hook_chunk_bump,hook,__ATOMIC_RELEASE); }
static void chunk_bump(uintptr_t address, uint64_t size) {
    GpuRange hook=__atomic_load_n(&hook_chunk_bump,__ATOMIC_ACQUIRE);
    if (hook && size) hook(address,size);
}
void runtime_memory_set_gpu_hooks(GpuRange map, GpuRange unmap, GpuRange invalidate) {
    const char *toggles=bb_env("BB_TOGGLE_FILE");
    static pthread_t watcher;
    if (!watcher && (parse_experiment_cycle() || toggles)) pthread_create(&watcher,NULL,toggle_watcher,(void *)toggles);
    write_lock();
    hook_map=map; hook_unmap=unmap; hook_invalidate=invalidate;
    for (size_t i=0;i<vma_count;++i) if (vmas[i].kind!=KIND_RESERVED) queue_hook(HOOK_MAP,vmas[i].start,vmas[i].end-vmas[i].start);
    write_unlock();
    flush_hooks();
}
/* bbport: the CPU is about to write [address, address+size) without the guest's code doing it
 * (a file read into it): the GPU side is told first (Rasterizer::InvalidateMemory), for the parts
 * the GPU can access, as a driver is told of a resource update. Its write tracking then has
 * nothing to catch there. */
void runtime_memory_set_note_write_hook(GpuRange note) { hook_note_write=note; }
void runtime_memory_note_write(uintptr_t address, uint64_t size) {
    chunk_bump(address,size);
    if (!hook_invalidate || !size) return;
    uintptr_t starts[8], ends[8];
    int n=0;
    read_lock();
    for (size_t i=vma_index(address); i<vma_count && vmas[i].start<address+size && n<8; ++i) {
        if (vmas[i].kind==KIND_RESERVED || !(vmas[i].prot & 0x30)) continue;
        starts[n]=vmas[i].start>address ? vmas[i].start : address;
        ends[n]=vmas[i].end<address+size ? vmas[i].end : address+size;
        ++n;
    }
    read_unlock();
    GpuRange hook=hook_note_write ? hook_note_write : hook_invalidate;
    for (int i=0;i<n;++i) hook(starts[i],ends[i]-starts[i]);
}
/* bbport: pages whose CPU writes the GPU side must hear
 * of (a VRAM copy of them, a texture made from them), one bit per 4 KiB page below 2^40. The GPU
 * side sets and clears them where it used to protect; the writers it cannot see coming (libc
 * imports, file reads, hooked game code) check them after writing and tell it, as a driver is
 * told of a resource update. */
#define WATCH_LIMIT (1ull<<40)
#include "../../gpu/shim/bb_env.h"
static _Atomic(uint64_t) *write_watch;
static GpuRange hook_cpu_write;
void runtime_memory_set_cpu_write_hook(GpuRange hook) {
    if (!write_watch) {
        void *bits=mmap(NULL,WATCH_LIMIT>>15,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS|MAP_NORESERVE,-1,0);
        if (bits==MAP_FAILED) { perror("bbport: write watch bitmap"); return; }
#ifdef _WIN32
        fprintf(stderr,"Runtime: write watch bitmap at %p\n",bits);
#endif
        write_watch=bits;
    }
    hook_cpu_write=hook;
}
void runtime_memory_set_write_watch(uintptr_t address, uint64_t size, int watch) {
    if (!write_watch || !size || address>=WATCH_LIMIT) return;
    if (!watch) chunk_bump(address,size); /* before the bits go: a store may follow with no report */
    uint64_t first=address>>12, last=(address+size-1)>>12;
    if (last>=(WATCH_LIMIT>>12)) last=(WATCH_LIMIT>>12)-1;
    for (uint64_t word=first>>6; word<=last>>6; ++word) {
        const uint64_t lo=word==first>>6 ? first&63 : 0, hi=word==last>>6 ? last&63 : 63;
        const uint64_t mask=(hi==63 ? ~0ull : (2ull<<hi)-1) & ~((1ull<<lo)-1);
        if (watch) atomic_fetch_or_explicit(&write_watch[word],mask,memory_order_release);
        else atomic_fetch_and_explicit(&write_watch[word],~mask,memory_order_release);
    }
}
void runtime_memory_note_cpu_write(uintptr_t address, uint64_t size) {
    /* BB_WRITE_LOG_RANGE: the GPU side's writes are logged where they are made; this is the other
     * half — our own copies into guest memory (libc imports, file reads) that land in the watched
     * range. Checked before the store's bookkeeping: a wrong destination is caught even when the
     * page is not GPU-visible and even in a run that never faults. */
    static const char *range_env; static uint64_t range_address, range_size; static int range_checked, range_printed;
    if (!range_checked) {
        range_checked=1;
        range_env=bb_env("BB_WRITE_LOG_RANGE");
        if (range_env && *range_env) {
            char *end=NULL;
            range_address=strtoull(range_env,&end,0);
            range_size=(end && *end==':') ? strtoull(end+1,NULL,0) : 0x400;
            if (!range_size) range_size=0x400;
        }
    }
    if (range_address && size && range_printed<64 && address<range_address+range_size &&
        range_address<address+size) {
        uint64_t first=0;
        memcpy(&first,(const void *)address,(size_t)(size<8 ? size : 8));
        fprintf(stderr,"Runtime: CPU write into watched range at %#llx +%llu first %#llx\n",
                (unsigned long long)address,(unsigned long long)size,(unsigned long long)first);
        ++range_printed;
    }
    chunk_bump(address,size); /* after the store, unconditionally: guest_memset/memcpy/memmove, file reads */
    if (!write_watch || !size || address>=WATCH_LIMIT || address+size>WATCH_LIMIT) return;
    const uint64_t first=address>>12, last=(address+size-1)>>12;
    for (uint64_t word=first>>6; word<=last>>6; ++word) {
        const uint64_t lo=word==first>>6 ? first&63 : 0, hi=word==last>>6 ? last&63 : 63;
        const uint64_t mask=(hi==63 ? ~0ull : (2ull<<hi)-1) & ~((1ull<<lo)-1);
        if (atomic_load_explicit(&write_watch[word],memory_order_acquire) & mask) {
            hook_cpu_write(address,size);
            return;
        }
    }
}
/* bbport: write traps the GPU side keeps on guest pages, by reason (bits: a VRAM copy of the page,
 * an image made from it, ...). A page with any reason is read-only for the game even where its
 * own protection allows writes; the fault goes to the GPU library's handlers, and each clears
 * only its own reason. One owner for these protections: the layer's VRAM copies and the texture
 * cache trap the same pages, and one's unprotect must not drop the other's trap. Reasons from 16 up
 * trap reads too (no access: the page's data is newer elsewhere, a VRAM copy). Lock order: the
 * runtime's lock, then trap_mutex (as kernel_mprotect, which keeps the traps). */
#define TRAP_LIMIT (1ull<<40)
#define TRAP_NO_ACCESS 0xf0u
static uint8_t *trap_reasons; /* one byte per 4 KiB page below TRAP_LIMIT (reserved, not committed) */
static pthread_mutex_t trap_mutex=PTHREAD_MUTEX_INITIALIZER;
/* bbport BB_LIBC_PREWRITE_TRAP: the game's libc copies over trapped pages. Each call that finds
 * a trapped page is handed to the GPU side once, for its whole range, instead of the copy's
 * trapped pages faulting through the kernel (and the trap handler's draw-pipe wait); the owners
 * then lift their reasons in one mprotect per run of pages. The fast path below counts nothing
 * (an atomic per libc copy would cost more than the check); these count the slow path and the
 * faults it saves. */
static _Atomic(uint64_t) g_pre_write_trapped_ranges, g_pre_write_coalesced_pages;
static _Atomic(uint64_t) g_sigsegv_traps;
static _Atomic(uint64_t) trap_stat_mprotects;
/* A page's trap level: 0 none, 1 read-only, 2 no access. */
static int trap_level(uint8_t reasons) { return !reasons ? 0 : (reasons & TRAP_NO_ACCESS) ? 2 : 1; }
/* The pages [a, b) to the game's protection, without write at level 1, without access at 2
 * (runtime lock held). One mprotect per mapping: the count lets the tests see a whole range
 * lifted at once. */
static void trap_apply(uintptr_t a, uintptr_t b, int level) {
    for (size_t i=vma_index(a); i<vma_count && vmas[i].start<b; ++i) {
        if (vmas[i].kind==KIND_RESERVED) continue;
        const uintptr_t s=vmas[i].start>a ? vmas[i].start : a, e=vmas[i].end<b ? vmas[i].end : b;
        const int prot=host_prot(vmas[i].prot);
        mprotect((void *)s,e-s,level==2 ? PROT_NONE : level ? (prot & ~PROT_WRITE) : prot);
        atomic_fetch_add_explicit(&trap_stat_mprotects,1,memory_order_relaxed);
    }
}
/* No traps in [start, end) any more: a mapping replaced or gone (runtime lock held). */
static void trap_forget(uintptr_t start, uintptr_t end, int had_mapping) {
    if (!trap_reasons || start>=TRAP_LIMIT) return;
    if (end>TRAP_LIMIT) end=TRAP_LIMIT;
    pthread_mutex_lock(&trap_mutex);
    for (uintptr_t p=start>>12, pe=(end+4095)>>12; p<pe; ++p)
        __atomic_store_n(&trap_reasons[p],0,__ATOMIC_RELEASE);
    pthread_mutex_unlock(&trap_mutex);
    if (had_mapping || end-start<=(256ull<<20)) chunk_bump(start,end-start); /* larger without mapping: a reservation */
}
/* Pages with traps in [start, end) read-only (or no access) again after the game changed their
 * protection (runtime lock held). */
static void trap_reapply(uintptr_t start, uintptr_t end) {
    if (!trap_reasons || start>=TRAP_LIMIT) return;
    if (end>TRAP_LIMIT) end=TRAP_LIMIT;
    pthread_mutex_lock(&trap_mutex);
    uintptr_t run=0; int run_level=0;
    for (uintptr_t p=start>>12; p<(end+4095)>>12; ++p) {
        const int level=trap_level(trap_reasons[p]);
        if (run && level!=run_level) { trap_apply(run,p<<12,run_level); run=0; }
        if (level && !run) { run=p<<12; run_level=level; }
    }
    if (run) trap_apply(run,end,run_level);
    pthread_mutex_unlock(&trap_mutex);
}
/* Where runtime_memory_trap's time goes (frame statistics' stall lines): waiting for the runtime's
 * lock and trap_mutex, and in the protection changes; calls and bytes changed. */
static _Atomic(uint64_t) trap_stat_wait_ns, trap_stat_apply_ns, trap_stat_calls, trap_stat_bytes;
static uint64_t trap_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC,&ts);
    return (uint64_t)ts.tv_sec*1000000000ull+(uint64_t)ts.tv_nsec;
}
void runtime_memory_trap_stats(uint64_t *wait_ns, uint64_t *apply_ns, uint64_t *calls, uint64_t *bytes) {
    *wait_ns=atomic_load_explicit(&trap_stat_wait_ns,memory_order_relaxed);
    *apply_ns=atomic_load_explicit(&trap_stat_apply_ns,memory_order_relaxed);
    *calls=atomic_load_explicit(&trap_stat_calls,memory_order_relaxed);
    *bytes=atomic_load_explicit(&trap_stat_bytes,memory_order_relaxed);
}
void runtime_memory_trap(uintptr_t address, uint64_t size, unsigned reason, int on) {
    if (!size || address>=TRAP_LIMIT) return;
    if (!trap_reasons) {
        void *bytes=mmap(NULL,TRAP_LIMIT>>12,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS|MAP_NORESERVE,-1,0);
        if (bytes==MAP_FAILED) { perror("bbport: write trap table"); return; }
#ifdef _WIN32
        fprintf(stderr,"Runtime: write trap table at %p\n",bytes);
#endif
        uint8_t *expected=NULL;
        if (!__atomic_compare_exchange_n(&trap_reasons,&expected,(uint8_t *)bytes,0,__ATOMIC_ACQ_REL,__ATOMIC_ACQUIRE))
            munmap(bytes,TRAP_LIMIT>>12);
    }
    uintptr_t end=size>TRAP_LIMIT-address ? TRAP_LIMIT : address+size;
    const uint64_t t0=trap_now_ns();
    read_lock();
    pthread_mutex_lock(&trap_mutex);
    const uint64_t t1=trap_now_ns();
    /* Runs of pages whose trap level changes, one mprotect each.
     * Ordering when a trap lifts: trap_reasons=0 (release) -> chunk_bump (acq_rel) -> mprotect:
     * a memo stored while trapped has its digest outdated by chunk_bump before any store can pass
     * mprotect; a memo stored after trap_reasons=0 sees !Trapped() and stays on GlobalFlag.
     * Ordering when a trap arms: trap_reasons!=0 (release) -> mprotect -> chunk_bump (acq_rel):
     * fault handlers see trap_reasons!=0 at once, while any store that completed before mprotect's
     * TLB shootdown is ordered before chunk_bump and cannot leave stale bytes under the new digest. */
    uintptr_t run=0; int run_level=0;
    uint64_t changed=0;
    uintptr_t lifted_first=~(uintptr_t)0, lifted_last=0; /* pages that become writable */
    uintptr_t armed_first=~(uintptr_t)0, armed_last=0;   /* pages that gain their first trap */
    const uintptr_t first=address>>12, last=(end-1)>>12;
    for (uintptr_t p=first; p<=last; ++p) {
        const uint8_t old=trap_reasons[p], now=on ? (uint8_t)(old|reason) : (uint8_t)(old & ~reason);
        if (old!=now) __atomic_store_n(&trap_reasons[p],now,__ATOMIC_RELEASE);
        if (old && !now) { if (p<lifted_first) lifted_first=p; lifted_last=p; }
        if (!old && now) { if (p<armed_first) armed_first=p; armed_last=p; }
        const int level=trap_level(now), change=trap_level(old)!=level;
        if (run && (!change || level!=run_level)) {
            if (lifted_first<=lifted_last) {
                chunk_bump(lifted_first<<12,(lifted_last+1-lifted_first)<<12);
                lifted_first=~(uintptr_t)0; lifted_last=0;
            }
            changed+=(p<<12)-run; trap_apply(run,p<<12,run_level); run=0;
            if (armed_first<=armed_last) {
                chunk_bump(armed_first<<12,(armed_last+1-armed_first)<<12);
                armed_first=~(uintptr_t)0; armed_last=0;
            }
        }
        if (change && !run) { run=p<<12; run_level=level; }
    }
    if (lifted_first<=lifted_last) chunk_bump(lifted_first<<12,(lifted_last+1-lifted_first)<<12);
    if (run) { changed+=((last+1)<<12)-run; trap_apply(run,(last+1)<<12,run_level); }
    if (armed_first<=armed_last) chunk_bump(armed_first<<12,(armed_last+1-armed_first)<<12);
    pthread_mutex_unlock(&trap_mutex);
    read_unlock();
    const uint64_t t2=trap_now_ns();
    atomic_fetch_add_explicit(&trap_stat_wait_ns,t1-t0,memory_order_relaxed);
    atomic_fetch_add_explicit(&trap_stat_apply_ns,t2-t1,memory_order_relaxed);
    atomic_fetch_add_explicit(&trap_stat_calls,1,memory_order_relaxed);
    atomic_fetch_add_explicit(&trap_stat_bytes,changed,memory_order_relaxed);
}
/* bbport BB_LIBC_PREWRITE_TRAP: how many pages of [first, last] hold a reason? The common case
 * (host memory, untouched guest pages) is zero bytes: eight pages per atomic load, no lock. A
 * load racing an arm may miss it (the arm's mprotect then faults, the handler takes it); a load
 * racing a lift reads a value at least as new as the caller's range check. The table is mmap'd
 * page-aligned, so the word loads are aligned. */
static uint64_t trap_table_pages(const uint8_t *table, uintptr_t first, uintptr_t last) {
    uint64_t pages=0;
    uintptr_t p=first;
    for (; p<=last && (p&7); ++p)
        pages+=__atomic_load_n(&table[p],__ATOMIC_RELAXED)!=0;
    for (; p+7<=last; p+=8) {
        const uint64_t word=__atomic_load_n((const uint64_t *)(const void *)(table+p),
                                            __ATOMIC_RELAXED);
        if (word)
            for (unsigned i=0;i<8;++i) pages+=((word>>(i*8))&0xffu)!=0;
    }
    for (; p<=last; ++p)
        pages+=__atomic_load_n(&table[p],__ATOMIC_RELAXED)!=0;
    return pages;
}
/* The work both entries share: no syscall, no lock and no atomic read-modify-write in the
 * no-trap path (every guest memcpy, memset and memmove goes through here), one GPU-side call for
 * the whole range otherwise. The
 * runtime does not clear trap_reasons here: a page can hold Mirror and Image traps at once, and
 * each owner (the layer's armed blocks, the images' watchers) keeps state beside it; the owners
 * lift their reasons, runtime_memory_trap coalesces the pages into one mprotect per run. */
static void prewrite_range(uintptr_t address, uint64_t size) {
    const uint8_t *table=__atomic_load_n(&trap_reasons,__ATOMIC_ACQUIRE);
    if (!table || !size || address>=TRAP_LIMIT || !hook_cpu_write) return;
    const uint64_t end=size>TRAP_LIMIT-address ? TRAP_LIMIT : address+size;
    const uintptr_t first=address>>12, last=(end-1)>>12;
    const uint64_t pages=trap_table_pages(table,first,last);
    if (!pages) return;
    atomic_fetch_add_explicit(&g_pre_write_trapped_ranges,1,memory_order_relaxed);
    atomic_fetch_add_explicit(&g_pre_write_coalesced_pages,pages,memory_order_relaxed);
    hook_cpu_write(address,end-address);
}
/* The game's libc copies (runtime.c) call this before landing. BB_LIBC_PREWRITE_TRAP=0 turns
 * it off (the copy faults through the kernel: the comparison of the old path). */
void bb_gpu_pre_write_range(void *dst, size_t size) {
    /* Read once: the game's copies are hot (a getenv per copy would cost more than the check).
     * Two threads racing on the first copy store the same value. */
    static _Atomic int disabled=-1;
    int off=atomic_load_explicit(&disabled,memory_order_relaxed);
    if (off<0) {
        off=bb_env_off("BB_LIBC_PREWRITE_TRAP");
        atomic_store_explicit(&disabled,off,memory_order_relaxed);
    }
    if (!off) prewrite_range((uintptr_t)dst,size);
}
/* File reads (runtime_file.c): same fast scan, no toggle (their streamed pages already made
 * 12-15 thousand faults a second before the pre-write path). */
void runtime_memory_prepare_cpu_write(uintptr_t address, uint64_t size) {
    prewrite_range(address,size);
}
/* bbport: what the pre-write path did, for the runtime report and the tests. `coalesced_pages`
 * counts the pages of the handed ranges that held a reason (not every page of the copy);
 * `mprotects` is every protection change attempted on the trap table (arming and lifting). */
void runtime_memory_prewrite_stats(uint64_t *trapped_ranges, uint64_t *coalesced_pages,
                                   uint64_t *mprotects, uint64_t *sigsegv_traps) {
    if (trapped_ranges) *trapped_ranges=atomic_load_explicit(&g_pre_write_trapped_ranges,memory_order_relaxed);
    if (coalesced_pages) *coalesced_pages=atomic_load_explicit(&g_pre_write_coalesced_pages,memory_order_relaxed);
    if (mprotects) *mprotects=atomic_load_explicit(&trap_stat_mprotects,memory_order_relaxed);
    if (sigsegv_traps) *sigsegv_traps=atomic_load_explicit(&g_sigsegv_traps,memory_order_relaxed);
}
/* probe.c: a SIGSEGV the GPU side handled (the trap the pre-write path works to avoid). */
void runtime_memory_note_sigsegv(void) {
    atomic_fetch_add_explicit(&g_sigsegv_traps,1,memory_order_relaxed);
}
unsigned runtime_memory_trap_reasons(uintptr_t address) {
    const uint8_t *table=__atomic_load_n(&trap_reasons,__ATOMIC_ACQUIRE);
    return table && address<TRAP_LIMIT ? __atomic_load_n(&table[address>>12],__ATOMIC_ACQUIRE) : 0;
}
/* bbport BB_CHUNK_COHERENCE: 1 when every page of [address, address+size) has a write trap. */
int runtime_memory_trap_covered(uintptr_t address, uint64_t size) {
    const uint8_t *table=__atomic_load_n(&trap_reasons,__ATOMIC_ACQUIRE);
    if (!table || !size || address>=TRAP_LIMIT || size>TRAP_LIMIT-address) return 0;
    uint64_t p=address>>12;
    const uint64_t last=(address+size-1)>>12;
    while (p<=last && (p&7)!=0) {
        if (!__atomic_load_n(&table[p],__ATOMIC_RELAXED)) return 0;
        ++p;
    }
    while (p+7<=last) {
        uint64_t w;
        __builtin_memcpy(&w, &table[p], sizeof(w));
        if (((w - 0x0101010101010101ULL) & ~w & 0x8080808080808080ULL) != 0) return 0;
        p += 8;
    }
    for (; p<=last; ++p)
        if (!__atomic_load_n(&table[p],__ATOMIC_RELAXED)) return 0;
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    return 1;
}
/* bbport: where direct memory at a guest address lives (the GPU uses the game's
 * memory where it is): its offset in direct memory and the end of the mapping, which is contiguous
 * there. 0 for anything else (flexible memory, reserved or unmapped addresses). */
int runtime_memory_direct_phys(uintptr_t address, uint64_t *phys, uintptr_t *end) {
    read_lock();
    const size_t i=vma_index(address);
    const int ok = i<vma_count && vmas[i].start<=address && address<vmas[i].end && vmas[i].kind==KIND_DIRECT;
    if (ok) {
        *phys=vmas[i].phys+(address-vmas[i].start);
        *end=vmas[i].end;
    }
    read_unlock();
    return ok;
}
/* bbport: protection and direct memory type of the mapping at address (type -1: not direct
 * memory); 0 when nothing is mapped there. */
int runtime_memory_vma_info(uintptr_t address, int *prot, int *type, uintptr_t *end) {
    read_lock();
    const size_t i=vma_index(address);
    const int ok = i<vma_count && vmas[i].start<=address && vmas[i].kind!=KIND_RESERVED;
    if (ok) {
        *prot=vmas[i].prot;
        *type=vmas[i].kind==KIND_DIRECT ? vmas[i].type : -1;
        *end=vmas[i].end;
    }
    read_unlock();
    return ok;
}
/* Writes through the backing view; 0 when part of the range has no backing. */
/* Guest-visible writes from the GPU side (fence labels, WriteData, downloads): every byte is
 * stored once. glibc's memcpy copies 4-7 bytes as two overlapping 4-byte stores (the same
 * 4 bytes twice for a 4-byte label): a thread preempted between them stored the label again
 * after the guest had seen it and freed the block that held it (a free-list link ending in
 * 0x00000004: guest fault 0x263b8e7). Aligned 2, 4 and 8-byte pieces are single stores. */
static void store_once(unsigned char *dst, const unsigned char *src, uint64_t n) {
    if (n > 64) { memcpy(dst,src,n); return; }
    while (n) {
        const uintptr_t at=(uintptr_t)dst;
        if (n>=8 && !(at&7)) { uint64_t v; memcpy(&v,src,8); __atomic_store_n((uint64_t *)dst,v,__ATOMIC_RELEASE); dst+=8; src+=8; n-=8; }
        else if (n>=4 && !(at&3)) { uint32_t v; memcpy(&v,src,4); __atomic_store_n((uint32_t *)dst,v,__ATOMIC_RELEASE); dst+=4; src+=4; n-=4; }
        else if (n>=2 && !(at&1)) { uint16_t v; memcpy(&v,src,2); __atomic_store_n((uint16_t *)dst,v,__ATOMIC_RELEASE); dst+=2; src+=2; n-=2; }
        else { __atomic_store_n(dst,*src,__ATOMIC_RELEASE); ++dst; ++src; --n; }
    }
}
/* A host write to private memory is a write to the guest's own pages: pages with write traps are
 * opened for it and closed again (read lock held). A guest thread writing those pages meanwhile is
 * not caught: the price of one view. */
static void private_store(unsigned char *dst, const unsigned char *src, uint64_t n) {
    const uintptr_t a=(uintptr_t)dst&~(uintptr_t)(PAGE-1), b=((uintptr_t)dst+n+PAGE-1)&~(uintptr_t)(PAGE-1);
    int trapped=0;
    if (trap_reasons && b<=TRAP_LIMIT) {
        pthread_mutex_lock(&trap_mutex);
        for (uintptr_t p=a>>12; p<(b>>12) && !trapped; ++p) trapped=trap_reasons[p]!=0;
        if (!trapped) pthread_mutex_unlock(&trap_mutex);
    }
    if (trapped) {
        trap_apply(a,b,0);
        store_once(dst,src,n);
        for (uintptr_t p=a>>12; p<(b>>12); ++p) trap_apply(p<<12,(p+1)<<12,trap_level(trap_reasons[p]));
        pthread_mutex_unlock(&trap_mutex);
    } else {
        store_once(dst,src,n);
    }
}
int runtime_memory_write_backing(uintptr_t address, const void *data, uint64_t size) {
    read_lock();
    int ok=1;
    uintptr_t at=address;
    for (uintptr_t end=address+size; at<end && ok;) {
        size_t i=vma_index(at);
        if (i==vma_count || vmas[i].start>at || vmas[i].kind==KIND_RESERVED) { ok=0; break; }
        uint64_t n=(vmas[i].end<end ? vmas[i].end : end)-at;
        unsigned char *dst=backing_at(vmas[i].phys+(at-vmas[i].start));
        if (private_import && dst==(unsigned char *)at) private_store(dst,(const unsigned char *)data+(at-address),n);
        else store_once(dst,(const unsigned char *)data+(at-address),n);
        at+=n;
    }
    read_unlock();
    if (at>address) chunk_bump(address,at-address);
    return ok;
}
/* Reads through the backing view: the host's copies of guest memory (uploads), which the GPU's
 * read protection (BB_READBACKS=2: GPU-written pages) must not stop. A fault there would ask the
 * GPU thread for a readback while it waits for these very copies (a hang at start). Gaps read
 * as zeros. */
void runtime_memory_read_backing(uintptr_t address, void *data, uint64_t size) {
    unsigned char *out=data;
    read_lock();
    for (uintptr_t at=address, end=address+size; at<end;) {
        const size_t i=vma_index(at);
        uint64_t n;
        if (i<vma_count && vmas[i].start<=at && vmas[i].kind!=KIND_RESERVED) {
            n=(vmas[i].end<end ? vmas[i].end : end)-at;
            memcpy(out+(at-address),backing_at(vmas[i].phys+(at-vmas[i].start)),n);
        } else {
            const uintptr_t next=i==vma_count ? end : vmas[i].start>at ? vmas[i].start : vmas[i].end;
            n=(next<end ? next : end)-at;
            memset(out+(at-address),0,n);
        }
        at+=n;
    }
    read_unlock();
}
/* Per-thread cache of recently found regions for the GPU's per-draw queries:
 * entries hold for as long as the table generation they were read at. */
#define REGION_CACHE_SIZE 32
typedef struct { uint64_t generation; uintptr_t start, end; int kind; } CachedRegion;
static __thread CachedRegion region_cache[REGION_CACHE_SIZE];
static __thread unsigned region_cache_next;
static __thread unsigned region_cache_mru;
static const CachedRegion *cached_region(uintptr_t address) {
    uint64_t generation=__atomic_load_n(&table_generation,__ATOMIC_ACQUIRE);
    if (generation & 1) return NULL;
    const CachedRegion *mru=&region_cache[region_cache_mru];
    if (mru->generation==generation && mru->end && mru->start<=address && address<mru->end) return mru;
    for (unsigned i=0;i<REGION_CACHE_SIZE;++i) {
        const CachedRegion *c=&region_cache[i];
        if (c->generation==generation && c->end && c->start<=address && address<c->end) {
            region_cache_mru=i;
            return c;
        }
    }
    return NULL;
}
/* Called under the read lock after a lookup of address. */
static void cache_region(size_t i) {
    uint64_t generation=__atomic_load_n(&table_generation,__ATOMIC_ACQUIRE);
    if (i==vma_count || (generation & 1)) return;
    unsigned slot=region_cache_next++ % REGION_CACHE_SIZE;
    region_cache[slot]=(CachedRegion){generation,vmas[i].start,vmas[i].end,vmas[i].kind};
    region_cache_mru=slot;
}
/* The mapping table's generation (odd while it changes): callers cache regions against it. */
const uint64_t *runtime_memory_generation(void) { return &table_generation; }
/* Mapped length from address, up to size, across adjacent mappings. */
uint64_t runtime_memory_clamp(uintptr_t address, uint64_t size) {
    const CachedRegion *c=(runtime_disabled_optimizations & 1) ? NULL : cached_region(address);
    if (c && c->kind!=KIND_RESERVED && size<=c->end-address) return size;
    read_lock();
    { size_t i=vma_index(address); if (i<vma_count && vmas[i].start<=address) cache_region(i); }
    uint64_t length=0;
    for (size_t i=vma_index(address); i<vma_count && length<size; ++i) {
        if (vmas[i].start>address+length || vmas[i].kind==KIND_RESERVED) break;
        length=vmas[i].end-address;
    }
    read_unlock();
    return length<size ? length : size;
}
/* Region around address: [start,end) mapped or a gap; 0 past the last mapping. */
int runtime_memory_region(uintptr_t address, uintptr_t *start, uintptr_t *end, int *mapped) {
    const CachedRegion *c=(runtime_disabled_optimizations & 1) ? NULL : cached_region(address);
    if (c) { *start=c->start; *end=c->end; *mapped=c->kind!=KIND_RESERVED; return 1; }
    read_lock();
    size_t i=vma_index(address);
    int found=i<vma_count;
    if (found && vmas[i].start<=address) {
        cache_region(i);
        *start=vmas[i].start; *end=vmas[i].end; *mapped=vmas[i].kind!=KIND_RESERVED;
    } else if (found) {
        *start=i ? vmas[i-1].end : 0; *end=vmas[i].start; *mapped=0;
    }
    read_unlock();
    return found;
}
/* GPU page tracking: restrict host access, never beyond the guest's own protection. */
void runtime_memory_gpu_protect(uintptr_t address, uint64_t size, int read, int write) {
    read_lock();
    for (size_t i=vma_index(address); i<vma_count && vmas[i].start<address+size; ++i) {
        if (vmas[i].kind==KIND_RESERVED) continue;
        uintptr_t a=vmas[i].start>address ? vmas[i].start : address;
        uintptr_t b=vmas[i].end<address+size ? vmas[i].end : address+size;
        int guest=host_prot(vmas[i].prot);
        int want=(read ? PROT_READ : 0)|(write ? PROT_WRITE|PROT_READ : 0)|(guest & PROT_EXEC);
        mprotect((void *)a,b-a,guest & want);
    }
    read_unlock();
}
/* Host view of a guest range, for the GPU backend: the range must be mapped. */
int runtime_memory_is_mapped(uintptr_t address, uint64_t size) {
    const CachedRegion *c=(runtime_disabled_optimizations & 1) ? NULL : cached_region(address);
    if (c && c->kind!=KIND_RESERVED && size<=c->end-address) return 1;
    read_lock();
    { size_t i=vma_index(address); if (i<vma_count && vmas[i].start<=address) cache_region(i); }
    int result=covered(address,address+size,0);
    read_unlock();
    return result;
}
void runtime_memory_report(void) {
    printf("Runtime: direct memory allocations=%zu, maps=%zu, live=%" PRIu64 ", budget=%" PRIu64 "\n",
           allocations, maps, live_bytes, POOL_SIZE);
    printf("Runtime: flexible maps=%zu, in use=%" PRIu64 ", protects=%zu, queries=%zu, regions=%zu\n",
           flexible_maps, flexible_bytes, protects, queries, vma_count);
    printf("Runtime: pre-write %" PRIu64 " ranges / %" PRIu64 " pages, %" PRIu64
           " trap mprotects, %" PRIu64 " GPU SIGSEGV traps\n",
           atomic_load_explicit(&g_pre_write_trapped_ranges,memory_order_relaxed),
           atomic_load_explicit(&g_pre_write_coalesced_pages,memory_order_relaxed),
           atomic_load_explicit(&trap_stat_mprotects,memory_order_relaxed),
           atomic_load_explicit(&g_sigsegv_traps,memory_order_relaxed));
}
