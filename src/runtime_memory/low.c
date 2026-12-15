// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
/* runtime_memory.c part: the low region [LOW_MIN, USER_MIN) for host-owned memory the guest sees (image, stacks, trampolines).
 * #included by runtime_memory.c in order (one translation unit: it shares that file's
 * statics); not compiled on its own. */
/* Host-owned memory the guest can see (image, stacks, trampolines) lives in
 * [LOW_MIN, USER_MIN): PS4 code packs pointers into 40-bit fields. */
#define LOW_MIN BINE_LOW_MIN
static uintptr_t low_next=LOW_MIN;
/* The guest's address range, reserved before anything else can land there (Windows: one
 * placeholder the game's mappings replace in; Linux needs nothing). */
#if defined(__APPLE__) && defined(__aarch64__)
#include <mach/mach.h>
#include <mach/mach_vm.h>
/* Native arm64 macOS: both ranges are reserved (PROT_NONE) before the guest maps anything, or
 * the host's own memory (Metal, the system allocator) could land where the game later maps with
 * MAP_FIXED. mmap ignores address hints this high up, so the reservation is one fixed allocation,
 * which fails rather than overlap anything. Mappings then replace parts of it with MAP_FIXED, and
 * an unmapped part goes back to PROT_NONE (guest_release). */
static int low_reserved;
static int reserve_guest_range(uintptr_t start, uintptr_t end) {
    mach_vm_address_t at=start;
    if (mach_vm_allocate(mach_task_self(),&at,end-start,VM_FLAGS_FIXED)==KERN_SUCCESS) {
        mprotect((void *)start,end-start,PROT_NONE);
        return 1;
    }
    fprintf(stderr,"Runtime: cannot reserve guest addresses %#lx-%#lx; mapped there:\n",(unsigned long)start,(unsigned long)end);
    for (mach_vm_address_t a=start; a<end;) {
        mach_vm_size_t size=0; vm_region_basic_info_data_64_t info;
        mach_msg_type_number_t count=VM_REGION_BASIC_INFO_COUNT_64; mach_port_t object;
        if (mach_vm_region(mach_task_self(),&a,&size,VM_REGION_BASIC_INFO_64,(vm_region_info_t)&info,&count,&object) || a>=end) break;
        fprintf(stderr,"  %#llx-%#llx\n",(unsigned long long)a,(unsigned long long)(a+size));
        a+=size;
    }
    return 0;
}
#endif
void runtime_memory_reserve(void) {
#ifdef _WIN32
    if (bb_reserve_arena(USER_MIN,USER_MAX)) exit(21);
#elif defined(__APPLE__) && defined(__aarch64__)
    if (!reserve_guest_range(LOW_MIN,USER_MIN) || !reserve_guest_range(USER_MIN,USER_MAX)) exit(21);
    low_reserved=1;
#endif
}
/* Guest memory [address, address+size) is given up: unmapped, or on hosts that reserve the
 * guest's ranges, returned to the reservation so nothing else can be placed there. */
static int guest_release(uintptr_t address, size_t size) {
#if defined(__APPLE__) && defined(__aarch64__)
    if (low_reserved && address>=LOW_MIN && address<USER_MAX && size<=USER_MAX-address)
        return mmap((void *)address,size,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS|MAP_NORESERVE|MAP_FIXED,-1,0)==MAP_FAILED ? -1 : 0;
#endif
    return munmap((void *)address,size);
}
/* bbport: what is mapped in the low region and with which protection (the image's segments, stacks,
 * trampolines), for runtime_memory_low_info: host modules read the game's static pointers
 * there (#282: BBSC took every one for unmapped, no hunter's kit, "?GoodsName?" items). */
typedef struct { uintptr_t start, end; int prot; } LowRange;
#define MAX_LOW_RANGES 2048
static LowRange low_ranges[MAX_LOW_RANGES];
static size_t low_range_count;
/* [start, end) now has `prot` (write lock held); ranges it splits keep theirs around it. */
static void low_record(uintptr_t start, uintptr_t end, int prot) {
    static LowRange kept[MAX_LOW_RANGES]; /* under the write lock; guest threads have small stacks */
    size_t n=0;
    for (size_t i=0;i<low_range_count;++i) {
        const LowRange r=low_ranges[i];
        if (r.end<=start || r.start>=end) { if (n<MAX_LOW_RANGES) kept[n++]=r; continue; }
        if (r.start<start && n<MAX_LOW_RANGES) kept[n++]=(LowRange){r.start,start,r.prot};
        if (r.end>end && n<MAX_LOW_RANGES) kept[n++]=(LowRange){end,r.end,r.prot};
    }
    if (n<MAX_LOW_RANGES) kept[n++]=(LowRange){start,end,prot};
    /* Sorted by start (few entries: insertion sort). */
    for (size_t i=1;i<n;++i) {
        LowRange r=kept[i]; size_t j=i;
        while (j>0 && kept[j-1].start>r.start) { kept[j]=kept[j-1]; --j; }
        kept[j]=r;
    }
    /* Neighbours with the same protection join: every loader mprotect of one page left a range
     * of its own, and past MAX_LOW_RANGES the copy below ran over the variables after
     * low_ranges (Windows: trap_reasons, the write trap table, pointed into the low region). */
    size_t joined=0;
    for (size_t i=0;i<n;++i) {
        if (joined && kept[joined-1].end==kept[i].start && kept[joined-1].prot==kept[i].prot) kept[joined-1].end=kept[i].end;
        else kept[joined++]=kept[i];
    }
    n=joined;
    memcpy(low_ranges,kept,n*sizeof(*kept));
    low_range_count=n;
}
/* bbport: the loader changed the protection of part of the low region (mmap PROT_ bits). */
void runtime_low_protect(uintptr_t start, size_t size, int prot) {
    if (start<LOW_MIN || start>=USER_MIN || !size) return;
    write_lock();
    low_record(start,start+align_up(size,PAGE),prot);
    write_unlock();
}
/* bbport: the low region's mapping holding `address`: 1 with its PS4 protection bits (1 read,
 * 2 write, 4 execute) and its end, 0 when it is not mapped (gaps between segments included). */
int runtime_memory_low_info(uintptr_t address, int *prot, uintptr_t *end) {
    if (address<LOW_MIN || address>=USER_MIN) return 0;
    int found=0;
    read_lock();
    for (size_t i=0;i<low_range_count;++i) {
        const LowRange r=low_ranges[i];
        if (address>=r.start && address<r.end) {
            if (r.prot & (PROT_READ|PROT_WRITE|PROT_EXEC)) {
                *prot=((r.prot & PROT_READ) ? 1 : 0) | ((r.prot & PROT_WRITE) ? 2 : 0) | ((r.prot & PROT_EXEC) ? 4 : 0);
                *end=r.end;
                found=1;
            }
            break;
        }
    }
    read_unlock();
    return found;
}
void *runtime_low_map(size_t size, int prot) {
#ifdef _WIN32
    const uint64_t granule=UINT64_C(65536); /* VirtualAlloc places allocations at 64 KiB */
#else
    const uint64_t granule=PAGE;
#endif
    size=align_up(size,PAGE);
    write_lock();
    void *p=MAP_FAILED;
    low_next=align_up(low_next,granule);
#if defined(__APPLE__) && defined(__aarch64__)
    if (low_reserved) {
        /* The reserved range is this process's alone: the bump pointer keeps blocks apart, and one
         * attempt decides (a refusal is about the request, not something already there; retrying
         * further on would walk the whole range). The game's code never runs on the host (bbcpu
         * translates it) and macOS refuses pages both writable and executable: executable
         * requests get readable host pages and are registered with bbcpu as guest code. */
        if (low_next+size<=USER_MIN) {
            const int host_prot=(prot&PROT_EXEC) ? (prot&~PROT_EXEC)|PROT_READ : prot;
            p=mmap((void *)low_next,size,host_prot,MAP_PRIVATE|MAP_ANONYMOUS|MAP_FIXED,-1,0);
            if (p!=MAP_FAILED) {
                low_next=align_up(low_next+size+PAGE,granule); /* unmapped gap catches overruns */
                if (prot&PROT_EXEC) bbcpu_add_guest_code((uintptr_t)p,size);
            }
        }
    } else
#endif
    while (low_next+size<=USER_MIN) {
        p=mmap((void *)low_next,size,prot,MAP_PRIVATE|MAP_ANONYMOUS|MAP_FIXED_NOREPLACE,-1,0);
        low_next=align_up(low_next+size+PAGE,granule); /* unmapped gap catches overruns */
        if (p!=MAP_FAILED) break;
    }
    if (p!=MAP_FAILED) low_record((uintptr_t)p,(uintptr_t)p+size,prot);
#ifdef _WIN32
    fprintf(stderr,"Runtime: low memory %p+%#zx (prot %d)\n",p==MAP_FAILED ? NULL : p,size,prot);
#endif
    write_unlock();
    return p==MAP_FAILED ? NULL : p;
}
#if defined(__APPLE__) && defined(__aarch64__)
#include <errno.h>
#include <os/lock.h>
/* ---- The runtime's heap in the low range (src/runtime_heap.h) ----
 * Linux keeps the whole host heap low (the non-PIE brk heap); macOS's allocator places it far
 * above the 40 bits the game keeps of the pointers it is given. Blocks are power-of-two classes
 * with free lists, carved from 64 MiB chunks of the low range; nothing goes back to the system.
 * Pointers outside the low range belong to the system allocator. Before the low range is
 * reserved (nothing the guest sees exists yet) the system allocator serves, and the range
 * stays untouched for the reservation. */
typedef struct { uint32_t cls, offset; uint64_t size; } HeapHeader; /* before each block */
_Static_assert(sizeof(HeapHeader)==16,"heap blocks stay 16-byte aligned");
#define HEAP_CLASSES 48
#define HEAP_ALIGNED UINT32_C(0xffffffff) /* header of an aligned_alloc block inside a larger one */
#define HEAP_CHUNK (UINT64_C(64) << 20)
static os_unfair_lock heap_lock=OS_UNFAIR_LOCK_INIT;
static void *heap_free_list[HEAP_CLASSES];
static unsigned char *chunk_at, *chunk_end;
static int heap_owns(const void *p) { return (uintptr_t)p>=LOW_MIN && (uintptr_t)p<USER_MIN; }
static unsigned heap_class(size_t total) {
    unsigned c=4;
    while (((size_t)1<<c)<total) ++c;
    return c;
}
void *runtime_low_malloc(size_t size) {
    if (size>(SIZE_MAX>>2)) { errno=ENOMEM; return NULL; }
    if (!low_reserved) return malloc(size); /* the range is not this process's yet */
    const unsigned c=heap_class(size+sizeof(HeapHeader));
    const size_t block=(size_t)1<<c;
    HeapHeader *h=NULL;
    os_unfair_lock_lock(&heap_lock);
    if (c<HEAP_CLASSES && heap_free_list[c]) {
        h=heap_free_list[c];
        memcpy(&heap_free_list[c],(unsigned char *)h+sizeof(HeapHeader),sizeof(void *));
    } else if (block>=HEAP_CHUNK) {
        h=runtime_low_map(block,PROT_READ|PROT_WRITE);
    } else {
        if (!chunk_at || (size_t)(chunk_end-chunk_at)<block) {
            chunk_at=runtime_low_map(HEAP_CHUNK,PROT_READ|PROT_WRITE);
            chunk_end=chunk_at ? chunk_at+HEAP_CHUNK : NULL;
        }
        if (chunk_at) { h=(HeapHeader *)chunk_at; chunk_at+=block; }
    }
    os_unfair_lock_unlock(&heap_lock);
    if (!h) { errno=ENOMEM; return NULL; }
    h->cls=c; h->offset=0; h->size=size;
    return h+1;
}
void runtime_low_free(void *p) {
    if (!p) return;
    if (!heap_owns(p)) { free(p); return; }
    HeapHeader *h=(HeapHeader *)p-1;
    if (h->cls==HEAP_ALIGNED) { runtime_low_free((unsigned char *)p-h->offset); return; }
    if (h->cls>=HEAP_CLASSES) { fputs("Runtime: invalid free of a low heap block\n",stderr); abort(); }
    os_unfair_lock_lock(&heap_lock);
    memcpy(p,&heap_free_list[h->cls],sizeof(void *));
    heap_free_list[h->cls]=h;
    os_unfair_lock_unlock(&heap_lock);
}
static size_t heap_usable(void *p) {
    HeapHeader *h=(HeapHeader *)p-1;
    if (h->cls==HEAP_ALIGNED) return h->size;
    return ((size_t)1<<h->cls)-sizeof(HeapHeader);
}
void *runtime_low_calloc(size_t count, size_t size) {
    if (size && count>SIZE_MAX/size) { errno=ENOMEM; return NULL; }
    void *p=runtime_low_malloc(count*size);
    if (p) memset(p,0,count*size); /* reused blocks are not clean */
    return p;
}
void *runtime_low_realloc(void *p, size_t size) {
    if (!p) return runtime_low_malloc(size);
    if (!heap_owns(p)) return realloc(p,size);
    const size_t room=heap_usable(p);
    if (size<=room && ((HeapHeader *)p-1)->cls!=HEAP_ALIGNED) { ((HeapHeader *)p-1)->size=size; return p; }
    void *q=runtime_low_malloc(size);
    if (!q) return NULL;
    memcpy(q,p,size<room ? size : room);
    runtime_low_free(p);
    return q;
}
void *runtime_low_aligned_alloc(size_t alignment, size_t size) {
    if (!alignment || (alignment&(alignment-1))) { errno=EINVAL; return NULL; }
    if (alignment<=16) return runtime_low_malloc(size);
    if (size>SIZE_MAX-alignment) { errno=ENOMEM; return NULL; }
    unsigned char *raw=runtime_low_malloc(size+alignment);
    if (!raw) return NULL;
    unsigned char *p=(unsigned char *)(((uintptr_t)raw+alignment-1)&~(uintptr_t)(alignment-1));
    if (p==raw) return p;
    HeapHeader *h=(HeapHeader *)p-1; /* p-raw >= 16: both are 16-byte aligned */
    h->cls=HEAP_ALIGNED; h->offset=(uint32_t)(p-raw); h->size=size;
    return p;
}
#endif
