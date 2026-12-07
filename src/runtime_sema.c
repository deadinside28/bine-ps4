// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
/* Kernel semaphores: 32-bit IDs, counted tokens and FIFO waiters.
 * Priority-ordered semaphores are approximated by FIFO order. */
#define _GNU_SOURCE
#include "runtime.h"
#include "runtime_env.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <errno.h>
#include <time.h>
/* The kernel error range: 0x8002 in the high half, the BSD error number in the low one
 * (EINVAL 22, EBUSY 16, ETIMEDOUT 60, ...). sceKernel* calls return these as int32_t. */
#define SCE_KERNEL_ERROR(n) ((int32_t)(UINT32_C(0x80020000) | (uint32_t)(n)))
#define ERR(n) SCE_KERNEL_ERROR(n)
typedef struct Waiter {
    pthread_cond_t *event;
    struct Waiter *next;
    int32_t need;   /* tokens this waiter asked for */
    int32_t result; /* 0, or the error it woke up with */
    int done;       /* woken: the semaphore no longer owns it */
} Waiter;
enum { SEMA_FAST_SLOTS = 4096 };
typedef struct Sema {
    pthread_mutex_t lock;
    uint32_t id, attr;
    int32_t count, initial, maximum;
    unsigned active;
    int deleted;
    Waiter *first;
    struct Sema *next;
    struct Sema *free_next;
} Sema;
static pthread_mutex_t registry_lock=PTHREAD_MUTEX_INITIALIZER;
static Sema *fast_slots[SEMA_FAST_SLOTS];
static Sema *overflow_list;
static Sema *free_list;
static uint32_t next_id=1;
static size_t created, deleted, acquired, signaled, timed_out;
static int trace_sema_state=-1;
static int trace_sema_enabled(void) {
    int v=__atomic_load_n(&trace_sema_state,__ATOMIC_RELAXED);
    if (__builtin_expect(v<0,0)) {
        v=bb_env("BB_TRACE_SEMA")!=NULL;
        __atomic_store_n(&trace_sema_state,v,__ATOMIC_RELEASE);
    }
    return v;
}
static void host_check(int e) {
    if (e) { fprintf(stderr,"STOP: semaphore host error %d\n",e); exit(21); }
}
/* Per-thread heap-allocated condition variable (destroyed on thread exit via pthread_key_t;
 * zero static PT_TLS growth, avoids per-wait condattr_init/setclock/cond_init/destroy). */
static pthread_key_t waiter_cond_key;
static pthread_once_t waiter_cond_once=PTHREAD_ONCE_INIT;
static void waiter_cond_destroy(void *p) {
    if (!p) return;
    pthread_cond_destroy((pthread_cond_t *)p);
    free(p);
}
static void waiter_cond_key_init(void) {
    host_check(pthread_key_create(&waiter_cond_key,waiter_cond_destroy));
}
static pthread_cond_t *thread_waiter_cond(void) {
    host_check(pthread_once(&waiter_cond_once,waiter_cond_key_init));
    pthread_cond_t *c=(pthread_cond_t *)pthread_getspecific(waiter_cond_key);
    if (c) return c;
    c=(pthread_cond_t *)malloc(sizeof(*c));
    if (!c) { fputs("STOP: out of memory allocating semaphore condvar\n",stderr); exit(21); }
    pthread_condattr_t attr;
    host_check(pthread_condattr_init(&attr));
    host_check(pthread_condattr_setclock(&attr,RUNTIME_COND_CLOCK));
    host_check(pthread_cond_init(c,&attr));
    host_check(pthread_condattr_destroy(&attr));
    host_check(pthread_setspecific(waiter_cond_key,c));
    return c;
}
/* Acquire the mutex guarding semaphore `id`.
 * Lock order is always registry_lock -> s->lock.
 * Sema structs are never free()d (type-stable freelist pool), so a fast-slot reader
 * that races with sem_delete safely acquires s->lock, sees s->id != id || s->deleted,
 * unlocks, and returns NULL with zero UAF/ABA. */
static Sema *sema_lock(uint32_t id,int fast,pthread_mutex_t **out_mtx) {
    if (!id) return NULL;
    if (!fast) {
        pthread_mutex_lock(&registry_lock);
        Sema *s=NULL;
        if (id<SEMA_FAST_SLOTS) s=fast_slots[id];
        else for (Sema *p=overflow_list;p;p=p->next) if (p->id==id) { s=p; break; }
        if (!s || s->deleted) { pthread_mutex_unlock(&registry_lock); return NULL; }
        *out_mtx=&registry_lock;
        return s;
    }
    if (id<SEMA_FAST_SLOTS) {
        Sema *s=__atomic_load_n(&fast_slots[id],__ATOMIC_ACQUIRE);
        if (!s) return NULL;
        pthread_mutex_lock(&s->lock);
        if (s->id!=id || s->deleted) { pthread_mutex_unlock(&s->lock); return NULL; }
        *out_mtx=&s->lock;
        return s;
    }
    pthread_mutex_lock(&registry_lock);
    for (Sema *p=overflow_list;p;p=p->next) {
        if (p->id==id) {
            pthread_mutex_lock(&p->lock);
            pthread_mutex_unlock(&registry_lock);
            if (p->id!=id || p->deleted) { pthread_mutex_unlock(&p->lock); return NULL; }
            *out_mtx=&p->lock;
            return p;
        }
    }
    pthread_mutex_unlock(&registry_lock);
    return NULL;
}
static uint64_t now_ns(void) {
    struct timespec t;
    if (clock_gettime(RUNTIME_COND_CLOCK,&t)) { perror("clock_gettime"); exit(1); }
    return (uint64_t)t.tv_sec*1000000000+(uint64_t)t.tv_nsec;
}
static ABI int32_t sem_create(uint32_t *out,const char *name,uint32_t attr,
                              int32_t initial,int32_t maximum,const void *options) {
    if (!out || !name || attr>2 || initial<0 || maximum<=0 || initial>maximum) return ERR(22);
    if (options) { fputs("STOP: semaphore options are not implemented\n",stderr); exit(21); }
    const int fast=runtime_fast_sync_enabled();
    pthread_mutex_lock(&registry_lock);
    if (next_id==UINT32_MAX) { pthread_mutex_unlock(&registry_lock); return ERR(28); }
    Sema *s=free_list;
    if (s) {
        free_list=s->free_next;
        s->free_next=NULL;
    } else {
        s=calloc(1,sizeof(*s));
        if (!s) { pthread_mutex_unlock(&registry_lock); return ERR(12); }
        host_check(pthread_mutex_init(&s->lock,NULL));
    }
    const uint32_t id=next_id++;
    if (fast) pthread_mutex_lock(&s->lock);
    s->id=id; s->attr=attr; s->count=s->initial=initial; s->maximum=maximum;
    s->active=0; s->deleted=0; s->first=NULL; s->next=NULL;
    if (fast) pthread_mutex_unlock(&s->lock);
    if (id<SEMA_FAST_SLOTS) __atomic_store_n(&fast_slots[id],s,__ATOMIC_RELEASE);
    else { s->next=overflow_list; overflow_list=s; }
    *out=id; ++created;
    printf("Runtime: semaphore id=%u, attr=%u, initial=%d, max=%d\n",id,attr,initial,maximum);
    pthread_mutex_unlock(&registry_lock);
    return 0;
}
static int32_t wait_count(uint32_t id,int32_t need,uint32_t *timeout,int block) {
    const int fast=runtime_fast_sync_enabled();
    pthread_mutex_t *mtx=NULL;
    Sema *s=sema_lock(id,fast,&mtx);
    if (!s) return ERR(3);
    int32_t result=0;
    int recycle=0;
    if (need<=0 || need>s->maximum) result=ERR(22);
    else if (s->count>=need) { s->count-=need; if (!fast) ++acquired; }
    else if (!block) result=ERR(16);
    else if (timeout && !*timeout) { result=ERR(60); if (!fast) ++timed_out; }
    else {
        /* Priority-ordered semaphores (attr 2) are served FIFO: there is no
           PS4 priority scheduler, host threads run at equal priority. */
        if (trace_sema_enabled()) fprintf(stderr,"Runtime: blocking wait on semaphore %u (need %d, count %d)\n",id,need,s->count); /* deadlock diagnosis */
        pthread_cond_t local_event;
        Waiter w={.need=need};
        if (fast) {
            w.event=thread_waiter_cond();
        } else {
            pthread_condattr_t cattr;
            host_check(pthread_condattr_init(&cattr));
            host_check(pthread_condattr_setclock(&cattr,RUNTIME_COND_CLOCK));
            host_check(pthread_cond_init(&local_event,&cattr));
            host_check(pthread_condattr_destroy(&cattr));
            w.event=&local_event;
        }
        Waiter **tail=&s->first;
        while (*tail) tail=&(*tail)->next;
        *tail=&w; ++s->active;
        const int stats=runtime_wait_stats_enabled();
        const uint64_t wait_start=stats ? runtime_wait_clock() : 0;
        uint64_t deadline=timeout ? now_ns()+(uint64_t)*timeout*1000 : 0;
        struct timespec end={.tv_sec=(time_t)(deadline/1000000000),.tv_nsec=(long)(deadline%1000000000)};
        while (!w.done) {
            int e=timeout ? pthread_cond_timedwait(w.event,mtx,&end) : pthread_cond_wait(w.event,mtx);
            if (e==ETIMEDOUT && !w.done) {
                Waiter **p=&s->first;
                while (*p!=&w) p=&(*p)->next;
                *p=w.next; w.result=ERR(60); w.done=1; if (!fast) ++timed_out;
            } else if (e!=ETIMEDOUT) host_check(e);
        }
        if (stats) runtime_wait_note(2,runtime_wait_clock()-wait_start);
        result=w.result;
        if (!result && !fast) ++acquired;
        if (timeout) {
            uint64_t now=now_ns();
            *timeout=result ? 0 : (uint32_t)(now>=deadline ? 0 : (deadline-now)/1000);
        }
        if (!fast) host_check(pthread_cond_destroy(&local_event));
        if (!--s->active && s->deleted) recycle=1;
    }
    pthread_mutex_unlock(mtx);
    if (recycle) {
        pthread_mutex_lock(&registry_lock);
        s->free_next=free_list;
        free_list=s;
        pthread_mutex_unlock(&registry_lock);
    }
    return result;
}
static ABI int32_t sem_wait(uint32_t id,int32_t need,uint32_t *timeout) { return wait_count(id,need,timeout,1); }
static ABI int32_t sem_poll(uint32_t id,int32_t need) { return wait_count(id,need,NULL,0); }
static ABI int32_t sem_signal(uint32_t id,int32_t count) {
    const int fast=runtime_fast_sync_enabled();
    pthread_mutex_t *mtx=NULL;
    Sema *s=sema_lock(id,fast,&mtx);
    if (!s) return ERR(3);
    int32_t result=0;
    if (count<=0 || count>s->maximum-s->count) result=ERR(22);
    else {
        s->count+=count; if (!fast) ++signaled;
        Waiter **p=&s->first;
        while (*p) {
            Waiter *w=*p;
            if (w->need>s->count) { p=&w->next; continue; }
            s->count-=w->need; *p=w->next; w->done=1;
            host_check(pthread_cond_signal(w->event));
        }
    }
    pthread_mutex_unlock(mtx);
    return result;
}
static int32_t wake_all(Sema *s,int32_t result) {
    int32_t count=0;
    while (s->first) {
        Waiter *w=s->first; s->first=w->next;
        w->result=result; w->done=1; ++count;
        host_check(pthread_cond_signal(w->event));
    }
    return count;
}
static ABI int32_t sem_cancel(uint32_t id,int32_t count,int32_t *waiters) {
    const int fast=runtime_fast_sync_enabled();
    pthread_mutex_t *mtx=NULL;
    Sema *s=sema_lock(id,fast,&mtx);
    if (!s) return ERR(3);
    int32_t result=0;
    if (count>s->maximum) result=ERR(22);
    else {
        int32_t n=wake_all(s,ERR(85));
        if (waiters) *waiters=n;
        s->count=count<0 ? s->initial : count;
    }
    pthread_mutex_unlock(mtx);
    return result;
}
static ABI int32_t sem_delete(uint32_t id) {
    const int fast=runtime_fast_sync_enabled();
    if (!id) return ERR(3);
    pthread_mutex_lock(&registry_lock);
    Sema *s=NULL;
    if (id<SEMA_FAST_SLOTS) {
        s=fast_slots[id];
        if (s) __atomic_store_n(&fast_slots[id],NULL,__ATOMIC_RELEASE);
    } else {
        Sema **p=&overflow_list;
        while (*p && (*p)->id!=id) p=&(*p)->next;
        if (*p) { s=*p; *p=s->next; s->next=NULL; }
    }
    if (!s) { pthread_mutex_unlock(&registry_lock); return ERR(3); }
    if (fast) pthread_mutex_lock(&s->lock);
    s->deleted=1; s->id=0;
    wake_all(s,ERR(13));
    const int recycle=(s->active==0);
    if (fast) pthread_mutex_unlock(&s->lock);
    ++deleted;
    if (recycle) {
        s->free_next=free_list;
        free_list=s;
    }
    pthread_mutex_unlock(&registry_lock);
    return 0;
}
/* Read-only test/diagnostic snapshot, not exposed to guest code. */
unsigned runtime_sema_waiters(uint32_t id) {
    const int fast=runtime_fast_sync_enabled();
    pthread_mutex_t *mtx=NULL;
    Sema *s=sema_lock(id,fast,&mtx);
    if (!s) return 0;
    unsigned n=0;
    for (Waiter *w=s->first;w;w=w->next) ++n;
    pthread_mutex_unlock(mtx);
    return n;
}
uintptr_t runtime_sema_resolve(const char *name) {
    if (runtime_nid_is(name, "188x57JYp0g")) return (uintptr_t)sem_create;
    if (runtime_nid_is(name, "Zxa0VhQVTsk")) return (uintptr_t)sem_wait;
    if (runtime_nid_is(name, "4czppHBiriw")) return (uintptr_t)sem_signal;
    if (runtime_nid_is(name, "12wOHk8ywb0")) return (uintptr_t)sem_poll;
    if (runtime_nid_is(name, "4DM06U2BNEY")) return (uintptr_t)sem_cancel;
    if (runtime_nid_is(name, "R1Jvn8bSCW8")) return (uintptr_t)sem_delete;
    return 0;
}
void runtime_sema_report(void) {
    pthread_mutex_lock(&registry_lock);
    printf("Runtime: semaphores created=%zu, deleted=%zu, acquired=%zu, signals=%zu, timeouts=%zu\n",
           created,deleted,acquired,signaled,timed_out);
    pthread_mutex_unlock(&registry_lock);
}
