// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#define _GNU_SOURCE
#include "runtime.h"
#include <stdlib.h>

/* The settings menu of the GPU library restarts through probe.c, which tests do not link. */
void runtime_restart(void) { abort(); }
#include <assert.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <limits.h>
#include <stdatomic.h>
typedef int32_t (ABI *Create)(uint32_t *,const char *,uint32_t,int32_t,int32_t,const void *);
typedef int32_t (ABI *CountOp)(uint32_t,int32_t);
typedef int32_t (ABI *Wait)(uint32_t,int32_t,uint32_t *);
typedef int32_t (ABI *Delete)(uint32_t);
typedef int32_t (ABI *Cancel)(uint32_t,int32_t,int32_t *);
#define GET(t,n) ((t)runtime_resolve(n,0))
static Create create;
static CountOp poll_sem,signal_sem;
static Wait wait_sem;
static Delete delete_sem;
static Cancel cancel_sem;
static void setup(void) {
    runtime_start(1);
    create=GET(Create,"188x57JYp0g#p#J");
    poll_sem=GET(CountOp,"12wOHk8ywb0#p#J");
    signal_sem=GET(CountOp,"4czppHBiriw#p#J");
    wait_sem=GET(Wait,"Zxa0VhQVTsk#p#J");
    delete_sem=GET(Delete,"R1Jvn8bSCW8#p#J");
    cancel_sem=GET(Cancel,"4DM06U2BNEY#p#J");
    assert(create && poll_sem && signal_sem && wait_sem && delete_sem && cancel_sem);
    assert(runtime_resolve("188x57JYp0g#I#J",0)); /* any library letters (runtime_nid_is) */
    assert(!runtime_resolve("188x57JYp0g#p#J",1));
}
static void lifecycle(void) {
    struct { uint32_t handle,canary; } s={0,0xdeadbeef};
    assert((uint32_t)create(NULL,"test",1,0,1,NULL)==0x80020016);
    assert((uint32_t)create(&s.handle,"test",1,2,1,NULL)==0x80020016);
    assert(create(&s.handle,"test",2,2,3,NULL)==0 && s.canary==0xdeadbeef);
    uint32_t old=s.handle,timeout=1000000;
    assert(wait_sem(s.handle,2,&timeout)==0 && timeout==1000000);
    assert((uint32_t)poll_sem(s.handle,1)==0x80020010);
    timeout=0;
    assert((uint32_t)wait_sem(s.handle,1,&timeout)==0x8002003c);
    assert((uint32_t)signal_sem(s.handle,4)==0x80020016);
    assert((uint32_t)poll_sem(s.handle,0)==0x80020016);
    assert((uint32_t)signal_sem(s.handle,-1)==0x80020016);
    assert(signal_sem(s.handle,3)==0);
    assert((uint32_t)signal_sem(s.handle,INT_MAX)==0x80020016);
    assert(poll_sem(s.handle,3)==0);
    int32_t n=-1;
    assert(cancel_sem(s.handle,-1,&n)==0 && n==0);
    assert(poll_sem(s.handle,2)==0);
    assert(delete_sem(s.handle)==0);
    assert((uint32_t)delete_sem(s.handle)==0x80020003);
    assert((uint32_t)signal_sem(s.handle,1)==0x80020003);
    assert(create(&s.handle,"test",1,0,1,NULL)==0 && s.handle!=old);
    assert((uint32_t)poll_sem(old,1)==0x80020003);
    timeout=1000;
    assert((uint32_t)wait_sem(s.handle,1,&timeout)==0x8002003c && timeout==0);
    assert(runtime_sema_waiters(s.handle)==0);
    assert(signal_sem(s.handle,1)==0 && poll_sem(s.handle,1)==0);
    assert(delete_sem(s.handle)==0);
}
typedef struct { uint32_t id; int32_t need,result; uint32_t timeout; } Task;
static void *waiter(void *p) { Task *t=p; t->result=wait_sem(t->id,t->need,&t->timeout); return NULL; }
static void enrolled(uint32_t id,unsigned count) {
    const struct timespec nap={0,1000000};
    for (int i=0;i<2000;++i) {
        if (runtime_sema_waiters(id)==count) return;
        nanosleep(&nap,NULL);
    }
    assert(!"waiter enrollment timed out");
}
static void concurrency(void) {
    uint32_t id;
    assert(create(&id,"fifo",1,0,3,NULL)==0);
    Task a={id,1,99,5000000},b={id,1,99,5000000};
    pthread_t first,second;
    assert(pthread_create(&first,NULL,waiter,&a)==0); enrolled(id,1);
    assert(pthread_create(&second,NULL,waiter,&b)==0); enrolled(id,2);
    assert(signal_sem(id,1)==0);
    assert(pthread_join(first,NULL)==0 && a.result==0 && a.timeout<=5000000);
    assert(runtime_sema_waiters(id)==1 && (uint32_t)poll_sem(id,1)==0x80020010);
    assert(signal_sem(id,1)==0);
    assert(pthread_join(second,NULL)==0 && b.result==0);
    /* A request that fits can pass an earlier larger request, matching the
       researched kernel semaphore model. No tokens are partially consumed. */
    a=(Task){id,2,99,5000000}; b=(Task){id,1,99,5000000};
    assert(pthread_create(&first,NULL,waiter,&a)==0); enrolled(id,1);
    assert(pthread_create(&second,NULL,waiter,&b)==0); enrolled(id,2);
    assert(signal_sem(id,1)==0);
    assert(pthread_join(second,NULL)==0 && b.result==0);
    assert(runtime_sema_waiters(id)==1);
    assert(signal_sem(id,2)==0);
    assert(pthread_join(first,NULL)==0 && a.result==0);
    assert(delete_sem(id)==0);
}
static void cancellation(void) {
    uint32_t id;
    assert(create(&id,"cancel",1,0,2,NULL)==0);
    Task a={id,1,99,5000000},b={id,1,99,5000000};
    pthread_t first,second;
    assert(pthread_create(&first,NULL,waiter,&a)==0); enrolled(id,1);
    assert(pthread_create(&second,NULL,waiter,&b)==0); enrolled(id,2);
    int32_t n=-1;
    assert(cancel_sem(id,1,&n)==0 && n==2);
    assert(pthread_join(first,NULL)==0 && (uint32_t)a.result==0x80020055);
    assert(pthread_join(second,NULL)==0 && (uint32_t)b.result==0x80020055);
    assert(a.timeout==0 && b.timeout==0 && poll_sem(id,1)==0);
    a=(Task){id,1,99,5000000}; b=(Task){id,1,99,5000000};
    assert(pthread_create(&first,NULL,waiter,&a)==0); enrolled(id,1);
    assert(pthread_create(&second,NULL,waiter,&b)==0); enrolled(id,2);
    assert(delete_sem(id)==0);
    assert(pthread_join(first,NULL)==0 && (uint32_t)a.result==0x8002000d);
    assert(pthread_join(second,NULL)==0 && (uint32_t)b.result==0x8002000d);
    assert((uint32_t)poll_sem(id,1)==0x80020003);
}
typedef struct {
    uint32_t *ids;
    int n_sems;
    int iters;
    int tid;
    atomic_int *acquired;
} StressCtx;

static void *stress_consumer(void *p) {
    StressCtx *ctx = p;
    for (int i = 0; i < ctx->iters; ++i) {
        uint32_t id = ctx->ids[(i + ctx->tid) % ctx->n_sems];
        int32_t need = (i % 7 == 0) ? 2 : 1;
        uint32_t timeout = 5000000;
        if (i % 5 == 0) {
            int32_t pr = poll_sem(id, need);
            if (pr == 0) {
                atomic_fetch_add(ctx->acquired, need);
                continue;
            }
            assert((uint32_t)pr == 0x80020010);
        }
        int32_t r = wait_sem(id, need, &timeout);
        assert(r == 0);
        atomic_fetch_add(ctx->acquired, need);
    }
    return NULL;
}

static void *stress_producer(void *p) {
    StressCtx *ctx = p;
    for (int i = 0; i < ctx->iters; ++i) {
        uint32_t id = ctx->ids[(i + ctx->tid) % ctx->n_sems];
        int32_t add = (i % 7 == 0) ? 2 : 1;
        int32_t r = signal_sem(id, add);
        assert(r == 0);
    }
    return NULL;
}

typedef struct {
    uint32_t id;
    atomic_int *stop;
} RaceCtx;

static void *race_waiter(void *p) {
    RaceCtx *ctx = p;
    uint32_t timeout = 200000;
    int32_t r = wait_sem(ctx->id, 1, &timeout);
    assert(r == 0 || (uint32_t)r == 0x80020003 || (uint32_t)r == 0x8002000d ||
           (uint32_t)r == 0x8002003c || (uint32_t)r == 0x80020055);
    return NULL;
}

static void *race_hammer(void *p) {
    RaceCtx *ctx = p;
    while (!atomic_load(ctx->stop)) {
        int32_t r1 = poll_sem(ctx->id, 1);
        assert(r1 == 0 || (uint32_t)r1 == 0x80020003 || (uint32_t)r1 == 0x80020010);
        int32_t r2 = signal_sem(ctx->id, 1);
        assert(r2 == 0 || (uint32_t)r2 == 0x80020003 || (uint32_t)r2 == 0x80020016);
        (void)runtime_sema_waiters(ctx->id);
    }
    return NULL;
}

static void stress(void) {
    /* 1. Multi-semaphore high contention + per-thread condvar reuse across distinct semaphores. */
    enum { N_SEMS = 16, N_PAIRS = 4, ITERS = 1000 };
    uint32_t ids[N_SEMS];
    for (int i = 0; i < N_SEMS; ++i) assert(create(&ids[i], "stress", 1, 0, 100000, NULL) == 0);
    atomic_int total_acq = 0;
    pthread_t prod[N_PAIRS], cons[N_PAIRS];
    StressCtx pctx[N_PAIRS], cctx[N_PAIRS];
    int expected = 0;
    for (int i = 0; i < ITERS; ++i) expected += (i % 7 == 0) ? 2 : 1;
    expected *= N_PAIRS;
    for (int t = 0; t < N_PAIRS; ++t) {
        pctx[t] = (StressCtx){ids, N_SEMS, ITERS, t, &total_acq};
        cctx[t] = (StressCtx){ids, N_SEMS, ITERS, t, &total_acq};
        assert(pthread_create(&cons[t], NULL, stress_consumer, &cctx[t]) == 0);
        assert(pthread_create(&prod[t], NULL, stress_producer, &pctx[t]) == 0);
    }
    for (int t = 0; t < N_PAIRS; ++t) {
        assert(pthread_join(prod[t], NULL) == 0);
        assert(pthread_join(cons[t], NULL) == 0);
    }
    assert(atomic_load(&total_acq) == expected);
    for (int i = 0; i < N_SEMS; ++i) {
        assert(runtime_sema_waiters(ids[i]) == 0);
        assert((uint32_t)poll_sem(ids[i], 1) == 0x80020010);
        assert(delete_sem(ids[i]) == 0);
    }

    /* 2. Concurrent delete vs active waiters, signalers, pollers, and freelist reuse. */
    for (int round = 0; round < 40; ++round) {
        uint32_t id = 0;
        assert(create(&id, "race", 1, 0, 100, NULL) == 0);
        atomic_int stop = 0;
        RaceCtx rctx = {id, &stop};
        pthread_t w[4], h[2];
        for (int i = 0; i < 4; ++i) assert(pthread_create(&w[i], NULL, race_waiter, &rctx) == 0);
        for (int i = 0; i < 2; ++i) assert(pthread_create(&h[i], NULL, race_hammer, &rctx) == 0);
        if (round % 3 == 0) {
            int32_t n = 0;
            (void)cancel_sem(id, 0, &n);
        }
        assert(delete_sem(id) == 0);
        /* Immediately create & delete another semaphore to stress freelist reuse while hammers finish. */
        uint32_t id2 = 0;
        assert(create(&id2, "reuse", 1, 1, 1, NULL) == 0 && id2 != id);
        assert(poll_sem(id2, 1) == 0);
        assert(delete_sem(id2) == 0);
        atomic_store(&stop, 1);
        for (int i = 0; i < 4; ++i) assert(pthread_join(w[i], NULL) == 0);
        for (int i = 0; i < 2; ++i) assert(pthread_join(h[i], NULL) == 0);
    }

    /* 3. Overflow IDs (>= 4096) path. */
    uint32_t last_id = 0;
    for (int i = 0; i < 4100; ++i) {
        uint32_t id = 0;
        assert(create(&id, "ovf", 1, 0, 4, NULL) == 0);
        if (i < 4099) assert(delete_sem(id) == 0);
        else last_id = id;
    }
    assert(last_id >= 4096);
    Task ov = {last_id, 2, 99, 5000000};
    pthread_t ovt;
    assert(pthread_create(&ovt, NULL, waiter, &ov) == 0);
    enrolled(last_id, 1);
    assert(signal_sem(last_id, 2) == 0);
    assert(pthread_join(ovt, NULL) == 0 && ov.result == 0);
    assert(delete_sem(last_id) == 0);
    assert((uint32_t)poll_sem(last_id, 1) == 0x80020003);
}

int main(int argc,char **argv) {
    setup();
    if (argc>1 && !strcmp(argv[1],"--priority")) {
        /* Priority semaphores block and are woken in FIFO order. */
        uint32_t id; assert(create(&id,"priority",2,0,1,NULL)==0);
        Task a={id,1,99,5000000}; pthread_t t;
        assert(pthread_create(&t,NULL,waiter,&a)==0); enrolled(id,1);
        assert(signal_sem(id,1)==0);
        assert(pthread_join(t,NULL)==0 && a.result==0);
        puts("PASS: priority semaphore wait"); return 0;
    }
    if (argc>1 && !strcmp(argv[1],"--concurrency")) concurrency();
    else if (argc>1 && !strcmp(argv[1],"--cancel-delete")) cancellation();
    else if (argc>1 && !strcmp(argv[1],"--stress")) stress();
    else lifecycle();
    puts("PASS: semaphore contracts");
    return 0;
}
