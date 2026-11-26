// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "gnm_lib/bbport_gnm_ready_queue.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>

#include <pthread.h>

#include "platform/ps4_core_api.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <x86intrin.h>
#endif

namespace BbGnmReadyQueue {
namespace {

using u64 = std::uint64_t;

constexpr std::size_t kMaxPending = 512;

struct Queue {
    std::mutex mutex;
    std::condition_variable cv;
    std::deque<Job> jobs;
    std::size_t pending = 0;
    bool started = false;
    std::thread worker;
    std::atomic<u64> queued_max{0};
    std::atomic<u64> done{0};
    std::atomic<u64> jobs_run{0};
    std::atomic<u64> waits{0};
    std::atomic<u64> wait_cycles{0};
    std::atomic<u64> backpressure{0};
};

std::atomic<int> g_forced_mode{-1};

Queue& Get() {
    // Leaked on purpose: the worker runs until the process exits, past any static destruction.
    static Queue* queue = new Queue;
    return *queue;
}

[[nodiscard]] u64 Now() {
#if defined(__x86_64__) || defined(_M_X64)
    return __rdtsc();
#else
    return 0;
#endif
}

void Pause() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}

void WorkerLoop() {
    Queue& q = Get();
    pthread_setname_np(pthread_self(), "bb:ReadyScan");
    for (;;) {
        Job job;
        {
            std::unique_lock lock{q.mutex};
            q.cv.wait(lock, [&q] { return !q.jobs.empty(); });
            job = std::move(q.jobs.front());
            q.jobs.pop_front();
        }
        if (job.run != nullptr) {
            job.run(job.context.get());
        }
        job.context.reset();
        {
            std::scoped_lock lock{q.mutex};
            if (q.pending != 0) {
                --q.pending;
            }
        }
        const u64 stamp = job.stamp;
        u64 seen = q.done.load(std::memory_order_relaxed);
        while (seen < stamp &&
               !q.done.compare_exchange_weak(seen, stamp, std::memory_order_release,
                                             std::memory_order_relaxed)) {
        }
        q.jobs_run.fetch_add(1, std::memory_order_relaxed);
        q.cv.notify_all();
    }
}

void StartLocked(Queue& q) {
    if (q.started) {
        return;
    }
    q.started = true;
    q.worker = std::thread(WorkerLoop);
}

} // namespace

Mode Wanted() {
    const int forced = g_forced_mode.load(std::memory_order_acquire);
    if (forced >= 0) {
        return Mode(forced);
    }
    static const Mode mode = [] {
        const char* value = bb_env("BB_V2_READY_SCAN_ASYNC");
        if (value == nullptr || value[0] == '\0' || std::strcmp(value, "0") == 0 ||
            std::strcmp(value, "off") == 0) {
            return Mode::Off;
        }
        if (std::strcmp(value, "verify") == 0 || std::strcmp(value, "2") == 0) {
            return Mode::Verify;
        }
        if (std::strcmp(value, "1") == 0 || std::strcmp(value, "on") == 0 ||
            std::strcmp(value, "true") == 0) {
            return Mode::Async;
        }
        // A typo must not switch the worker on by accident ("off" used to be Async).
        std::printf("V2 ready scan: unknown BB_V2_READY_SCAN_ASYNC value \"%s\"; the scan stays "
                    "synchronous\n",
                    value);
        return Mode::Off;
    }();
    return mode;
}

void SetModeForTest(Mode mode) noexcept {
    g_forced_mode.store(int(mode), std::memory_order_release);
}

void Enqueue(Job job) noexcept {
    Queue& q = Get();
    std::unique_lock lock{q.mutex};
    StartLocked(q);
    if (q.pending >= kMaxPending) {
        q.backpressure.fetch_add(1, std::memory_order_relaxed);
        q.cv.wait(lock, [&q] { return q.pending < kMaxPending; });
    }
    const u64 stamp = std::max(job.stamp, q.queued_max.load(std::memory_order_relaxed));
    job.stamp = stamp;
    q.queued_max.store(stamp, std::memory_order_release);
    ++q.pending;
    q.jobs.push_back(std::move(job));
    lock.unlock();
    q.cv.notify_all();
}

bool WaitForStamp(u64 stamp) noexcept {
    if (stamp == 0) {
        return true;
    }
    Queue& q = Get();
    if (q.queued_max.load(std::memory_order_acquire) < stamp) {
        return false; // the submission was never scanned (Ready was off when it was submitted)
    }
    const u64 start = Now();
    u64 spins = 0;
    while (q.done.load(std::memory_order_acquire) < stamp) {
        if (++spins < 512) {
            Pause();
        } else {
            std::this_thread::yield();
        }
    }
    q.waits.fetch_add(1, std::memory_order_relaxed);
    q.wait_cycles.fetch_add(Now() - start, std::memory_order_relaxed);
    return true;
}

void DrainForTest() noexcept {
    Queue& q = Get();
    std::unique_lock lock{q.mutex};
    if (!q.started) {
        return;
    }
    q.cv.wait(lock, [&q] { return q.pending == 0; });
}

Stats GetStats() noexcept {
    Queue& q = Get();
    return Stats{
        .jobs = q.jobs_run.load(std::memory_order_relaxed),
        .waits = q.waits.load(std::memory_order_relaxed),
        .wait_cycles = q.wait_cycles.load(std::memory_order_relaxed),
        .backpressure = q.backpressure.load(std::memory_order_relaxed),
        .failures = 0,
    };
}

} // namespace BbGnmReadyQueue
