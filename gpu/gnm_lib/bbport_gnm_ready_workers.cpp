// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "gnm_lib/bbport_gnm_ready_workers.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <mutex>
#if defined(__linux__)
#include <pthread.h>
#endif
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <x86intrin.h>
#endif

#include "gnm_lib/bbport_gnm_ready.h"
#include "gnm_lib/bbport_gnm_ready_overlap.h"
#include "shim/bb_env.h"
#include "shim/gnm_fold_record.h"
#include "shim/gnm_record_table.h"

extern "C" std::uint64_t runtime_tsc_frequency(void);

namespace BbGnmReady {
namespace {

using u64 = std::uint64_t;

constexpr unsigned kMaxWorkers = 8;

std::atomic<int> g_test_workers{-1};
std::atomic<AdmitVerdictForTest> g_test_verdict{nullptr};

/// One submission's accounting. Jobs complete out of order; the note and the overlap module's
/// done signal are published only when the oldest open submission is finished, so that the
/// monotonic done value never names a later submission while an earlier one is still open.
struct SubmissionJobs {
    u64 stamp = 0;
    u64 submitted = 0;
    u64 published = 0;
    u64 admitted = 0;
    u64 records = 0;
    bool refused = false;
    bool closed = false; ///< the fold finished the walk (EndAdmitSubmission)
    bool complete = false;
    /// BB_PASS_RECORD_WORKERS: the admission verdict of each draw the fold queued in the
    /// submission's pass stream (1 admitted, 0 refused). Published to the pass record at settle.
    std::vector<std::uint8_t> draw_admitted;
};

/// How long a worker looks for the next job before it blocks. The fold produces a submission's
/// draws in a burst (~1.5 us/draw); a futex wake per burst is paid by the fold, a pause loop is
/// paid by a core that would otherwise sleep. 4096 pauses (~40 us at 4 GHz) cover the gap
/// between two bursts of a frame and cost nothing while jobs are flowing.
constexpr unsigned kSpinRounds = 4096;

struct Pool {
    std::mutex mutex;
    std::condition_variable work_cv;
    std::condition_variable idle_cv;
    std::deque<BbGnmShadow::FoldDrawJob> jobs;
    std::deque<SubmissionJobs> submissions;
    unsigned threads = 0;
    /// Fold-side wake policy: `pending` mirrors jobs.size() so a worker can spin without the
    /// pool's lock; `waiting` is the number of workers actually blocked in `work_cv`. A push
    /// notifies one worker only when it has someone to wake, never the whole pool.
    std::atomic<unsigned> pending{0};
    unsigned waiting = 0;
    /// The backlog (in jobs) that wakes one more blocked worker while the queue keeps growing;
    /// a burst then uses the whole pool without waking every thread on every push.
    unsigned next_wake = 8;
    /// The highest submission whose note and done signal are published. Atomic: the command
    /// processor asks AdmitPending without taking the pool's lock (the fast path of every
    /// submission), and a plain read there would race the settle that advances it.
    std::atomic<u64> settled{0};
};

/// The pool lives until the process exits: its threads are never joined (the same shape as the
/// capture fold worker), and a static destructor would race them at exit.
Pool* g_pool = nullptr;
std::mutex g_create_mutex;

// Report window counters.
std::atomic<u64> g_jobs{0};
std::atomic<u64> g_busy_cycles{0};
std::atomic<u64> g_settles{0};
std::atomic<u64> g_submitted_submissions{0};
std::atomic<u64> g_wakes{0};

u64 Now() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    return __rdtsc();
#else
    return 0;
#endif
}

[[nodiscard]] unsigned RequestedWorkers() noexcept {
    const int forced = g_test_workers.load(std::memory_order_acquire);
    if (forced >= 0) {
        return unsigned(forced);
    }
    static const unsigned count = [] {
        const char* value = bb_env("BB_V2_READY_ADMIT_WORKERS");
        if (value == nullptr || value[0] == '\0') {
            return 0u;
        }
        const long parsed = std::strtol(value, nullptr, 10);
        return unsigned(std::clamp<long>(parsed, 0, kMaxWorkers));
    }();
    return count;
}

SubmissionJobs* FindSubmission(Pool& pool, u64 stamp) noexcept {
    for (auto it = pool.submissions.rbegin(); it != pool.submissions.rend(); ++it) {
        if (it->stamp == stamp) {
            return &*it;
        }
    }
    return nullptr;
}

/// Publishes the notes of the finished submissions from the front. The pool's mutex is held.
void SettleLocked(Pool& pool) noexcept {
    while (!pool.submissions.empty()) {
        SubmissionJobs& head = pool.submissions.front();
        if (!head.closed || head.published < head.submitted) {
            break;
        }
        // BB_PASS_RECORD_WORKERS: every draw has its verdict now and the pass record's draws
        // carry it. Published before the done signal so stage B, released by that signal, finds
        // the same draws in the record when it joins them.
        BbGnmShadow::FlushPassSubmission(head.stamp, head.draw_admitted.data(),
                                         head.draw_admitted.size());
        BbGnmShadow::RecordTable::NoteSubmission(head.stamp, u32(std::min<u64>(head.admitted, 0xFFFFFFFFu)),
                                                 u32(std::min<u64>(head.records, 0xFFFFFFFFu)),
                                                 head.refused, head.complete);
        CountSettledSubmission(!head.refused && head.complete && head.records >= head.admitted);
        // The waiter's done value must move only after the note: a draw that observes done
        // without a decision is a draw the fold never published a verdict for.
        NoteOverlapSubmissionDone(head.stamp);
        pool.settled.store(std::max(pool.settled.load(std::memory_order_relaxed), head.stamp),
                           std::memory_order_release);
        g_settles.fetch_add(1, std::memory_order_relaxed);
        pool.submissions.pop_front();
        pool.idle_cv.notify_all();
    }
}

/// The real verdict: the record admission from the fold's snapshot, then the compact record (or
/// the unready note) and the overlap decision. Runs on a worker thread.
void RunVerdict(const BbGnmShadow::FoldDrawJob& job, bool& admitted, bool& recorded) noexcept {
    admitted = PublishRecordedAdmission(job.draw, job.packet, job.stamp);
    NoteOverlapDraw(job.packet, job.stamp, admitted);
    recorded = BbGnmShadow::PublishFoldedDraw(job, admitted);
}

void RunJob(const BbGnmShadow::FoldDrawJob& job) noexcept {
    const u64 started = Now();
    bool admitted = false;
    bool recorded = false;
    const AdmitVerdictForTest verdict = g_test_verdict.load(std::memory_order_acquire);
    if (verdict != nullptr) {
        verdict(job, admitted, recorded);
    } else {
        RunVerdict(job, admitted, recorded);
    }
    g_busy_cycles.fetch_add(Now() - started, std::memory_order_relaxed);
    Pool* const pool = g_pool;
    if (pool == nullptr) {
        return;
    }
    {
        std::scoped_lock lock{pool->mutex};
        SubmissionJobs* const submission = FindSubmission(*pool, job.stamp);
        if (submission != nullptr) {
            ++submission->published;
            if (job.pass_draw_index != ~0u &&
                job.pass_draw_index < submission->draw_admitted.size()) {
                submission->draw_admitted[job.pass_draw_index] = admitted ? 1 : 0;
            }
            if (job.record) { // the fold counts only the draws it would have recorded
                if (admitted) {
                    ++submission->admitted;
                }
                if (recorded) {
                    ++submission->records;
                } else if (admitted) {
                    submission->refused = true; // the table could not hold the admitted draw
                }
            }
        }
        SettleLocked(*pool);
    }
}

void WorkerLoop(unsigned index) {
    Pool& pool = *g_pool;
#if defined(__linux__)
    char name[24];
    std::snprintf(name, sizeof(name), "bb:ReadyAdmit%u", index);
    // pthread_setname_np through std::thread's native handle keeps the /proc name the reports read.
    if (pthread_t self = pthread_self(); self != 0) {
        pthread_setname_np(self, name);
    }
#endif
    for (;;) {
        BbGnmShadow::FoldDrawJob job;
        bool have = false;
        {
            std::unique_lock lock{pool.mutex};
            if (!pool.jobs.empty()) {
                job = std::move(pool.jobs.front());
                pool.jobs.pop_front();
                pool.pending.store(unsigned(pool.jobs.size()), std::memory_order_relaxed);
                have = true;
            }
        }
        if (!have) {
            // The fold is usually still producing: spin briefly so its next push needs no futex.
            bool spun = false;
            for (unsigned round = 0; round < kSpinRounds; ++round) {
#if defined(__x86_64__) || defined(_M_X64)
                _mm_pause();
#endif
                if (pool.pending.load(std::memory_order_relaxed) == 0) {
                    continue;
                }
                std::unique_lock lock{pool.mutex, std::try_to_lock};
                if (!lock.owns_lock()) {
                    continue;
                }
                if (!pool.jobs.empty()) {
                    job = std::move(pool.jobs.front());
                    pool.jobs.pop_front();
                    pool.pending.store(unsigned(pool.jobs.size()), std::memory_order_relaxed);
                    spun = true;
                    break;
                }
                // Another worker took the job between the counter read and the lock: keep
                // spinning, the next push is usually a few microseconds away.
            }
            if (!spun) {
                std::unique_lock lock{pool.mutex};
                ++pool.waiting;
                pool.work_cv.wait(lock, [&] { return !pool.jobs.empty(); });
                --pool.waiting;
                job = std::move(pool.jobs.front());
                pool.jobs.pop_front();
                pool.pending.store(unsigned(pool.jobs.size()), std::memory_order_relaxed);
            }
        }
        RunJob(job);
        g_jobs.fetch_add(1, std::memory_order_relaxed);
    }
}

void EnsurePool(unsigned count) noexcept {
    // Only the fold calls here (the synchronous submit thread, or the single `bb:GnmFold` worker
    // when BB_GNM_READY_CAPTURE_ASYNC queues the walk), so `threads` needs no lock to be read;
    // growing it is serialized by g_create_mutex anyway.
    Pool* const existing = g_pool;
    if (existing != nullptr && existing->threads >= count) {
        return;
    }
    std::scoped_lock create{g_create_mutex};
    if (g_pool == nullptr) {
        g_pool = new Pool;
    }
    while (g_pool->threads < std::min(count, kMaxWorkers)) {
        const unsigned index = g_pool->threads++;
        new std::thread(WorkerLoop, index); // never joined: no shutdown path by design
    }
    // The record table promises a single writer; the pool breaks that promise only with this set.
    BbGnmShadow::RecordTable::SetMultiWriter(true);
}

} // namespace

bool AdmitWorkersWanted() noexcept {
    return RequestedWorkers() != 0;
}

bool AdmitWorkersActive() noexcept {
    return AdmitWorkersWanted() && RecordAdmissionActive();
}

unsigned AdmitWorkerCount() noexcept {
    return RequestedWorkers();
}

void SubmitAdmitDraw(const BbGnmShadow::FoldDrawJob& job) noexcept {
    if (!AdmitWorkersActive()) {
        return;
    }
    EnsurePool(RequestedWorkers());
    Pool& pool = *g_pool;
    std::unique_lock lock{pool.mutex};
    SubmissionJobs* submission = FindSubmission(pool, job.stamp);
    if (submission == nullptr) {
        pool.submissions.push_back(SubmissionJobs{.stamp = job.stamp});
        submission = &pool.submissions.back();
        g_submitted_submissions.fetch_add(1, std::memory_order_relaxed);
    }
    ++submission->submitted;
    if (job.pass_draw_index != ~0u) {
        // BB_PASS_RECORD_WORKERS: the fold queued this draw in the submission's pass stream;
        // its verdict is published there when the submission settles.
        if (submission->draw_admitted.size() <= job.pass_draw_index) {
            submission->draw_admitted.resize(size_t(job.pass_draw_index) + 1, 0);
        }
    }
    // One wake per burst, and one worker: the pool's workers spin for a while before they block
    // (kSpinRounds), so in the middle of a frame nobody is waiting and a push costs the fold no
    // futex at all. When a worker is blocked, notify_one wakes exactly it; the old notify_all
    // woke every thread per burst and cost the fold ~0.4 us/draw (S5 measurement).
    const bool was_empty = pool.jobs.empty();
    if (was_empty) {
        pool.next_wake = 8;
    }
    pool.jobs.push_back(job);
    pool.pending.store(unsigned(pool.jobs.size()), std::memory_order_relaxed);
    const unsigned queued = unsigned(pool.jobs.size());
    bool wake = pool.waiting != 0 && (was_empty || queued >= pool.next_wake);
    if (wake && !was_empty) {
        pool.next_wake = queued + 8;
    }
    if (wake) {
        g_wakes.fetch_add(1, std::memory_order_relaxed);
    }
    // The notify itself is outside the lock: a woken worker would only wait for it.
    lock.unlock();
    if (wake) {
        pool.work_cv.notify_one();
    }
}

void EndAdmitSubmission(u64 stamp, bool complete) noexcept {
    if (!AdmitWorkersActive() || stamp == 0) {
        return;
    }
    // A submission the fold walked may have no draws at all; the pool still owns its note and
    // done signal, and settling it in order is what releases the waiters behind it.
    EnsurePool(RequestedWorkers());
    Pool& pool = *g_pool;
    {
        std::scoped_lock lock{pool.mutex};
        SubmissionJobs* submission = FindSubmission(pool, stamp);
        if (submission == nullptr) {
            pool.submissions.push_back(SubmissionJobs{.stamp = stamp});
            submission = &pool.submissions.back();
            g_submitted_submissions.fetch_add(1, std::memory_order_relaxed);
        }
        submission->closed = true;
        submission->complete = complete;
        SettleLocked(pool);
    }
}

bool AdmitPending(u64 stamp) noexcept {
    if (!AdmitWorkersWanted() || stamp == 0) {
        return false;
    }
    Pool* const pool = g_pool;
    if (pool == nullptr) {
        return false;
    }
    if (pool->settled.load(std::memory_order_acquire) >= stamp) {
        return false;
    }
    std::scoped_lock lock{pool->mutex};
    return FindSubmission(*pool, stamp) != nullptr;
}

u64 AdmitSettledStamp() noexcept {
    Pool* const pool = g_pool;
    return pool != nullptr ? pool->settled.load(std::memory_order_acquire) : 0;
}

void DrainAdmitWorkers() noexcept {
    Pool* const pool = g_pool;
    if (pool == nullptr) {
        return;
    }
    std::unique_lock lock{pool->mutex};
    pool->idle_cv.wait_for(lock, std::chrono::seconds(2),
                           [&] { return pool->jobs.empty() && pool->submissions.empty(); });
}

void ReportAdmitWorkers() noexcept {
    const u64 jobs = g_jobs.exchange(0, std::memory_order_relaxed);
    const u64 cycles = g_busy_cycles.exchange(0, std::memory_order_relaxed);
    const u64 settles = g_settles.exchange(0, std::memory_order_relaxed);
    const u64 submissions = g_submitted_submissions.exchange(0, std::memory_order_relaxed);
    const bool wanted = AdmitWorkersWanted();
    if (!wanted && jobs == 0 && settles == 0) {
        return;
    }
    const double hz = double(std::max<u64>(runtime_tsc_frequency(), 1));
    const unsigned threads = AdmitWorkerCount();
    Pool* const pool = g_pool;
    u64 queued = 0;
    if (pool != nullptr) {
        std::scoped_lock lock{pool->mutex};
        queued = pool->jobs.size();
    }
    std::printf("BbGnmReady admit workers: %u threads, %llu jobs, %llu submissions, %llu settled, "
                "%.3f us/job busy across threads (%.1f ms/window), %llu queued, %llu wakes\n",
                threads, (unsigned long long)jobs, (unsigned long long)submissions,
                (unsigned long long)settles,
                jobs != 0 ? double(cycles) / double(jobs) / hz * 1e6 : 0.0,
                double(cycles) / hz * 1e3, (unsigned long long)queued,
                (unsigned long long)g_wakes.load(std::memory_order_relaxed));
}

void ResetAdmitWorkersForTest() noexcept {
    // The threads never stop; only the bookkeeping they settle is reset. Call it before the
    // first submission of a test (the pool creates its threads lazily).
    Pool* const pool = g_pool;
    if (pool != nullptr) {
        std::scoped_lock lock{pool->mutex};
        pool->jobs.clear();
        pool->submissions.clear();
        pool->settled = 0;
    }
    g_jobs.store(0, std::memory_order_relaxed);
    g_busy_cycles.store(0, std::memory_order_relaxed);
    g_settles.store(0, std::memory_order_relaxed);
    g_submitted_submissions.store(0, std::memory_order_relaxed);
    g_wakes.store(0, std::memory_order_relaxed);
}

void SetAdmitWorkersForTest(int count) noexcept {
    g_test_workers.store(count, std::memory_order_release);
}

void SetAdmitVerdictForTest(AdmitVerdictForTest verdict) noexcept {
    g_test_verdict.store(verdict, std::memory_order_release);
}

} // namespace BbGnmReady
