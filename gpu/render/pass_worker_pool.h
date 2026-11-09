// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine BB_PASS_WORKERS: a persistent pool of threads for the read-only pass work of BB_PASS_MT
// (docs/PASS_MT.md). A task never touches Vulkan state; it validates a pass's guest-memory slices
// and publishes a PassPreflightStamp that stage B may consult. Off by default
// (BB_PASS_WORKERS=0); nothing is created, no thread started, until it is >= 1.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "render/pass_mt.h"

namespace Vulkan::PassMt {

/// Condvar-driven (no spinning) pool. Tasks run in submission order per queue; Shutdown() lets the
/// queued ones finish, joins, and later Submit() calls run inline so no task is ever lost.
class PassWorkerPool {
public:
    explicit PassWorkerPool(u32 threads);
    ~PassWorkerPool();
    PassWorkerPool(const PassWorkerPool&) = delete;
    PassWorkerPool& operator=(const PassWorkerPool&) = delete;

    void Submit(std::function<void()> task);
    /// Blocks until every task submitted so far has finished.
    void WaitIdle();
    /// Idempotent; runs the remaining queue, then joins every thread.
    void Shutdown();

    [[nodiscard]] u32 Threads() const noexcept { return thread_count; }
    [[nodiscard]] std::uint64_t Completed() const noexcept {
        return completed.load(std::memory_order_acquire);
    }
    /// The calling thread is one of this pool's (a task must not wait on the pool it runs in).
    [[nodiscard]] bool OnWorkerThread() const noexcept;

private:
    void Run();

    u32 thread_count;
    std::mutex mutex;
    std::condition_variable wake;  ///< a task arrived or the pool stops
    std::condition_variable idle;  ///< the last pending task finished
    std::deque<std::function<void()>> queue;
    std::uint64_t pending = 0; ///< queued + running
    bool stopping = false;
    std::atomic<std::uint64_t> completed{0};
    std::vector<std::thread> threads;
};

/// BB_PASS_WORKERS: 0 (default) off, 1 on with DefaultWorkerCount(), N >= 2 on with N threads
/// (at most 8).
[[nodiscard]] u32 ConfiguredWorkers();
/// min(4, max(2, hardware_threads / 4)).
[[nodiscard]] u32 DefaultWorkerCount(u32 hardware_threads);

/// The lazily created process pool; nullptr while BB_PASS_WORKERS is 0.
[[nodiscard]] PassWorkerPool* Pool();
/// Joins and destroys the process pool; the next Pool() reads BB_PASS_WORKERS again. Also run at
/// process exit.
void ShutdownPool();

/// A pass's slices validated off the producer thread. `state` is published last (release); the
/// rest is immutable after that. Held while the pass's chunk generation matches and no slice is
/// stale: stage B may then skip the trap-page walk of a per-draw ChunkEpoch re-check.
struct PassPreflightStamp {
    enum State : u32 { Pending = 0, Holds, Stale };
    static constexpr u32 IndexSize = 128; ///< open addressing over <= MaxSlices slices

    std::atomic<u32> state{Pending};
    PassSlices pass;
    Check check;
    u8 index[IndexSize]{}; ///< slice number + 1, 0 = empty

    explicit PassPreflightStamp(const PassSlices& slices);
    /// The slice recorded for exactly this range, or nullptr.
    [[nodiscard]] const Slice* Find(VAddr address, u64 size) const noexcept;
};

/// Queues `stamp` for validation against `boundary_generation` on the pool; without a pool it is
/// validated here, inline. Either way `stamp->state` ends Holds or Stale.
void SubmitPreflight(const std::shared_ptr<PassPreflightStamp>& stamp, u64 boundary_generation);

} // namespace Vulkan::PassMt
