// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine BB_PASS_WORKERS: the persistent pass worker pool and the preflight stamp it publishes
// (docs/PASS_MT.md).

#include "render/pass_worker_pool.h"

#include <algorithm>
#include <cstdlib>

#include "memory/chunk_epoch.h"
#include "shim/bb_env.h"

namespace Vulkan::PassMt {
namespace {
/// One pointer: which pool the thread belongs to (never a large thread_local in libbbgpu).
thread_local const PassWorkerPool* tls_owner = nullptr;

std::mutex pool_mutex;
std::unique_ptr<PassWorkerPool> pool_storage;
std::atomic<PassWorkerPool*> pool_ptr{nullptr};
std::atomic<bool> pool_resolved{false};

struct ExitGuard {
    ~ExitGuard() { ShutdownPool(); }
};

u32 SlotOf(VAddr address, u64 size) {
    return u32(((address >> 4) * 0x9E3779B97F4A7C15ull ^ size * 0xC2B2AE3D27D4EB4Full) >> 57);
}
} // namespace

PassWorkerPool::PassWorkerPool(u32 count) : thread_count(std::clamp<u32>(count, 1, 8)) {
    threads.reserve(thread_count);
    for (u32 i = 0; i < thread_count; ++i) {
        threads.emplace_back([this] { Run(); });
    }
}

PassWorkerPool::~PassWorkerPool() {
    Shutdown();
}

bool PassWorkerPool::OnWorkerThread() const noexcept {
    return tls_owner == this;
}

void PassWorkerPool::Submit(std::function<void()> task) {
    {
        std::unique_lock lock{mutex};
        if (!stopping) {
            queue.push_back(std::move(task));
            ++pending;
            lock.unlock();
            wake.notify_one();
            return;
        }
    }
    task(); // after Shutdown: nothing is dropped
    completed.fetch_add(1, std::memory_order_release);
}

void PassWorkerPool::WaitIdle() {
    std::unique_lock lock{mutex};
    idle.wait(lock, [this] { return pending == 0; });
}

void PassWorkerPool::Shutdown() {
    {
        std::scoped_lock lock{mutex};
        if (stopping && threads.empty()) {
            return;
        }
        stopping = true;
    }
    wake.notify_all();
    for (auto& thread : threads) {
        if (thread.joinable()) {
            thread.join();
        }
    }
    threads.clear();
}

void PassWorkerPool::Run() {
    tls_owner = this;
    std::unique_lock lock{mutex};
    for (;;) {
        wake.wait(lock, [this] { return stopping || !queue.empty(); });
        if (queue.empty()) {
            return; // stopping, and the queue is drained
        }
        auto task = std::move(queue.front());
        queue.pop_front();
        lock.unlock();
        task();
        task = nullptr;
        completed.fetch_add(1, std::memory_order_release);
        lock.lock();
        if (--pending == 0) {
            idle.notify_all();
        }
    }
}

u32 ConfiguredWorkers() {
    const long long value = bb_env_int("BB_PASS_WORKERS", 0);
    if (value <= 0) {
        return 0;
    }
    if (value == 1) {
        return DefaultWorkerCount(std::thread::hardware_concurrency());
    }
    return u32(std::min<long long>(value, 8));
}

u32 DefaultWorkerCount(u32 hardware_threads) {
    return std::min<u32>(4, std::max<u32>(2, hardware_threads / 4));
}

PassWorkerPool* Pool() {
    if (pool_resolved.load(std::memory_order_acquire)) {
        return pool_ptr.load(std::memory_order_acquire);
    }
    std::scoped_lock lock{pool_mutex};
    if (!pool_resolved.load(std::memory_order_relaxed)) {
        static ExitGuard guard;
        (void)guard;
        if (const u32 count = ConfiguredWorkers(); count != 0) {
            pool_storage = std::make_unique<PassWorkerPool>(count);
            pool_ptr.store(pool_storage.get(), std::memory_order_release);
        }
        pool_resolved.store(true, std::memory_order_release);
    }
    return pool_ptr.load(std::memory_order_acquire);
}

void ShutdownPool() {
    std::unique_ptr<PassWorkerPool> dying;
    {
        std::scoped_lock lock{pool_mutex};
        pool_ptr.store(nullptr, std::memory_order_release);
        pool_resolved.store(false, std::memory_order_release);
        dying = std::move(pool_storage);
    }
    dying.reset(); // joins outside the lock: a queued task may call Pool()
}

PassPreflightStamp::PassPreflightStamp(const PassSlices& slices) : pass(slices) {
    pass.num_slices = std::min(pass.num_slices, MaxSlices);
    for (u32 i = 0; i < pass.num_slices; ++i) {
        u32 slot = SlotOf(pass.slices[i].address, pass.slices[i].size);
        while (index[slot] != 0) {
            slot = (slot + 1) % IndexSize;
        }
        index[slot] = u8(i + 1);
    }
}

const Slice* PassPreflightStamp::Find(VAddr address, u64 size) const noexcept {
    u32 slot = SlotOf(address, size);
    while (index[slot] != 0) {
        const Slice& slice = pass.slices[index[slot] - 1];
        if (slice.address == address && slice.size == size) {
            return &slice;
        }
        slot = (slot + 1) % IndexSize;
    }
    return nullptr;
}

namespace {
void Validate(PassPreflightStamp& stamp, u64 boundary_generation) {
    // One thread: a task already runs on the pool and must not wait for it.
    stamp.check = CheckPass(stamp.pass, boundary_generation, 1);
    if (!stamp.check.Ok()) {
        NotePreflightStale();
    }
    stamp.state.store(stamp.check.Ok() ? PassPreflightStamp::Holds : PassPreflightStamp::Stale,
                      std::memory_order_release);
}
} // namespace

void SubmitPreflight(const std::shared_ptr<PassPreflightStamp>& stamp, u64 boundary_generation) {
    if (PassWorkerPool* pool = Pool()) {
        pool->Submit([stamp, boundary_generation] { Validate(*stamp, boundary_generation); });
    } else {
        Validate(*stamp, boundary_generation);
    }
}

} // namespace Vulkan::PassMt
