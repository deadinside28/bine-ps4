// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: small read-only guest buffers (constants) copied by the GPU command thread (stage A of
// the draw pipeline, vk_draw_pipe.h) into this ring, so the draw recording thread only binds
// them. Positions are monotonic byte counts; a region is reused once the submission that
// recorded its last draw has completed on the GPU. Stage B stamps each packet it records with
// the submission tick (Stamp), stage A retires stamps whose tick the GPU has passed.

#pragma once

#include <array>
#include "shim/bb_env.h"
#include <atomic>
#include <mutex>
#include <vector>

#include "common/assert.h"
#include "common/types.h"
#include "buffers/buffer.h"
#include "render/scheduler.h"
#include "vulkan/instance.h"

namespace Vulkan {

class ConstantRing {
public:
    /// 32 MiB, 16 on GPUs with 3 GiB of VRAM or less (a full ring only sends a binding to stage
    /// B); BB_CONSTANT_RING_MB another size.
    static u64 CapacityFor(const Instance& instance) {
        const char* env = bb_env("BB_CONSTANT_RING_MB");
        const u64 mb = env ? std::strtoull(env, nullptr, 10) : 0;
        const bool small = !instance.IsIntegrated() && instance.GetTotalMemoryBudget() <= (3ull << 30);
        return (mb ? mb : small ? 16ull : 32ull) << 20;
    }
    const u64 Capacity;

    ConstantRing(const Instance& instance, Scheduler& scheduler_)
        : Capacity{CapacityFor(instance)}, scheduler{scheduler_},
          buffer{instance, 0, Capacity, VideoCore::MemoryType::Stream, "bbport constant ring"},
          holds((Capacity >> 16) + 1) {
        ASSERT(!buffer.mapped_data.empty());
    }

    [[nodiscard]] vk::Buffer Handle() const noexcept {
        return buffer.Handle();
    }
    /// BB_V2_TABLE: the ring's device address; a table entry is the address plus the region's
    /// ring offset.
    [[nodiscard]] vk::DeviceAddress Address() const noexcept {
        return buffer.BufferDeviceAddress();
    }

    /// Stage A: `size` bytes at `alignment`; returns the ring offset, or nullopt when the ring is
    /// still in use by the GPU (the caller leaves the binding to stage B).
    std::optional<u64> Allocate(u64 size, u64 alignment) {
        u64 at = (position + alignment - 1) & ~(alignment - 1);
        if (at % Capacity + size > Capacity) {
            at += Capacity - at % Capacity; // wrap to the ring start
        }
        const auto in_use = [&] { return at + size > Capacity && at + size - Capacity > retired; };
        if (in_use()) {
            Retire();
            if (in_use()) {
                return std::nullopt;
            }
        }
        // Copies read again by later packets (Reuse): their 64 KiB are overwritten only once the
        // GPU is past the last packet that read them.
        for (; (next_hold << 16) + Capacity < at + size; ++next_hold) {
            Hold& hold = holds[next_hold % holds.size()];
            if (hold.key != next_hold) {
                continue;
            }
            if (retired < hold.until) {
                Retire();
                if (retired < hold.until) {
                    return std::nullopt;
                }
            }
            hold.key = ~0ull;
        }
        position = at + size;
        last_at = at;
        return at % Capacity;
    }

    /// Stage A: where (a monotonic position) the last Allocate put its bytes.
    [[nodiscard]] u64 LastAllocated() const noexcept {
        return last_at;
    }

    /// Stage A: the bytes an earlier Allocate put at monotonic position `at` read again by the
    /// packet being collected (BB_RING_DEDUP: the same guest bytes, unchanged). Their region is
    /// then held until the GPU is past a stamp ending after the current position, i.e. past this
    /// packet. Nullopt when they are too old (a quarter of the ring back).
    std::optional<u64> Reuse(u64 at, u64 size) {
        if (at + size > position || at + Capacity / 4 < position) {
            return std::nullopt;
        }
        Hold& hold = holds[(at >> 16) % holds.size()];
        if (hold.key != at >> 16) {
            hold = {at >> 16, 0};
        }
        hold.until = std::max(hold.until, position + 1);
        return at % Capacity;
    }

    [[nodiscard]] u8* Data(u64 offset) noexcept {
        return buffer.mapped_data.data() + offset;
    }

    /// Stage A, after writing: makes the bytes visible to the GPU.
    void Flush(u64 offset, u64 size) {
        buffer.Flush(offset, size);
    }

    /// Stage A: the position the next packet's allocations end at.
    [[nodiscard]] u64 Position() const noexcept {
        return position;
    }

    /// Stage B, after recording a packet whose allocations end at `end`. Stamps of one
    /// submission tick are merged: only the last end per tick is published. Several pass workers
    /// record packets at once: the pending stamp state is theirs together, a short spinlock (no
    /// waits inside) keeps one publication in order.
    void Stamp(u64 end) {
        const std::lock_guard lock{stamp_lock};
        // Read under the lock: a tick read before it could be older than one another worker
        // published meanwhile, and the pending stamp would go backwards.
        const u64 tick = scheduler.CurrentTick();
        if (tick != pending_tick && pending_end != last_published) {
            Publish(pending_end, pending_tick);
        }
        if (tick != pending_tick) {
            pending_end = end;
            pending_tick = tick;
        } else if (end > pending_end) {
            pending_end = end;
        }
    }

    /// Stage B, after any packet (including submission tasks that advance the scheduler tick
    /// while the ring is full and `end` cannot advance).
    void OnTick(u64 tick) {
        const std::lock_guard lock{stamp_lock};
        if (tick != pending_tick && pending_end != last_published) {
            Publish(pending_end, pending_tick);
        }
    }

private:
    /// A spinlock: those sections are a few stores, and a worker must not sleep on them.
    class SpinLock {
    public:
        void lock() noexcept {
            while (flag.test_and_set(std::memory_order_acquire)) {
                __builtin_ia32_pause();
            }
        }
        void unlock() noexcept { flag.clear(std::memory_order_release); }
    private:
        std::atomic_flag flag = ATOMIC_FLAG_INIT;
    };

    void Publish(u64 end, u64 tick) {
        const u64 at = stamps_head.load(std::memory_order_relaxed);
        if (at - stamps_tail.load(std::memory_order_acquire) >= stamps.size()) {
            return; // full: this region retires with a later stamp
        }
        stamps[at % stamps.size()] = {end, tick};
        stamps_head.store(at + 1, std::memory_order_release);
        last_published = end;
    }

    void Retire() {
        auto* semaphore = scheduler.GetWorkSemaphore();
        semaphore->Refresh();
        u64 at = stamps_tail.load(std::memory_order_relaxed);
        const u64 head = stamps_head.load(std::memory_order_acquire);
        while (at < head && semaphore->IsFree(stamps[at % stamps.size()].tick)) {
            retired = stamps[at % stamps.size()].end;
            ++at;
        }
        stamps_tail.store(at, std::memory_order_release);
    }

    struct StampEntry {
        u64 end;
        u64 tick;
    };
    Scheduler& scheduler;
    VideoCore::Buffer buffer;
    u64 position = 0;     ///< stage A
    u64 retired = 0;      ///< stage A: the GPU is done with everything before this
    u64 last_at = 0;      ///< stage A: LastAllocated
    /// Stage A (Reuse): 64 KiB of the ring (monotonic position >> 16) -> the position `retired`
    /// must pass before they are overwritten. A slot per 64 KiB of the ring (a map was 4 % of
    /// inFAMOUS's GPU command thread on a Steam Deck): a region's hold is released before the
    /// ring comes round to the region sharing its slot.
    struct Hold {
        u64 key = ~0ull; ///< position >> 16, ~0: none
        u64 until = 0;
    };
    std::vector<Hold> holds;
    u64 next_hold = 0; ///< the first region whose hold Allocate has not released yet
    SpinLock stamp_lock; ///< pending_end/pending_tick/last_published/stamps: all recording threads
    u64 pending_end = 0, pending_tick = 0, last_published = 0; ///< stage B, stamp_lock
    std::array<StampEntry, 1024> stamps{};
    alignas(64) std::atomic<u64> stamps_head{0}; ///< stage B writes
    alignas(64) std::atomic<u64> stamps_tail{0}; ///< stage A reads
};

} // namespace Vulkan
