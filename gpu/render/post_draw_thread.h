// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine: BB_POST_THREAD — the second half of stage A on its own thread (docs/PASS_POOL.ru.md,
// "Этап A на два потока").
//
// Stage A decodes PM4, keeps the register file and selects the pipeline of a draw; packing the
// draw (Rasterizer::PostDraw: the constants into the ring, the pending reads, the packet for the
// draw pipe) is more than half of its time in inFAMOUS. With this queue stage A only records
// what PostDraw needs (the register blocks the draw changed, the stages' user data, the V#s the
// selection read) and goes on decoding; the post thread runs PostDraw for the records in order.
// Everything else stage A does on that state first waits for the queue to run dry (Flush), so
// the post thread is the only writer while it has work and stage A the only one otherwise.

#pragma once

#include <atomic>
#include <memory>
#include <thread>

#include "common/types.h"

namespace Vulkan {

class PostDrawThread {
public:
    /// Runs one record on the post thread.
    using Handler = void (*)(void* context, const u8* record, u32 size);

    PostDrawThread(Handler handler, void* context);
    ~PostDrawThread();

    /// Space for a record of `size` bytes; Commit publishes it. Stage A only.
    u8* Begin(u32 size);
    void Commit();

    /// Waits until the post thread has run every committed record. No-op on the post thread.
    void Flush();

    [[nodiscard]] bool Idle() const noexcept {
        return consumed.load(std::memory_order_acquire) == head;
    }
    /// True on the post thread.
    [[nodiscard]] static bool OnPostThread() noexcept {
        return on_post_thread;
    }

    std::atomic<u64> flushes{0};      ///< Flush calls that found work (for the statistics)
    std::atomic<u64> flush_waits{0};  ///< TSC cycles stage A waited in them

private:
    struct Header {
        u32 size;    ///< bytes to the next record; 0: wrap to the start of the ring
        u32 payload; ///< the record's own bytes
    };
    static constexpr u64 Capacity = 8ull << 20;
    static constexpr u32 Align(u32 size) {
        return (size + 63) & ~63u;
    }

    void Run(std::stop_token stop);
    void WaitForSpace(u64 at, u64 size);

    Handler handler;
    void* context;
    std::unique_ptr<u8[]> ring;
    u64 head = 0;         ///< stage A's write position
    u32 pending_size = 0; ///< the record Begin reserved
    alignas(64) std::atomic<u64> published{0};
    alignas(64) std::atomic<u64> consumed{0};
    alignas(64) std::atomic<u32> wake{0};
    std::atomic<bool> sleeping{false};
    std::atomic<bool> waiting{false}; ///< stage A sleeps in Flush or WaitForSpace
    std::jthread thread;
    static inline thread_local bool on_post_thread = false;
};

} // namespace Vulkan
