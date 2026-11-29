// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine: the post thread's queue (post_draw_thread.h).

#include "render/post_draw_thread.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <x86intrin.h>
#endif

#include "common/assert.h"
#include "common/thread.h"

namespace Vulkan {

PostDrawThread::PostDrawThread(Handler handler_, void* context_)
    : handler{handler_}, context{context_} {
    ring = std::make_unique<u8[]>(Capacity);
    thread = std::jthread([this](std::stop_token stop) { Run(stop); });
}

PostDrawThread::~PostDrawThread() {
    Flush();
    thread.request_stop();
    wake.fetch_add(1, std::memory_order_seq_cst);
    wake.notify_one();
}

u8* PostDrawThread::Begin(u32 size) {
    size = Align(size + sizeof(Header));
    ASSERT(size <= Capacity / 4);
    const u64 offset = head % Capacity;
    if (offset + size > Capacity) {
        // Wrap: the rest of the ring is skipped (a header with zero size marks it).
        WaitForSpace(head, Capacity - offset);
        reinterpret_cast<Header*>(ring.get() + offset)->size = 0;
        head += Capacity - offset;
        published.store(head, std::memory_order_release);
    }
    WaitForSpace(head, size);
    pending_size = size;
    auto* header = reinterpret_cast<Header*>(ring.get() + head % Capacity);
    header->size = size;
    return reinterpret_cast<u8*>(header + 1);
}

void PostDrawThread::Commit() {
    reinterpret_cast<Header*>(ring.get() + head % Capacity)->payload =
        pending_size - u32(sizeof(Header));
    head += pending_size;
    published.store(head, std::memory_order_seq_cst);
    if (sleeping.load(std::memory_order_seq_cst)) {
        wake.fetch_add(1, std::memory_order_seq_cst);
        wake.notify_one();
    }
}

void PostDrawThread::WaitForSpace(u64 at, u64 size) {
    // The ring holds [consumed, head): the new bytes must not reach a record not yet run.
    while (at + size - consumed.load(std::memory_order_acquire) > Capacity) {
        waiting.store(true, std::memory_order_seq_cst);
        const u64 seen = consumed.load(std::memory_order_acquire);
        if (at + size - seen > Capacity) {
            consumed.wait(seen, std::memory_order_acquire);
        }
        waiting.store(false, std::memory_order_relaxed);
    }
}

void PostDrawThread::Flush() {
    if (on_post_thread) {
        return;
    }
    u64 seen = consumed.load(std::memory_order_acquire);
    if (seen == head) {
        return;
    }
    flushes.fetch_add(1, std::memory_order_relaxed);
    const u64 start = __rdtsc();
    // A short spin first: the post thread is usually a few draws behind.
    for (u32 spin = 0; spin < 4096 && seen != head; ++spin) {
        _mm_pause();
        seen = consumed.load(std::memory_order_acquire);
    }
    while (seen != head) {
        waiting.store(true, std::memory_order_seq_cst);
        seen = consumed.load(std::memory_order_acquire);
        if (seen != head) {
            consumed.wait(seen, std::memory_order_acquire);
            seen = consumed.load(std::memory_order_acquire);
        }
    }
    waiting.store(false, std::memory_order_relaxed);
    flush_waits.fetch_add(__rdtsc() - start, std::memory_order_relaxed);
}

void PostDrawThread::Run(std::stop_token stop) {
    Common::SetCurrentThreadName("bb:PostDraw");
    on_post_thread = true;
    u64 at = 0;
    while (true) {
        u64 end = published.load(std::memory_order_acquire);
        if (at == end) {
            for (u32 spin = 0; spin < 2048 && at == end; ++spin) {
                _mm_pause();
                end = published.load(std::memory_order_acquire);
            }
        }
        if (at == end) {
            if (stop.stop_requested()) {
                return;
            }
            const u32 ticket = wake.load(std::memory_order_seq_cst);
            sleeping.store(true, std::memory_order_seq_cst);
            end = published.load(std::memory_order_seq_cst);
            if (at == end) {
                wake.wait(ticket, std::memory_order_seq_cst);
            }
            sleeping.store(false, std::memory_order_relaxed);
            continue;
        }
        while (at != end) {
            const auto* header = reinterpret_cast<const Header*>(ring.get() + at % Capacity);
            if (header->size == 0) {
                at += Capacity - at % Capacity;
                continue;
            }
            handler(context, reinterpret_cast<const u8*>(header + 1), header->payload);
            at += header->size;
            consumed.store(at, std::memory_order_release);
            if (waiting.load(std::memory_order_seq_cst)) {
                consumed.notify_all();
            }
        }
        consumed.store(at, std::memory_order_seq_cst);
        if (waiting.load(std::memory_order_seq_cst)) {
            consumed.notify_all();
        }
    }
}

} // namespace Vulkan
