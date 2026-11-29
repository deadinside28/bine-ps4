// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: two-stage draw pipeline (docs/parallel_gpu.md, "Two-stage draw pipeline").
//
// The GPU command thread (stage A) decodes PM4, keeps the register file and selects pipelines;
// for a direct draw it writes a packet (the register blocks changed since the previous packet,
// the stages' user data, the draw parameters) into this ring and goes on decoding. The draw
// recording thread (stage B) owns the caches, the barriers and the command recording while
// packets are in flight: it applies each packet to its own copy of the registers and runs the
// rest of the draw. Anything else stage A does on that state waits for stage B to run dry
// (Drain) and then runs on stage A as before.

#pragma once

#include <cstdlib>
#include "shim/bb_env.h"
#include "bbport_threads.h"
#include "bbport_sections.h"
#include "bbport_timeline.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <cstdio>
#include <thread>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64)
#include <x86intrin.h>
#endif

#include "common/assert.h"
#include "common/thread.h"
#include "common/types.h"

namespace Vulkan {

class DrawPipe {
public:
    /// Runs a packet on stage B.
    using Handler = void (*)(void* context, const u8* packet, u32 size);

    DrawPipe(Handler handler_, void* context_) : handler{handler_}, context{context_} {
        ring = std::make_unique<u8[]>(Capacity);
        thread = std::jthread([this](std::stop_token stop) { Run(stop); });
    }

    ~DrawPipe() {
        Drain();
        for (auto& worker : resolvers) {
            worker.request_stop();
        }
        resolve_wake.fetch_add(1, std::memory_order_seq_cst);
        resolve_wake.notify_all();
        resolvers.clear(); // joined before the ring goes
        thread.request_stop();
        published.fetch_add(0, std::memory_order_seq_cst);
        wake.fetch_add(1, std::memory_order_seq_cst);
        wake.notify_one();
    }

    /// Called on stage B before it sleeps waiting for packets (the pass pool closes its open pass).
    void SetIdleHandler(void (*handler)(void*)) noexcept {
        idle_handler = handler;
    }
    /// True on the draw recording thread (and on a pass worker running its packets).
    [[nodiscard]] static bool OnStageB() noexcept {
        return on_stage_b;
    }
    /// A pass worker runs packets stage B handed it: it marks itself as stage B and names the
    /// packet it runs (RunningPacket), 0 when done.
    static void EnterPassWorker() noexcept {
        on_stage_b = true;
    }
    static void SetWorkerPacket(u64 number) noexcept {
        worker_packet = number;
    }
    [[nodiscard]] static bool InPassWorker() noexcept {
        return worker_packet != 0;
    }

    /// Stage A: space for a packet of `size` bytes (8-byte aligned), valid until Commit().
    u8* Begin(u32 size) {
        size = Align(size + sizeof(Header));
        ASSERT(size <= Capacity / 4);
        u64 at = head;
        const u64 offset = at % Capacity;
        if (offset + size > Capacity) {
            // Wrap: the rest of the ring is skipped (a header with zero size marks it).
            WaitForSpace(at, Capacity - offset);
            reinterpret_cast<Header*>(ring.get() + offset)->size = 0;
            at += Capacity - offset;
            head = at;
            published.store(at, std::memory_order_release);
        }
        WaitForSpace(at, size);
        pending_size = size;
        auto* header = reinterpret_cast<Header*>(ring.get() + at % Capacity);
        header->size = size;
        return reinterpret_cast<u8*>(header + 1);
    }

    /// Stage A: hands the packet from Begin() to stage B. `resolve`: a resolve worker completes
    /// it first (StartResolvers; without workers the flag is ignored).
    void Commit(u32 payload_size, bool resolve = false) {
        reinterpret_cast<Header*>(ring.get() + head % Capacity)->payload = payload_size;
        if (!resolvers.empty()) {
            auto& slot = slots[(packets + 1) & SlotMask];
            slot.at = head;
            slot.state.store(resolve ? SlotPending : SlotDone, std::memory_order_release);
        }
        head += pending_size;
        published.store(head, std::memory_order_seq_cst);
        ++packets;
        if (!resolvers.empty()) {
            published_packets.store(packets, std::memory_order_seq_cst);
            if (resolvers_sleeping.load(std::memory_order_seq_cst)) {
                resolve_wake.fetch_add(1, std::memory_order_seq_cst);
                resolve_wake.notify_all();
            }
        }
        if (sleeping.load(std::memory_order_seq_cst)) {
            wake.fetch_add(1, std::memory_order_seq_cst);
            wake.notify_one();
        }
    }

    /// Stage 2 (docs/pipeline_4stage.ru.md): `count` threads complete the packets committed with
    /// `resolve` in packet order of claim (each worker sees its own packets in increasing order),
    /// before stage B runs them. Called once, before any packet.
    using Resolver = void (*)(void* context, u8* packet, u32 size, u64 number, u32 worker);
    void StartResolvers(Resolver resolver_, u32 count) {
        resolver = resolver_;
        slots = std::make_unique<Slot[]>(SlotMask + 1);
        for (u32 i = 0; i < count; ++i) {
            resolvers.emplace_back([this, i](std::stop_token stop) { ResolverRun(stop, i); });
        }
    }
    [[nodiscard]] u32 ResolverCount() const noexcept {
        return static_cast<u32>(resolvers.size());
    }
    /// Stage A: waits until every packet up to `number` is resolved.
    void WaitResolved(u64 number) {
        if (resolvers.empty()) {
            return;
        }
        number = std::min(number, packets);
        while (resolved_prefix < number) {
            if (slots[(resolved_prefix + 1) & SlotMask].state.load(std::memory_order_acquire) ==
                SlotDone) {
                ++resolved_prefix;
            } else {
                ++resolve_waits;
                __builtin_ia32_pause();
            }
        }
    }
    u64 resolve_waits = 0; ///< statistics (stage A): spins waiting for resolve workers

    /// Why stage A drained (statistics): a PM4 opcode, or one of these.
    enum Reason : u32 {
        ReasonConstRam = 256,
        ReasonCommands,
        ReasonCompute,
        ReasonSubmissionEnd,
        ReasonDraw,
        ReasonRasterizer,
        NumReasons,
    };
    std::array<u64, NumReasons> drains_by_reason{};
    std::array<u64, NumReasons> cycles_by_reason{};

    /// Stage A: waits until stage B has run every committed packet.
    void Drain(u32 reason = ReasonRasterizer) {
        if (consumed.load(std::memory_order_acquire) == head) {
            return;
        }
        ++drains;
        const u32 slot = reason < NumReasons ? reason : ReasonRasterizer;
        ++drains_by_reason[slot];
        const u64 start = __rdtsc();
        // BB_DRAW_PIPE_DRAIN_WAIT: sleep on the progress instead of spinning with sched_yield.
        // Measured once on the Deck (d1c1): one level-load frame had the command thread spinning
        // here for 38.7 s of kernel time while stage B ran the frame's recording. The publisher
        // notifies only when somebody waits.
        static const bool blocking_wait = bb_env_on("BB_DRAW_PIPE_DRAIN_WAIT");
        if (blocking_wait) {
            // The counter is the publisher's handshake: a Drain that is about to sleep is seen
            // by PublishProgress, which then notifies; seq_cst keeps the pair from being
            // reordered on a weakly ordered target (the x86 release/acquire already sufficed).
            drain_waiters.fetch_add(1, std::memory_order_seq_cst);
            struct WaiterScope {
                std::atomic<u32>& waiters;
                ~WaiterScope() { waiters.fetch_sub(1, std::memory_order_seq_cst); }
            } waiter{drain_waiters};
            u64 seen = consumed.load(std::memory_order_acquire);
            while (seen != head) {
                consumed.wait(seen, std::memory_order_acquire);
                seen = consumed.load(std::memory_order_acquire);
            }
        } else {
            for (u32 spins = 0; consumed.load(std::memory_order_acquire) != head; ++spins) {
                if (spins < 4096) {
                    __builtin_ia32_pause();
                } else {
                    std::this_thread::yield();
                }
            }
        }
        const u64 waited = __rdtsc() - start;
        drain_cycles += waited;
        cycles_by_reason[slot] += waited;
    }

    /// Stage A: the number the next committed packet gets (packets are numbered from 1), and
    /// whether stage B has run the packet with that number.
    [[nodiscard]] u64 NextPacket() const noexcept {
        return packets + 1;
    }
    [[nodiscard]] u64 ConsumedPackets() const noexcept {
        return consumed_packets.load(std::memory_order_acquire);
    }
    [[nodiscard]] bool ReachedPacket(u64 number) const noexcept {
        return consumed_packets.load(std::memory_order_acquire) >= number;
    }
    /// Pass pool: stage B hands the packet it runs to a pass worker, which reads its bytes later.
    /// The packet and everything after it stay unreleased and count as not run (consumed,
    /// ReachedPacket, Drain) until Release(id). Stage B thread.
    u64 Hold() {
        std::scoped_lock lk{hold_mutex};
        const u64 id = next_hold++;
        holds.push_back({id, run_at.load(std::memory_order_relaxed),
                         run_packets.load(std::memory_order_relaxed) + 1, false});
        holding.store(true, std::memory_order_release);
        return id;
    }
    /// The pass worker is done with the packets held by `id` (any thread, any order).
    void Release(u64 id) {
        {
            std::scoped_lock lk{hold_mutex};
            for (auto& hold : holds) {
                if (hold.id == id) {
                    hold.done = true;
                    break;
                }
            }
            while (!holds.empty() && holds.front().done) {
                holds.pop_front();
            }
            if (holds.empty()) {
                holding.store(false, std::memory_order_release);
            }
        }
        PublishProgress();
    }

    /// Stage B: the number of the packet it runs.
    [[nodiscard]] u64 RunningPacket() const noexcept {
        return worker_packet != 0 ? worker_packet : run_packets.load(std::memory_order_relaxed) + 1;
    }
    /// Stage A: waits until stage B has run the packet `number` (Drain: all of them).
    void WaitForPacket(u64 number, u32 reason) {
        if (ReachedPacket(number)) {
            return;
        }
        ++drains;
        const u32 slot = reason < NumReasons ? reason : ReasonRasterizer;
        ++drains_by_reason[slot];
        const u64 start = __rdtsc();
        for (u32 spins = 0; !ReachedPacket(number); ++spins) {
            if (spins < 4096) {
                __builtin_ia32_pause();
            } else {
                std::this_thread::yield();
            }
        }
        const u64 waited = __rdtsc() - start;
        drain_cycles += waited;
        cycles_by_reason[slot] += waited;
    }

    /// Stage A: position after the last committed packet; Reached(position) once B ran it.
    [[nodiscard]] u64 Head() const noexcept {
        return head;
    }
    [[nodiscard]] bool Reached(u64 position) const noexcept {
        return consumed.load(std::memory_order_acquire) >= position;
    }

    [[nodiscard]] bool Idle() const noexcept {
        return consumed.load(std::memory_order_acquire) == head;
    }
    /// Stage B: the position of the packet it runs (packets before it have run).
    [[nodiscard]] u64 Consumed() const noexcept {
        return consumed.load(std::memory_order_acquire);
    }
    /// Stage B: bytes of packets committed and not run yet (the work queued for this thread).
    [[nodiscard]] u64 Backlog() const noexcept {
        return published.load(std::memory_order_acquire) - consumed.load(std::memory_order_relaxed);
    }

    /// Statistics (stage A): packets, drains that had to wait, cycles waited, cycles stage B
    /// spent running packets.
    u64 packets = 0, drains = 0, drain_cycles = 0;
    std::atomic<u64> busy_cycles{0};

private:
    struct Header {
        u32 size;    ///< bytes to the next packet (0: wrap to the ring start)
        u32 payload; ///< bytes written by the producer
    };
    static constexpr u64 Capacity = 16ull << 20;

    static constexpr u32 Align(u32 size) {
        return (size + 63) & ~63u;
    }

    /// consumed and consumed_packets: stage B's progress, or the oldest held packet.
    /// Monotonic: the consumer and a releasing worker may publish at once, and an older value
    /// must never replace a newer one (a waiter would wait for a stage B that went to sleep).
    void PublishProgress() {
        const auto raise = [](std::atomic<u64>& value, u64 to) {
            u64 seen = value.load(std::memory_order_relaxed);
            while (seen < to &&
                   !value.compare_exchange_weak(seen, to, std::memory_order_release,
                                                std::memory_order_relaxed)) {
            }
        };
        if (!holding.load(std::memory_order_acquire)) {
            raise(consumed_packets, run_packets.load(std::memory_order_acquire));
            raise(consumed, run_at.load(std::memory_order_acquire));
        } else {
            std::scoped_lock lk{hold_mutex};
            if (holds.empty()) {
                raise(consumed_packets, run_packets.load(std::memory_order_acquire));
                raise(consumed, run_at.load(std::memory_order_acquire));
            } else {
                raise(consumed_packets, holds.front().packet - 1);
                raise(consumed, holds.front().at);
            }
        }
        // BB_DRAW_PIPE_DRAIN_WAIT: a blocking Drain sleeps on `consumed`; the load keeps the
        // per-packet path free of the notify when nobody waits.
        if (drain_waiters.load(std::memory_order_seq_cst) != 0) {
            consumed.notify_all();
        }
    }

    void WaitForSpace(u64 at, u64 size) {
        while (at + size - consumed.load(std::memory_order_acquire) > Capacity) {
            __builtin_ia32_pause();
        }
    }

    void Run(std::stop_token stop) {
        Common::SetCurrentThreadName("bb:DrawRec");
        BbThreads::MakeCritical();
        on_stage_b = true;
        BbSections::recording_thread = true;
        u64 at = 0;
        while (true) {
            // Packets follow each other within microseconds while a frame is decoded: spin,
            // and sleep only after a longer pause (between frames).
            u64 available = published.load(std::memory_order_acquire);
            if (available == at) {
                BbTimeline::Note(BbTimeline::RecorderIdleBegin);
                // With few hardware threads (Steam Deck: 8) a long spin takes time from the
                // game's own threads. BB_PIPE_SPIN_US overrides.
                static const auto spin_time = std::chrono::microseconds([] {
                    if (const char* env = bb_env("BB_PIPE_SPIN_US")) {
                        return std::max(0, std::atoi(env));
                    }
                    return BbThreads::Available() >= 12 ? 200 : 50;
                }());
                const auto spin_until = std::chrono::steady_clock::now() + spin_time;
                for (u32 spins = 1; available == at; ++spins) {
                    if (stop.stop_requested()) {
                        return;
                    }
                    __builtin_ia32_pause();
                    if (!(spins & 255) && std::chrono::steady_clock::now() >= spin_until) {
                        // About to sleep: whatever stage B keeps open for more packets (a pass
                        // handed to a pass worker) ends here, before anyone waits for it.
                        if (idle_handler != nullptr) {
                            idle_handler(context);
                        }
                        const u32 seen = wake.load(std::memory_order_seq_cst);
                        sleeping.store(true, std::memory_order_seq_cst);
                        if (published.load(std::memory_order_seq_cst) == at &&
                            !stop.stop_requested()) {
                            wake.wait(seen, std::memory_order_seq_cst);
                        }
                        sleeping.store(false, std::memory_order_relaxed);
                    }
                    available = published.load(std::memory_order_acquire);
                }
                BbTimeline::Note(BbTimeline::RecorderIdleEnd);
            }
            const auto* header = reinterpret_cast<const Header*>(ring.get() + at % Capacity);
            if (header->size == 0) {
                at += Capacity - at % Capacity;
                run_at.store(at, std::memory_order_release);
                PublishProgress();
                continue;
            }
            if (!resolvers.empty()) {
                // Its resolve worker may still be completing it.
                const auto& slot = slots[(run_packets.load(std::memory_order_relaxed) + 1) &
                                         SlotMask];
                for (u32 spins = 0; slot.state.load(std::memory_order_acquire) != SlotDone;
                     ++spins) {
                    if (spins < 4096) {
                        __builtin_ia32_pause();
                    } else {
                        std::this_thread::yield();
                    }
                }
            }
            const u64 start = __rdtsc();
            handler(context, reinterpret_cast<const u8*>(header + 1), header->payload);
            busy_cycles.fetch_add(__rdtsc() - start, std::memory_order_relaxed);
            at += header->size;
            run_packets.fetch_add(1, std::memory_order_release);
            run_at.store(at, std::memory_order_release);
            PublishProgress();
        }
    }

    void ResolverRun(std::stop_token stop, u32 worker) {
        char name[16];
        std::snprintf(name, sizeof(name), "bb:Resolve%u", worker);
        Common::SetCurrentThreadName(name);
        static const auto spin_time = std::chrono::microseconds([] {
            if (const char* env = bb_env("BB_PIPE_SPIN_US")) {
                return std::max(0, std::atoi(env));
            }
            return BbThreads::Available() >= 12 ? 200 : 50;
        }());
        while (!stop.stop_requested()) {
            u64 number = next_claim.load(std::memory_order_relaxed);
            if (number > published_packets.load(std::memory_order_acquire)) {
                const auto spin_until = std::chrono::steady_clock::now() + spin_time;
                for (u32 spins = 1;
                     number > published_packets.load(std::memory_order_acquire); ++spins) {
                    if (stop.stop_requested()) {
                        return;
                    }
                    __builtin_ia32_pause();
                    if (!(spins & 255) && std::chrono::steady_clock::now() >= spin_until) {
                        const u32 seen = resolve_wake.load(std::memory_order_seq_cst);
                        resolvers_sleeping.fetch_add(1, std::memory_order_seq_cst);
                        if (number > published_packets.load(std::memory_order_seq_cst) &&
                            !stop.stop_requested()) {
                            resolve_wake.wait(seen, std::memory_order_seq_cst);
                        }
                        resolvers_sleeping.fetch_sub(1, std::memory_order_relaxed);
                    }
                    number = next_claim.load(std::memory_order_relaxed);
                }
                continue;
            }
            if (!next_claim.compare_exchange_weak(number, number + 1, std::memory_order_acq_rel)) {
                continue;
            }
            auto& slot = slots[number & SlotMask];
            if (slot.state.load(std::memory_order_acquire) == SlotPending) {
                auto* header = reinterpret_cast<Header*>(ring.get() + slot.at % Capacity);
                resolver(context, reinterpret_cast<u8*>(header + 1), header->payload, number,
                         worker);
                slot.state.store(SlotDone, std::memory_order_release);
            }
        }
    }

    // Packet slots of the resolve stage: as many as packets fit in the ring (64-byte minimum).
    static constexpr u64 SlotMask = (Capacity / 64) - 1;
    enum : u32 { SlotPending = 1, SlotDone = 2 };
    struct Slot {
        u64 at = 0; ///< the packet's header position
        std::atomic<u32> state{0};
    };
    std::unique_ptr<Slot[]> slots;
    Resolver resolver = nullptr;
    u64 resolved_prefix = 0; ///< stage A
    alignas(64) std::atomic<u64> published_packets{0};
    alignas(64) std::atomic<u64> next_claim{1};
    alignas(64) std::atomic<u32> resolve_wake{0};
    std::atomic<u32> resolvers_sleeping{0};
    std::vector<std::jthread> resolvers;

    static inline thread_local bool on_stage_b = false;
    /// Stage B, before it sleeps for want of packets (SetIdleHandler).
    void (*idle_handler)(void*) = nullptr;
    static inline thread_local u64 worker_packet = 0; ///< a pass worker's packet (SetWorkerPacket)
    Handler handler;
    void* context;
    std::unique_ptr<u8[]> ring;
    u64 head = 0; ///< stage A's write position
    u32 pending_size = 0;
    alignas(64) std::atomic<u64> published{0};
    alignas(64) std::atomic<u64> consumed{0};
    std::atomic<u64> consumed_packets{0}; ///< packets stage B has run (NextPacket numbers)
    // Stage B's own progress: the packets its handler ran and the position after them. consumed
    // and consumed_packets follow them unless a pass worker holds an earlier packet (Hold).
    std::atomic<u64> run_packets{0};
    alignas(64) std::atomic<u64> run_at{0};
    /// BB_DRAW_PIPE_DRAIN_WAIT: stage A threads sleeping in Drain (the publisher notifies only
    /// then, so the per-packet path pays one load and no futex call).
    std::atomic<u32> drain_waiters{0};
    struct HoldEntry {
        u64 id;
        u64 at;     ///< ring position of the held packet
        u64 packet; ///< its number
        bool done;
    };
    std::mutex hold_mutex;
    std::deque<HoldEntry> holds; ///< oldest first (hold_mutex)
    std::atomic<bool> holding{false};
    u64 next_hold = 1; ///< hold_mutex
    alignas(64) std::atomic<u32> wake{0};
    std::atomic<bool> sleeping{false};
    std::jthread thread;
};

} // namespace Vulkan
