// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_GAME_VK_DIRECT: the game threads' own compute-prep ring. Every slot is one
// ReadyGpuPrepInput (host-cached) and its ReadyGpuDrawRow (device-local) at the same index, so a
// draw's row id is its input slot. Slots are handed out in fixed 16-slot chunks; a chunk is
// reused once every slot of it was discarded or the GPU tick that read it is free. A reserved
// chunk that is never taken cannot stall later reservations. Nothing here takes a lock.
#pragma once

#include <algorithm>
#include <atomic>
#include <memory>
#include <span>
#include <vector>

#include "common/types.h"
#include "shader/abi_v2/ready_gpu_prep.h"
#include "vulkan/vk_common.h"

namespace VideoCore {
class Buffer;
}
namespace Vulkan {

class Instance;
class Scheduler;

namespace GameVkDirect {

inline constexpr u32 kPrepCapacity = 131072;
inline constexpr u64 kRecordingTick = ~0ull;
inline constexpr u32 kPrepChunkSlots = 16;
inline constexpr u32 kPrepNumChunks = kPrepCapacity / kPrepChunkSlots; // 8192 chunks

struct SlotChunk {
    u32 first_slot = 0;
    u32 count = 0;
};

/// Sorts non-empty slot chunks by `first_slot` and merges strictly adjacent runs
/// (`a.first_slot + a.count == b.first_slot`) so one 64-thread compute dispatch covers a
/// contiguous span instead of issuing one 16-slot dispatch per chunk. Never bridges gaps.
inline void CoalesceSlotChunks(std::span<const SlotChunk> in,
                               std::vector<SlotChunk>& out) {
    out.clear();
    out.reserve(in.size());
    for (const SlotChunk& chunk : in) {
        if (chunk.count != 0) {
            out.push_back(chunk);
        }
    }
    if (out.size() <= 1) {
        return;
    }
    std::sort(out.begin(), out.end(), [](const SlotChunk& a, const SlotChunk& b) {
        return a.first_slot < b.first_slot;
    });
    std::size_t write = 0;
    for (std::size_t read = 1; read < out.size(); ++read) {
        if (out[write].first_slot + out[write].count == out[read].first_slot) {
            out[write].count += out[read].count;
        } else {
            out[++write] = out[read];
        }
    }
    out.resize(write + 1);
}

/// The prep ring handed out in fixed-size chunks by a non-blocking probe: a chunk that is never
/// taken (or re-recorded over) no longer stalls every later reservation behind it. A chunk's
/// `tick` is 0 (free), kRecordingTick (reserved by a game thread) or a submission tick that is
/// cleared once the scheduler says it finished. Heap-backed: no thread_local state.
struct PrepChunkPool {
    struct Chunk {
        std::atomic<u64> tick{0};
        std::atomic<u32> live_mask{0};
    };

    std::unique_ptr<Chunk[]> chunks;
    std::atomic<u32> cursor{0};
    std::atomic<u64> completed_tick{0};

    void Initialize() {
        chunks = std::make_unique<Chunk[]>(kPrepNumChunks);
        cursor.store(0, std::memory_order_relaxed);
        completed_tick.store(0, std::memory_order_relaxed);
    }

    void Reset() noexcept {
        chunks.reset();
        cursor.store(0, std::memory_order_relaxed);
        completed_tick.store(0, std::memory_order_relaxed);
    }

    [[nodiscard]] bool Initialized() const noexcept { return chunks != nullptr; }

    /// Claims one chunk holding `count` slots; false when every chunk is live or in flight.
    [[nodiscard]] bool Reserve(u32 count, u32& out_first_slot) noexcept {
        if (!Initialized() || count == 0 || count > kPrepChunkSlots) {
            return false;
        }
        const u32 start = cursor.fetch_add(1, std::memory_order_relaxed);
        // One frontier snapshot per reservation: concurrent retirements show up on the next
        // call. Reloading this atomic for every probe of a full pool turned one failed
        // reservation into thousands of loads.
        const u64 done = completed_tick.load(std::memory_order_acquire);
        for (u32 probe = 0; probe < kPrepNumChunks; ++probe) {
            const u32 c = (start + probe) % kPrepNumChunks;
            u64 t = chunks[c].tick.load(std::memory_order_acquire);
            if (t != 0 && (t == kRecordingTick || t > done)) {
                continue;
            }
            if (chunks[c].tick.compare_exchange_strong(t, kRecordingTick,
                                                       std::memory_order_acq_rel,
                                                       std::memory_order_acquire)) {
                const u32 mask = count >= 32 ? ~0u : ((u32{1} << count) - 1u);
                chunks[c].live_mask.store(mask, std::memory_order_release);
                out_first_slot = c * kPrepChunkSlots;
                return true;
            }
        }
        return false;
    }

    /// Gives `count` reserved-but-unused slots back; the chunk itself is freed once every live
    /// bit is gone, so a span's unused tail does not unlock the slots its draws still name.
    void Discard(u32 first_slot, u32 count) noexcept {
        if (!Initialized() || count == 0 || first_slot >= kPrepCapacity) {
            return;
        }
        count = std::min(count, kPrepCapacity - first_slot);
        for (u32 pos = first_slot; pos < first_slot + count;) {
            const u32 c = pos / kPrepChunkSlots;
            const u32 off = pos % kPrepChunkSlots;
            const u32 n = std::min(count - (pos - first_slot), kPrepChunkSlots - off);
            const u32 mask = (n >= 32 ? ~0u : ((u32{1} << n) - 1u)) << off;
            const u32 prev = chunks[c].live_mask.fetch_and(~mask, std::memory_order_acq_rel);
            if ((prev & ~mask) == 0u) {
                u64 expected = kRecordingTick;
                chunks[c].tick.compare_exchange_strong(expected, 0, std::memory_order_release,
                                                       std::memory_order_relaxed);
            }
            pos += n;
        }
    }

    /// A span naming these slots was submitted with `tick`; `tick == 0` frees immediately.
    void TrackSubmitted(u32 first_slot, u32 count, u64 tick) noexcept {
        if (!Initialized() || count == 0 || first_slot >= kPrepCapacity) {
            return;
        }
        const u32 clamped = std::min(count, kPrepCapacity - first_slot);
        for (u32 pos = first_slot; pos < first_slot + clamped;) {
            const u32 c = pos / kPrepChunkSlots;
            const u32 off = pos % kPrepChunkSlots;
            const u32 n = std::min(clamped - (pos - first_slot), kPrepChunkSlots - off);
            chunks[c].live_mask.store(0, std::memory_order_relaxed);
            chunks[c].tick.store(tick, std::memory_order_release);
            pos += n;
        }
    }

    /// Advances the completion frontier and frees every chunk whose submission tick it covers.
    void RetireUpTo(u64 completed) noexcept {
        if (!Initialized()) {
            return;
        }
        u64 done = completed_tick.load(std::memory_order_relaxed);
        while (done < completed && !completed_tick.compare_exchange_weak(
                                        done, completed, std::memory_order_acq_rel,
                                        std::memory_order_relaxed)) {
        }
        for (u32 c = 0; c < kPrepNumChunks; ++c) {
            u64 t = chunks[c].tick.load(std::memory_order_acquire);
            while (t != 0 && t != kRecordingTick && t <= completed) {
                if (chunks[c].tick.compare_exchange_weak(t, 0, std::memory_order_release,
                                                         std::memory_order_relaxed)) {
                    break;
                }
            }
        }
    }

    /// Frees every submitted chunk whose tick the scheduler's timeline already finished.
    template <typename IsFreeFn>
    void RetireIf(IsFreeFn&& is_free) noexcept {
        if (!Initialized()) {
            return;
        }
        for (u32 c = 0; c < kPrepNumChunks; ++c) {
            u64 t = chunks[c].tick.load(std::memory_order_acquire);
            if (t != 0 && t != kRecordingTick && is_free(t)) {
                chunks[c].tick.compare_exchange_strong(t, 0, std::memory_order_release,
                                                       std::memory_order_relaxed);
            }
        }
    }
};

/// Creates the input/row buffers. False (the feature stays off) on allocation failure.
[[nodiscard]] bool PrepArenaInitialize(const Instance& instance);
void PrepArenaShutdown() noexcept;
[[nodiscard]] bool PrepArenaAvailable() noexcept;

/// Multi-producer bump allocation of `count` consecutive slots. False when the ring has no room
/// for the whole chunk (the caller closes its span and keeps recording later).
[[nodiscard]] bool ReserveChunk(u32 count, u32& out_first_slot) noexcept;
[[nodiscard]] Shader::AbiV2::ReadyGpuPrepInput* InputPtr(u32 slot) noexcept;
void FlushInputs(u32 first_slot, u32 count) noexcept;
[[nodiscard]] u64 RowsBaseBda() noexcept;

/// A reservation the caller abandoned before it could be submitted: marks those slots unused; the
/// chunk itself is freed to reuse once no live slot of it remains.
void DiscardChunk(u32 first_slot, u32 count) noexcept;

/// GPU thread: the span that names this chunk is in the submission of `tick`; retire it after
/// that tick completed.
void TrackSubmittedRange(u32 first_slot, u32 count, u64 tick) noexcept;
/// GPU thread: frees every chunk whose tick is 0 (never submitted) or <= `completed_tick`.
void RetireUpTo(u64 completed_tick) noexcept;
/// GPU thread: frees every submitted chunk the scheduler's timeline already finished. Unlike a
/// FIFO frontier, a chunk nobody took cannot block the later ones. `refresh` asks the driver for
/// the GPU tick first (the per-frame boundary); the per-draw call only reads the known tick.
void RetireCompleted(Scheduler& scheduler, bool refresh = false) noexcept;

/// GPU thread, before the graphics pass opens: uploads each chunk's input records into the
/// device rows with the shared compute pipeline, in `chunks` order, then emits one compute ->
/// vertex|fragment shader-write/read barrier.
void DispatchChunks(vk::CommandBuffer cmd, vk::DescriptorSet ready_set,
                    std::span<const SlotChunk> chunks) noexcept;

} // namespace GameVkDirect
} // namespace Vulkan
