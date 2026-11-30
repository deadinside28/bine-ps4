// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_GAME_VK_DIRECT: the game threads' own compute-prep ring. Every slot is one
// ReadyGpuPrepInput (host-cached) and its ReadyGpuDrawRow (device-local) at the same index, so a
// draw's row id is its input slot. Slots are handed out in fixed 16-slot chunks; a chunk is
// reused once every slot of it was discarded or the GPU tick that read it is free. A reserved
// chunk that is never taken cannot stall later reservations. Per-chunk state is serialized by
// striped mutexes (see PrepChunkPool::chunk_locks): a chunk is never handed out while a dispatch
// that read it, or the recording that owns it, is still in flight.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <memory>
#include <mutex>
#include <span>
#include <utility>
#include <vector>

#include "common/assert.h"
#include "common/types.h"
#include "shader/abi_v2/ready_gpu_prep.h"
#include "vulkan/vk_common.h"

namespace VideoCore {
struct Buffer;
class BufferCache;
}
namespace Vulkan {

class Instance;
class Scheduler;

namespace GameVkDirect {

inline constexpr u32 kPrepCapacity = 131072;
inline constexpr u32 kMultiPrepCapacity = 4096;
inline constexpr u64 kRecordingTick = ~0ull;
inline constexpr u32 kPrepChunkSlots = 16;
inline constexpr u32 kPrepNumChunks = kPrepCapacity / kPrepChunkSlots; // 8192 chunks

/// BB_GAME_VK_DIRECT_PREDISPATCH_COMPACT: one host-cached u32 list per pre-dispatch wave, packed
/// with the wave's slot indices so the gaps between coalesced runs cost no extra dispatch. The
/// list is a ring of 16 segments (1 MiB); a segment is reused only once every tick that read it
/// finished. Heap-backed: no thread_local state.
inline constexpr u32 kSlotListSegments = 16;
inline constexpr u32 kSlotListSegmentCapacity = 16384;
inline constexpr u32 kSlotListCapacity = kSlotListSegments * kSlotListSegmentCapacity;

/// The pure allocation policy of the slot-list ring (tests drive it without a device). Writes
/// never wrap inside a segment: `seg_offset` only grows while `seg_cursor` stays put, so an
/// allocation never overlaps an earlier one of the same fill pass.
struct SlotListRing {
    std::array<u64, kSlotListSegments> seg_ticks{};
    u32 seg_cursor = 0;
    u32 seg_offset = 0;

    [[nodiscard]] bool TryAlloc(u32 count, u64 current_tick, u64 completed_tick,
                                u32& out_first_index, u32& out_seg) noexcept {
        if (count == 0 || count > kSlotListSegmentCapacity) {
            return false;
        }
        if (seg_offset + count > kSlotListSegmentCapacity) {
            const u32 next = (seg_cursor + 1) % kSlotListSegments;
            // The next segment may only be entered once every dispatch that read it completed:
            // its old contents may still be in flight, and rewriting them would corrupt a wave.
            if (seg_ticks[next] != 0 && seg_ticks[next] > completed_tick) {
                return false;
            }
            seg_cursor = next;
            seg_offset = 0;
            seg_ticks[next] = 0;
        }
        out_first_index = seg_cursor * kSlotListSegmentCapacity + seg_offset;
        out_seg = seg_cursor;
        seg_offset += count;
        const u64 mark = current_tick != 0 ? current_tick : 1;
        seg_ticks[seg_cursor] = std::max(seg_ticks[seg_cursor], mark);
        return true;
    }
};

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

/// A prep chunk queued by a recording thread for dispatch ahead of the next pass: `gen` tells the
/// GPU thread whether the chunk still holds the same recording it saw at enqueue time.
struct PendingPrepChunk {
    SlotChunk chunk{};
    u32 gen = 0;
    u64 table_epoch = 0;
    u64 invalidation_epoch = 0;
    vk::DescriptorSet ready_set{};
};

struct PreDispatchResult {
    u32 waves = 0;
    u32 chunks = 0;
    u32 dispatches = 0;
};

/// The prep ring handed out in fixed-size chunks by a non-blocking probe: a chunk that is never
/// taken (or re-recorded over) no longer stalls every later reservation behind it. A chunk's
/// `tick` is 0 (free), kRecordingTick (reserved by a game thread) or a submission tick that is
/// cleared once the scheduler says it finished. Heap-backed: no thread_local state.
struct PrepChunkPool {
    struct Chunk {
        std::atomic<u64> tick{0};
        std::atomic<u32> live_mask{0};
        /// Bumped when an idle chunk is claimed: a queued pre-dispatch entry is dropped when the
        /// chunk was recycled for another recording in the meantime.
        std::atomic<u32> gen{0};
        /// The submission tick of a compute dispatch that already read this chunk ahead of a
        /// pass, or 0. Discard/TrackSubmitted never free the chunk before that tick finishes.
        std::atomic<u64> dispatched_tick{0};
        /// What the last pre-dispatch read and under which environment, so a later span can tell
        /// whether its rows are ready. Written and read under LockFor(chunk), never unlocked.
        u64 dispatched_table_epoch = 0;
        u64 dispatched_invalidation_epoch = 0;
        vk::DescriptorSet dispatched_ready_set{};
        /// BB_GAME_VK_DIRECT_HOST_PREP: true when the GX recording thread built every ReadyGpuDrawRow
        /// in this chunk directly into host-cached memory; skipped by PreDispatchReadyChunks while
        /// epochs and host_resolve_snapshot still match.
        std::atomic<bool> host_prepped{false};
        /// True when `ReadyGpuPrepInput` records were intentionally omitted for this host-prepped
        /// chunk (static-only textures); `ready_flat_prep.comp` must never read unwritten inputs.
        std::atomic<bool> host_inputs_omitted{false};
        /// Seqlock sequence for lock-free reader validation of host_prepped + dispatched_* fields.
        std::atomic<u32> host_prep_seq{0};
        /// Last `host_prep_seq` uploaded to DeviceLocal `rows` via `SyncHostPreppedRows`
        /// (`BB_DGPU_HOST_PREP_VRAM_ROWS`). 0 when not yet uploaded for the current recording.
        std::atomic<u32> vram_synced_seq{0};
        u64 host_resolve_snapshot = 0;
    };

    /// Striped per-chunk state serialization. A caller holds at most one stripe at a time and
    /// never takes `predispatch_mutex` while holding one (EnqueuePreDispatch only appends).
    static constexpr std::size_t kChunkLockStripes = 64;
    std::array<std::mutex, kChunkLockStripes> chunk_locks;
    [[nodiscard]] std::mutex& LockFor(u32 chunk_index) noexcept {
        return chunk_locks[chunk_index & (kChunkLockStripes - 1)];
    }

    std::unique_ptr<Chunk[]> chunks;
    std::atomic<u32> cursor{0};
    std::atomic<u64> completed_tick{0};
    /// The chunks parked on a submission tick, `{chunk_index, wait_tick}`, in the order they were
    /// parked: retirement walks this list instead of all 8192 chunks. A chunk cannot be reserved
    /// while its tick is non-zero, so an entry stays valid until RetireUpTo/RetireIf frees it
    /// (a later Discard/TrackSubmitted appends its newer tick as a second entry). A chunk lock is
    /// never held while taking retire_mutex.
    std::mutex retire_mutex;
    std::vector<std::pair<u32, u64>> retire_list;
    /// Chunks a recording thread published and the GPU thread has not dispatched yet. Appended
    /// under the mutex, drained with a swap before a pass opens.
    std::mutex predispatch_mutex;
    std::vector<PendingPrepChunk> pending_predispatch;
    std::atomic<u32> pending_predispatch_count{0};
    /// Host-prepped chunks `{chunk_index, gen}` queued by GX threads for coalesced DMA upload to
    /// DeviceLocal VRAM (`BB_DGPU_HOST_PREP_VRAM_ROWS`) ahead of the next render pass.
    std::mutex vram_sync_mutex;
    std::vector<std::pair<u32, u32>> pending_vram_sync;
    std::atomic<u32> pending_vram_sync_count{0};

    /// Lock-free fast check: true when this chunk is still in kRecordingTick, host_prepped is set,
    /// its epochs/ready_set/resolve_snapshot match, and (when `require_vram_synced` is true) its
    /// current `host_prep_seq` has already been DMA-copied to DeviceLocal VRAM.
    [[nodiscard]] static bool TryMatchHostPreppedLockFree(const Chunk& slot, u64 table_epoch,
                                                          u64 invalidation_epoch,
                                                          vk::DescriptorSet ready_set,
                                                          u64 resolve_snapshot = 0,
                                                          bool require_vram_synced = false) noexcept {
        const u32 s1 = slot.host_prep_seq.load(std::memory_order_acquire);
        if ((s1 & 1u) != 0u) {
            return false;
        }
        if (slot.tick.load(std::memory_order_acquire) != kRecordingTick ||
            !slot.host_prepped.load(std::memory_order_acquire)) {
            return false;
        }
        if (require_vram_synced &&
            slot.vram_synced_seq.load(std::memory_order_acquire) != s1) {
            return false;
        }
        const bool omitted = slot.host_inputs_omitted.load(std::memory_order_acquire);
        const bool match = slot.dispatched_table_epoch == table_epoch &&
                           slot.dispatched_invalidation_epoch == invalidation_epoch &&
                           slot.dispatched_ready_set == ready_set &&
                           (omitted || slot.host_resolve_snapshot == resolve_snapshot);
        std::atomic_thread_fence(std::memory_order_acquire);
        const u32 s2 = slot.host_prep_seq.load(std::memory_order_relaxed);
        if (s1 != s2 || slot.tick.load(std::memory_order_acquire) != kRecordingTick ||
            !slot.host_prepped.load(std::memory_order_acquire)) {
            return false;
        }
        if (require_vram_synced &&
            slot.vram_synced_seq.load(std::memory_order_relaxed) != s1) {
            return false;
        }
        return match;
    }

    /// True under `LockFor(chunk)` when a host-prepped chunk has not yet uploaded its latest
    /// `host_prep_seq` to DeviceLocal VRAM.
    [[nodiscard]] static bool NeedsVramSyncLocked(const Chunk& slot) noexcept {
        return slot.host_prepped.load(std::memory_order_relaxed) &&
               slot.vram_synced_seq.load(std::memory_order_relaxed) !=
                   slot.host_prep_seq.load(std::memory_order_relaxed);
    }

    /// Whether a dispatch started now would read a different environment than the one this chunk
    /// was last prepared for. Call under LockFor(chunk).
    [[nodiscard]] static bool NeedsDispatchLocked(const Chunk& slot, u64 table_epoch,
                                                  u64 invalidation_epoch,
                                                  vk::DescriptorSet ready_set,
                                                  u64 resolve_snapshot = 0) noexcept {
        if (slot.host_prepped.load(std::memory_order_relaxed)) {
            if (slot.host_inputs_omitted.load(std::memory_order_relaxed)) {
                return false;
            }
            return slot.dispatched_table_epoch != table_epoch ||
                   slot.dispatched_invalidation_epoch != invalidation_epoch ||
                   slot.dispatched_ready_set != ready_set ||
                   slot.host_resolve_snapshot != resolve_snapshot;
        }
        // Compute rows also embed addresses from the mirror mapping at dispatch.
        if (slot.host_resolve_snapshot != resolve_snapshot) return true;
        return slot.dispatched_tick.load(std::memory_order_relaxed) == 0 ||
               slot.dispatched_table_epoch != table_epoch ||
               slot.dispatched_invalidation_epoch != invalidation_epoch ||
               slot.dispatched_ready_set != ready_set;
    }

    void Initialize() {
        chunks = std::make_unique<Chunk[]>(kPrepNumChunks);
        cursor.store(0, std::memory_order_relaxed);
        completed_tick.store(0, std::memory_order_relaxed);
        std::scoped_lock lock{retire_mutex};
        retire_list.clear();
    }

    void Reset() noexcept {
        chunks.reset();
        cursor.store(0, std::memory_order_relaxed);
        completed_tick.store(0, std::memory_order_relaxed);
        {
            std::scoped_lock lock{retire_mutex};
            retire_list.clear();
        }
        {
            std::scoped_lock lock{predispatch_mutex};
            pending_predispatch.clear();
            pending_predispatch_count.store(0, std::memory_order_release);
        }
        std::scoped_lock lock{vram_sync_mutex};
        pending_vram_sync.clear();
        pending_vram_sync_count.store(0, std::memory_order_release);
    }

    [[nodiscard]] bool Initialized() const noexcept { return chunks != nullptr; }

    /// Claims one chunk holding `count` slots; false when every chunk is live or in flight.
    [[nodiscard]] bool Reserve(u32 count, u32& out_first_slot) noexcept {
        if (!Initialized() || count == 0 || count > kPrepChunkSlots) {
            return false;
        }
        const u32 start = cursor.fetch_add(1, std::memory_order_relaxed);
        const u32 mask = (u32{1} << count) - 1u;
        for (u32 probe = 0; probe < kPrepNumChunks; ++probe) {
            const u32 c = (start + probe) % kPrepNumChunks;
            // Only a free chunk is claimable: RetireUpTo/RetireIf are the only writers of 0, so
            // a lock-free peek rejects everything still live or in flight.
            if (chunks[c].tick.load(std::memory_order_acquire) != 0) {
                continue;
            }
            std::scoped_lock lk{LockFor(c)};
            if (chunks[c].tick.load(std::memory_order_relaxed) != 0) {
                continue; // freed and re-claimed, or retired, since the peek
            }
            // The chunk is idle: no GPU thread may still be looking at the old recording.
            // Clear the dispatch hint and bump the generation BEFORE the new tick becomes
            // visible, so neither a stale hint nor a queued entry of the previous recording can
            // pass for this one.
            chunks[c].dispatched_tick.store(0, std::memory_order_relaxed);
            chunks[c].dispatched_table_epoch = 0;
            chunks[c].dispatched_invalidation_epoch = 0;
            chunks[c].dispatched_ready_set = vk::DescriptorSet{};
            chunks[c].host_prepped.store(false, std::memory_order_relaxed);
            chunks[c].host_inputs_omitted.store(false, std::memory_order_relaxed);
            chunks[c].vram_synced_seq.store(0, std::memory_order_relaxed);
            chunks[c].host_resolve_snapshot = 0;
            chunks[c].gen.fetch_add(1, std::memory_order_release);
            chunks[c].live_mask.store(mask, std::memory_order_release);
            chunks[c].tick.store(kRecordingTick, std::memory_order_release);
            out_first_slot = c * kPrepChunkSlots;
            return true;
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
        // Parked chunks are collected under the chunk lock and appended to the retirement list
        // once the stripe is released: retire_mutex and a chunk lock are never held together.
        std::vector<std::pair<u32, u64>> parked;
        for (u32 pos = first_slot; pos < first_slot + count;) {
            const u32 c = pos / kPrepChunkSlots;
            const u32 off = pos % kPrepChunkSlots;
            const u32 n = std::min(count - (pos - first_slot), kPrepChunkSlots - off);
            const u32 mask = ((u32{1} << n) - 1u) << off;
            {
                std::scoped_lock lk{LockFor(c)};
                const u32 prev = chunks[c].live_mask.fetch_and(~mask, std::memory_order_acq_rel);
                if ((prev & ~mask) == 0u) {
                    // A pre-dispatch may already read this chunk in a submitted wave: freeing it
                    // now would let the ring rewrite the inputs under that dispatch. Park the
                    // chunk on that tick instead; 0 (never dispatched) frees it immediately as
                    // before.
                    const u64 dispatched =
                        chunks[c].dispatched_tick.load(std::memory_order_relaxed);
                    if (chunks[c].tick.load(std::memory_order_relaxed) == kRecordingTick) {
                        chunks[c].tick.store(dispatched, std::memory_order_release);
                        if (dispatched != 0) {
                            parked.emplace_back(c, dispatched);
                        }
                    }
                }
            }
            pos += n;
        }
        if (!parked.empty()) {
            std::scoped_lock lk{retire_mutex};
            retire_list.insert(retire_list.end(), parked.begin(), parked.end());
        }
    }

    /// A span naming these slots was submitted with `tick`; `tick == 0` frees immediately.
    void TrackSubmitted(u32 first_slot, u32 count, u64 tick) noexcept {
        if (!Initialized() || count == 0 || first_slot >= kPrepCapacity) {
            return;
        }
        const u32 clamped = std::min(count, kPrepCapacity - first_slot);
        std::vector<std::pair<u32, u64>> parked;
        for (u32 pos = first_slot; pos < first_slot + clamped;) {
            const u32 c = pos / kPrepChunkSlots;
            const u32 off = pos % kPrepChunkSlots;
            const u32 n = std::min(clamped - (pos - first_slot), kPrepChunkSlots - off);
            {
                std::scoped_lock lk{LockFor(c)};
                // A chunk named by a submitted span is still owned by its recording: only
                // Discard (after the span was refused) or a later Retire may have released it,
                // and neither may race a submission of the same span.
                ASSERT(chunks[c].tick.load(std::memory_order_relaxed) == kRecordingTick);
                // A pre-dispatch wave that read this chunk must finish first, even when the
                // span's own execution submission is earlier.
                const u64 dispatched =
                    chunks[c].dispatched_tick.load(std::memory_order_relaxed);
                const u64 wait_tick = tick != 0 ? std::max(tick, dispatched) : dispatched;
                chunks[c].live_mask.store(0, std::memory_order_relaxed);
                chunks[c].tick.store(wait_tick, std::memory_order_release);
                if (wait_tick != 0) {
                    parked.emplace_back(c, wait_tick);
                }
            }
            pos += n;
        }
        if (!parked.empty()) {
            std::scoped_lock lk{retire_mutex};
            retire_list.insert(retire_list.end(), parked.begin(), parked.end());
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
        std::vector<std::pair<u32, u64>> ready;
        {
            // Take the entries this frontier covers out of the active list under its own lock;
            // only the chunks actually parked are touched, never all 8192.
            std::scoped_lock lk{retire_mutex};
            std::size_t keep = 0;
            for (std::size_t i = 0; i < retire_list.size(); ++i) {
                if (retire_list[i].second <= completed) {
                    ready.push_back(retire_list[i]);
                } else {
                    retire_list[keep++] = retire_list[i];
                }
            }
            retire_list.resize(keep);
        }
        for (const std::pair<u32, u64>& entry : ready) {
            const u32 c = entry.first;
            std::scoped_lock lk{LockFor(c)};
            const u64 t2 = chunks[c].tick.load(std::memory_order_relaxed);
            if (t2 != 0 && t2 != kRecordingTick && t2 <= completed) {
                chunks[c].tick.store(0, std::memory_order_release);
            }
        }
    }

    /// Frees every submitted chunk whose tick the scheduler's timeline already finished.
    template <typename IsFreeFn>
    void RetireIf(IsFreeFn&& is_free) noexcept {
        if (!Initialized()) {
            return;
        }
        std::vector<std::pair<u32, u64>> ready;
        {
            std::scoped_lock lk{retire_mutex};
            std::size_t keep = 0;
            for (std::size_t i = 0; i < retire_list.size(); ++i) {
                if (is_free(retire_list[i].second)) {
                    ready.push_back(retire_list[i]);
                } else {
                    retire_list[keep++] = retire_list[i];
                }
            }
            retire_list.resize(keep);
        }
        for (const std::pair<u32, u64>& entry : ready) {
            const u32 c = entry.first;
            std::scoped_lock lk{LockFor(c)};
            const u64 t2 = chunks[c].tick.load(std::memory_order_relaxed);
            if (t2 != 0 && t2 != kRecordingTick && is_free(t2)) {
                chunks[c].tick.store(0, std::memory_order_release);
            }
        }
    }
};

/// Creates the input/row buffers. False (the feature stays off) on allocation failure.
[[nodiscard]] bool PrepArenaInitialize(const Instance& instance);
void PrepArenaSetBufferCache(VideoCore::BufferCache* buffer_cache) noexcept;
void PrepArenaShutdown() noexcept;
[[nodiscard]] bool PrepArenaAvailable() noexcept;
[[nodiscard]] bool HostPrepEnabled() noexcept;
[[nodiscard]] bool HostPrepV2Enabled() noexcept;
[[nodiscard]] bool HostPrepMultiEnabled() noexcept;
[[nodiscard]] bool DgpuHostPrepVramRowsEnabled(bool is_integrated) noexcept;
[[nodiscard]] bool DgpuHostPrepVramRowsActive() noexcept;
void SyncHostPreppedRows(Scheduler& scheduler,
                         std::span<const SlotChunk> required_chunks = {}) noexcept;
[[nodiscard]] bool TickHadQueuedPreDispatch(u64 tick) noexcept;

/// Multi-producer bump allocation of `count` consecutive slots. False when the ring has no room
/// for the whole chunk (the caller closes its span and keeps recording later).
[[nodiscard]] bool ReserveChunk(u32 count, u32& out_first_slot) noexcept;
[[nodiscard]] bool ReserveMultiRow(u32 input_slot, u32& out_row_id) noexcept;
[[nodiscard]] Shader::AbiV2::ReadyGpuPrepInput* InputPtr(u32 slot) noexcept;
void FlushInputs(u32 first_slot, u32 count) noexcept;
/// BB_GAME_VK_DIRECT_HOST_PREP: direct access to host-cached ReadyGpuDrawRow (or verify reference
/// row when BB_V2_GPU_FLAT_PREP=verify). Null when HostPrepEnabled() is false or unavailable.
[[nodiscard]] Shader::AbiV2::ReadyGpuDrawRow* RowPtr(u32 slot) noexcept;
[[nodiscard]] Shader::AbiV2::ReadyGpuDrawRow* VerifyRowPtr(u32 slot) noexcept;
[[nodiscard]] u64 VerifyRowsBaseBda() noexcept;
void FlushRows(u32 first_slot, u32 count) noexcept;
void FlushVerifyRows(u32 first_slot, u32 count) noexcept;
/// BB_GAME_VK_DIRECT_HOST_PREP_MULTI: direct access to host-cached ReadyGpuMultiDrawRow (or
/// verify reference row when BB_V2_GPU_FLAT_PREP=verify). Null when HostPrepMultiEnabled() is false.
[[nodiscard]] Shader::AbiV2::ReadyGpuMultiDrawRow* MultiRowPtr(u32 row_id) noexcept;
[[nodiscard]] Shader::AbiV2::ReadyGpuMultiDrawRow* MultiVerifyRowPtr(u32 row_id) noexcept;
[[nodiscard]] u64 MultiVerifyRowsBaseBda() noexcept;
void FlushMultiRows(u32 first_slot, u32 count) noexcept;
void FlushMultiVerifyRows(u32 first_slot, u32 count) noexcept;
void MarkChunkHostPrepped(u32 first_slot, u64 table_epoch, u64 invalidation_epoch,
                          vk::DescriptorSet ready_set, u64 resolve_snapshot,
                          bool inputs_omitted = false) noexcept;
struct HostPrepStats {
    u64 chunks_marked = 0;
    u64 chunks_skipped = 0;
    u64 stale_table_epoch = 0;
    u64 stale_inv_epoch = 0;
    u64 stale_ready_set = 0;
    u64 stale_snapshot = 0;
    u64 not_host_prepped = 0;
};
HostPrepStats TakeHostPrepStats() noexcept;
/// GPU thread: writes a dynamic draw's object motion parameter into its prep input record,
/// flushes it, and clears the owning chunk's pre-dispatch mark so PreDispatchReadyChunks runs it.
void WriteInputMotionParam(u32 slot, u32 motion_param) noexcept;
/// GPU thread: writes a CE-override BDA into a draw's prep input record, flushes it, and clears
/// the owning chunk's pre-dispatch mark so PreDispatchReadyChunks runs it.
void WriteInputCeOverride(u32 slot, u64 ce_override_bda) noexcept;
inline constexpr u32 kInputMultistageFlag = Shader::AbiV2::ReadyGpuPrepInputMultistage;

[[nodiscard]] u64 RowsBaseBda() noexcept;
[[nodiscard]] u64 MultiRowsBaseBda() noexcept;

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

/// Pure dirty-state tracker for Transfer -> Compute synchronization before prep-dispatch.
struct PrepTransferTracker {
    std::atomic<bool> dirty{false};

    void Note() noexcept {
        dirty.store(true, std::memory_order_release);
    }

    void Clear() noexcept {
        dirty.store(false, std::memory_order_release);
    }

    [[nodiscard]] bool IsDirty() const noexcept {
        return dirty.load(std::memory_order_acquire);
    }

    /// Returns whether a Transfer -> Compute barrier is needed and clears the dirty flag.
    [[nodiscard]] bool Consume(bool narrow_enabled) noexcept {
        if (!narrow_enabled) {
            return true;
        }
        return dirty.exchange(false, std::memory_order_acq_rel);
    }
};

/// Builds the memory barrier emitted before a prep-dispatch (DispatchChunks / DispatchSlotListVk).
[[nodiscard]] inline vk::MemoryBarrier2 MakePrepBeforeBarrier(bool need_transfer) noexcept {
    vk::PipelineStageFlags2 src_stage =
        vk::PipelineStageFlagBits2::eHost | vk::PipelineStageFlagBits2::eComputeShader;
    vk::AccessFlags2 src_access =
        vk::AccessFlagBits2::eHostWrite | vk::AccessFlagBits2::eShaderStorageWrite;
    if (need_transfer) {
        src_stage |= vk::PipelineStageFlagBits2::eTransfer;
        src_access |= vk::AccessFlagBits2::eTransferWrite;
    }
    vk::MemoryBarrier2 barrier{};
    barrier.srcStageMask = src_stage;
    barrier.srcAccessMask = src_access;
    barrier.dstStageMask = vk::PipelineStageFlagBits2::eComputeShader;
    barrier.dstAccessMask =
        vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite;
    return barrier;
}

[[nodiscard]] bool PrepBarrierNarrowEnabled() noexcept;
[[nodiscard]] bool PreDispatchLookaheadEnabled() noexcept;
void NotePrepTransferDirty() noexcept;
void ClearPrepTransferDirty() noexcept;
[[nodiscard]] bool PrepTransferDirty() noexcept;
[[nodiscard]] bool ConsumePrepTransferDirty() noexcept;

/// GPU thread, before the graphics pass opens: uploads each chunk's input records into the
/// device rows with the shared compute pipeline, in `chunks` order, then emits one compute ->
/// vertex|fragment shader-write/read barrier.
void DispatchChunks(vk::CommandBuffer cmd, vk::DescriptorSet ready_set,
                    std::span<const SlotChunk> chunks, u64 rows_bda = 0,
                    bool need_transfer_barrier = true) noexcept;

/// Whether a pre-dispatch wave is packed into one slot-list dispatch
/// (BB_GAME_VK_DIRECT_PREDISPATCH_COMPACT; on unless set to 0).
[[nodiscard]] bool PreDispatchCompactEnabled() noexcept;

/// Game thread, after its span's inputs were flushed: the GPU thread may dispatch these chunks
/// ahead of the next render pass instead of inside the batch flush.
void EnqueuePreDispatch(std::span<const SlotChunk> chunks, u64 table_epoch,
                        u64 invalidation_epoch, vk::DescriptorSet ready_set) noexcept;

/// GPU thread: whether every chunk of `chunks` was already dispatched with this pass environment
/// (their rows are ready for a secondary executed inside the still-open pass). Empty is true.
[[nodiscard]] bool AreChunksPreDispatched(std::span<const SlotChunk> chunks, u64 table_epoch,
                                          u64 invalidation_epoch, vk::DescriptorSet ready_set) noexcept;

/// GPU thread: patches the sealed chunks' input records with the live table epoch/masks (the
/// compute lookup compares a table entry's epoch) and flushes the host-visible records. A D1
/// batch dispatches from the flush path without PreDispatchReadyChunks, so it calls this too.
void RefreshInputEnv(std::span<const SlotChunk> chunks) noexcept;

/// GPU thread, with no render pass open: drains the queued and required chunks, drops entries a
/// recycled chunk invalidated, coalesces what remains and records one compute dispatch run.
/// `required_chunks` are the batch's own chunks: a chunk already dispatched by an earlier wave
/// is not dispatched twice.
[[nodiscard]] PreDispatchResult PreDispatchReadyChunks(Scheduler& scheduler,
                                                       vk::DescriptorSet ready_set,
                                                       u64 table_epoch, u64 invalidation_epoch,
                                                       std::span<const SlotChunk> required_chunks = {}) noexcept;

} // namespace GameVkDirect
} // namespace Vulkan
