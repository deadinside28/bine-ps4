// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_V2_READY: which guest bytes the Ready draws still queued on the GPU will read, for the CPU
// fallbacks of ordered command writes (DMA fill/copy, WRITE_DATA, the GPU clock copy). A Ready
// shader reads its SRT roots and raw V# buffers through the GPU page table when it runs, so a CPU
// store made in stream order must not land before those reads. Instead of finishing the GPU on
// every such store, the recording thread logs each Ready draw (tick, pipeline, user data) and the
// writer resolves the logged draws' read ranges lazily, only for draws the GPU has not run yet,
// and waits for the newest tick whose ranges overlap the store.
#pragma once

#include <array>
#include <span>
#include <vector>

#include "common/types.h"

namespace Vulkan {
class Pipeline;
class Scheduler;
namespace GameVkDirect {
struct ReadyDrawReads;
}
}

namespace Vulkan::V2ReadyReads {

/// BB_V2_READY_WRITE_WAIT: true (default) waits only for overlapping Ready draws; =0 finishes the
/// GPU before every CPU command write while Ready is active (the coarse rule of eb04e8c).
[[nodiscard]] bool RangesWanted();

/// BB_READY_WAIT_PIPE (on by default, =0 disables): a trap write that finds the draw pipe busy
/// (a draw committed but not recorded yet, so the read table cannot show whether it reads the
/// range) asks for an ordered flush task, waits for it, and looks again, instead of lifting the
/// trap and letting the store land under that draw.
[[nodiscard]] bool PipeWaitWanted();

/// BB_V2_READY_TRAP_TABLES diagnostic: a trap write found the draw pipe busy while it looked for
/// queued reads (`tick_zero`: none at all; otherwise the newest read over the range had already
/// finished, so a later unrecorded draw may still read it); `flushed` says BB_READY_WAIT_PIPE
/// asked for the ordered flush task first.
void NotePipeBusy(bool tick_zero, bool flushed);

/// Recording thread, after a Ready draw's pushes: `tick` is the submission that carries it.
/// `include_vertex_inputs` tracks fetch-shader vertex buffers even when the pipeline is not
/// vertex-pulled (D1 hardware vertex fetch binds guest memory in-place without BufferCache).
[[nodiscard]] bool NoteBatchEnabled() noexcept;

void NoteDraw(const Pipeline& pipeline, const std::array<u32, 16>& vs_ud,
              const std::array<u32, 16>& ps_ud, u64 tick, bool include_vertex_inputs = false,
              const std::array<u16, 5>& ce_redirected_mask = {});

/// Wave 6 Task 3: high sentinel bit in ce_redirected_mask[4] (SGPR root pairs occupy 0..14 only)
/// marking a draw whose ReadyGpuDrawRow was emitted directly on the host without GPU table reads.
inline constexpr u16 kDirectReadyReadSentinelBit = 0x8000u;

inline constexpr void MarkDirectReadyDrawMask(std::array<u16, 5>& mask) noexcept {
    mask[4] |= kDirectReadyReadSentinelBit;
}

[[nodiscard]] inline constexpr bool IsDirectReadyDrawMask(
    const std::array<u16, 5>& mask) noexcept {
    return (mask[4] & kDirectReadyReadSentinelBit) != 0u;
}

/// Batched insertion for D1 span flushes under a single `note_mutex` lock.
void NoteDrawsBatch(std::span<const GameVkDirect::ReadyDrawReads> draws, u64 tick,
                    bool include_vertex_inputs = true);

/// BB_V2_READ_TICK_SPAN_DEDUP (default: 1 when BB_V2_DIRECT_BINDLESS_FAST=1, =0 rollback):
/// deduplicates 64 KiB read chunk IDs per span during worker recording so submit-time
/// chunk_read_tick updates run in one O(U) batch without per-draw descriptor re-walks.
[[nodiscard]] bool ReadTickSpanDedupEnabled() noexcept;
void SetReadTickSpanDedupForTest(int mode_override) noexcept;

struct SpanFineReadRange {
    VAddr addr = 0;
    u64 size = 0;
};

struct SpanDedupReadSummary {
    std::vector<u32> unique_chunks{};
    std::vector<SpanFineReadRange> unique_fine_ranges{};
    u32 total_draws = 0;
    u32 vsharp_draws = 0;
    bool has_unknown = false;
    bool active = false;

    void Clear() noexcept {
        unique_chunks.clear();
        unique_fine_ranges.clear();
        total_draws = 0;
        vsharp_draws = 0;
        has_unknown = false;
        active = false;
    }
};

/// Fixed-size compact open-addressing 64 KiB chunk deduplicator (0 heap allocations, 0 TLS;
/// O(1) Reset() via generation++). Owned by heap-backed GameThreadCtx::Build or test stack.
struct SpanChunkDedupSet {
    static constexpr u32 kChunkSlots = 2048u; // power of two
    static constexpr u32 kFineSlots = 256u;  // power of two

    std::array<u32, kChunkSlots> chunk_keys{};
    std::array<u32, kChunkSlots> chunk_gens{};
    std::array<VAddr, kFineSlots> fine_addrs{};
    std::array<u64, kFineSlots> fine_sizes{};
    std::array<u32, kFineSlots> fine_gens{};
    u32 cur_gen = 1u;

    void Reset() noexcept {
        ++cur_gen;
        if (cur_gen == 0u) [[unlikely]] {
            chunk_gens.fill(0u);
            fine_gens.fill(0u);
            cur_gen = 1u;
        }
    }

    [[nodiscard]] bool TryInsertChunk(u32 chunk_id, bool& out_overflow) noexcept {
        out_overflow = false;
        const u32 mask = kChunkSlots - 1u;
        u32 idx = ((chunk_id * 0x9E3779B1u) ^ (chunk_id >> 11)) & mask;
        for (u32 probe = 0u; probe < kChunkSlots; ++probe) {
            if (chunk_gens[idx] != cur_gen) {
                chunk_gens[idx] = cur_gen;
                chunk_keys[idx] = chunk_id;
                return true;
            }
            if (chunk_keys[idx] == chunk_id) {
                return false;
            }
            idx = (idx + 1u) & mask;
        }
        out_overflow = true;
        return false;
    }

    [[nodiscard]] bool TryInsertFineRange(VAddr addr, u64 size) noexcept {
        const u32 mask = kFineSlots - 1u;
        const u64 h = (addr >> 4) ^ (addr >> 16) ^ (size * 0x9E3779B97F4A7C15ull);
        u32 idx = static_cast<u32>((h ^ (h >> 32)) & mask);
        for (u32 probe = 0u; probe < 8u; ++probe) {
            if (fine_gens[idx] != cur_gen) {
                fine_gens[idx] = cur_gen;
                fine_addrs[idx] = addr;
                fine_sizes[idx] = size;
                return true;
            }
            if (fine_addrs[idx] == addr && fine_sizes[idx] == size) {
                return false;
            }
            idx = (idx + 1u) & mask;
        }
        return true;
    }
};

void CollectRangeChunksIntoSpan(SpanChunkDedupSet& dedup, SpanDedupReadSummary& summary,
                                VAddr address, u64 bytes, bool is_sharp = false) noexcept;

#ifndef BINE_TASK1_STANDALONE_TEST
void CollectDrawChunksIntoSpan(SpanChunkDedupSet& dedup, SpanDedupReadSummary& summary,
                               const Pipeline& pipeline, const std::array<u32, 16>& vs_ud,
                               const std::array<u32, 16>& ps_ud, bool include_vertex_inputs,
                               const std::array<u16, 5>& ce_redirected_mask = {});
#endif

void NoteSpanDedupedChunks(const SpanDedupReadSummary& summary, u64 tick) noexcept;
[[nodiscard]] bool SpanDedupOverlapsRange(const SpanDedupReadSummary& summary, VAddr dst,
                                          u64 num_bytes) noexcept;

void ResetChunkTickStatsForTest() noexcept;
[[nodiscard]] u64 GetChunkTickAtomicUpdatesForTest() noexcept;

/// Returns true if a draw with these inputs may read [address, address + size) in-place (or if
/// any of its reads cannot be bounded). Does not touch the ring or acquire its lock.
[[nodiscard]] bool EntryOverlapsRange(const Pipeline& pipeline, const std::array<u32, 16>& vs_ud,
                                      const std::array<u32, 16>& ps_ud, bool include_vertex_inputs,
                                      const std::array<u16, 5>& ce_redirected_mask, VAddr address,
                                      u64 size);

/// Writer side (stage B, or stage A with the draw pipe drained): the newest tick of a Ready draw
/// the GPU has not run yet whose reads may overlap [address, address + size); 0 when none. A
/// draw whose ranges cannot be resolved counts as overlapping everything.
[[nodiscard]] u64 NewestOver(Scheduler& scheduler, VAddr address, u64 size);

/// BB_V2_READY_WRITE_WAIT_TEST=<addr>|<size> (diagnostic, 0 when unset): the same lookup over
/// that extra guest range, so a scene whose command writes miss every Ready read can still run
/// the wait branch; `0|0` takes the newest queued Ready draw whatever it reads.
[[nodiscard]] u64 TestTick(Scheduler& scheduler);

/// A CPU store that reached WaitForReadyReadsOf on a pass worker (it must be deferred instead,
/// as the command tasks do): counted, never waited, the worker's segment stays open.
void NoteWorkerStore(VAddr address, u64 size);

/// Statistics for the frame line.
void NoteWait(u64 cycles);
void PrintSummary();

/// BB_V2_READY_CHUNK_TICKS (default 1): flat 64 KiB chunk read ticks + lock-free KnownGpuTick check.
[[nodiscard]] bool ChunkTicksEnabled() noexcept;
void SetChunkTicksEnabledForTest(int mode_override) noexcept;

namespace TestApi {
void ResetForTest() noexcept;
void NoteReadRange(VAddr address, u64 size, u64 tick) noexcept;
[[nodiscard]] bool NoteVSharpWords(const std::array<u32, 4>& words, u64 tick) noexcept;
[[nodiscard]] u64 NewestOverMock(u64 known_done, u64 (*refresh_fn)(void*) noexcept,
                                 void* refresh_ctx, VAddr address, u64 size,
                                 bool (*any_ready_backed_fn)(VAddr, u64) noexcept = nullptr) noexcept;
[[nodiscard]] u64 UnboundedLargeCount() noexcept;
[[nodiscard]] u64 UnknownTickValue() noexcept;
#if !defined(BINE_TASK1_STANDALONE_TEST) || defined(BINE_DIRECT_BINDLESS_STANDALONE_TEST)
void NoteReadRangeDirectAware(VAddr address, u64 size, u64 tick,
                              const std::array<u16, 5>& ce_redirected_mask) noexcept;
#endif
} // namespace TestApi

} // namespace Vulkan::V2ReadyReads
