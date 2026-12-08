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

/// BB_V2_SPAN_DEDUP_BOUNDED (default 0, opt-in =1): bounds open-addressing probes in
/// SpanChunkDedupSet to kMaxProbe=16 with a 4-entry register MRU chunk cache, conservative
/// overflow append without setting has_unknown, per-span identical-draw range-walk elision, and
/// single per-batch host-write barrier flush.
[[nodiscard]] bool SpanDedupBoundedEnabled() noexcept;
void SetSpanDedupBoundedForTest(int mode_override) noexcept;

struct SpanFineReadRange {
    VAddr addr = 0;
    u64 size = 0;
};

struct SpanChunkRange {
    u32 first = 0;
    u32 last = 0; // inclusive
};

struct SpanDedupReadSummary {
    std::vector<u32> unique_chunks{};
    std::vector<SpanChunkRange> unique_chunk_ranges{};
    std::vector<SpanFineReadRange> unique_fine_ranges{};
    u32 total_draws = 0;
    u32 vsharp_draws = 0;
    bool has_unknown = false;
    bool active = false;
    u8 unknown_reason = 0xFFu; // Unbounded enum index (0=Stage,1=Root,2=Const,3=Resolve,4=Large,5=VP)

    void Clear() noexcept {
        unique_chunks.clear();
        unique_chunk_ranges.clear();
        unique_fine_ranges.clear();
        total_draws = 0;
        vsharp_draws = 0;
        has_unknown = false;
        active = false;
        unknown_reason = 0xFFu;
    }
};

/// Fixed-size compact open-addressing 64 KiB chunk deduplicator (0 heap allocations, 0 TLS;
/// O(1) Reset() via generation++). Owned by heap-backed GameThreadCtx::Build or test stack.
struct SpanChunkDedupSet {
    static constexpr u32 kChunkSlots = 2048u; // power of two
    static constexpr u32 kFineSlots = 256u;   // power of two
    static constexpr u32 kMaxProbe = 16u;     // bounded open-addressing probe window
    static constexpr u32 kMruSize = 4u;       // register-resident MRU chunk cache
    static constexpr u32 kOverflowDedupSize = 4u;

    std::array<u32, kChunkSlots> chunk_keys{};
    std::array<u32, kChunkSlots> chunk_gens{};
    std::array<VAddr, kFineSlots> fine_addrs{};
    std::array<u64, kFineSlots> fine_sizes{};
    std::array<u32, kFineSlots> fine_gens{};
    u32 cur_gen = 1u;

    // 4-slot MRU chunk cache + 4-slot overflow local dedup (BB_V2_SPAN_DEDUP_BOUNDED=1):
    std::array<u32, kMruSize> mru_chunks{};
    u8 mru_count = 0u;
    u8 mru_hand = 0u;
    std::array<u32, kOverflowDedupSize> overflow_chunks{};
    u8 overflow_count = 0u;
    u8 overflow_hand = 0u;

    // 2-slot MRU fine-range cache:
    std::array<VAddr, 2> mru_fine_addrs{};
    std::array<u64, 2> mru_fine_sizes{};
    u8 mru_fine_count = 0u;
    u8 mru_fine_hand = 0u;

    // 8-slot MRU multi-chunk range cache (avoids expanding multi-MiB V#/VB into 1000+ probes):
    static constexpr u32 kRangeMruSize = 8u;
    std::array<u32, kRangeMruSize> mru_range_first{};
    std::array<u32, kRangeMruSize> mru_range_last{};
    u8 mru_range_count = 0u;
    u8 mru_range_hand = 0u;

    // Telemetry / unit-test verification counters (reset per span in Reset()):
    u32 mru_hits = 0u;
    u32 max_probes_used = 0u;
    u64 total_probes = 0ull;
    u32 bounded_overflows = 0u;
    u32 skipped_draw_walks = 0u;

    // Per-span consecutive identical-draw memo (`BB_V2_SPAN_DEDUP_BOUNDED=1`):
    bool last_draw_valid = false;
    bool last_draw_inc_vi = false;
    bool last_draw_sharp = false;
    bool last_draw_srt_epoch_valid = false;
    const Pipeline* last_draw_pipeline = nullptr;
    u64 last_draw_cpu_epoch = 0ull;
    u64 last_draw_srt_epoch_sum = 0ull;
    std::array<u32, 16> last_draw_vs_ud{};
    std::array<u32, 16> last_draw_ps_ud{};
    std::array<u16, 5> last_draw_ce_mask{};

    void Reset() noexcept {
        ++cur_gen;
        if (cur_gen == 0u) [[unlikely]] {
            chunk_gens.fill(0u);
            fine_gens.fill(0u);
            cur_gen = 1u;
        }
        mru_count = 0u;
        mru_hand = 0u;
        overflow_count = 0u;
        overflow_hand = 0u;
        mru_fine_count = 0u;
        mru_fine_hand = 0u;
        mru_range_count = 0u;
        mru_range_hand = 0u;
        mru_hits = 0u;
        max_probes_used = 0u;
        total_probes = 0ull;
        bounded_overflows = 0u;
        skipped_draw_walks = 0u;
        last_draw_valid = false;
        last_draw_pipeline = nullptr;
    }

    void PushMruChunk(u32 chunk_id) noexcept {
        if (mru_count < kMruSize) {
            mru_chunks[mru_count++] = chunk_id;
        } else {
            mru_chunks[mru_hand & (kMruSize - 1u)] = chunk_id;
            mru_hand = static_cast<u8>((mru_hand + 1u) & (kMruSize - 1u));
        }
    }

    [[nodiscard]] bool TryInsertChunk(u32 chunk_id, bool& out_overflow,
                                      bool bounded_mode = false) noexcept {
        out_overflow = false;
        const u32 mask = kChunkSlots - 1u;
        if (!bounded_mode) {
            u32 idx = ((chunk_id * 0x9E3779B1u) ^ (chunk_id >> 11)) & mask;
            for (u32 probe = 0u; probe < kChunkSlots; ++probe) {
                ++total_probes;
                if (probe + 1u > max_probes_used) {
                    max_probes_used = probe + 1u;
                }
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

        // 1. Register-friendly 4-entry MRU check before hashing or touching the 2048-slot table.
        for (u8 m = 0u; m < mru_count; ++m) {
            if (mru_chunks[m] == chunk_id) {
                ++mru_hits;
                return false;
            }
        }

        // 2. Bounded triangular/quadratic open-addressing probe (`<= kMaxProbe`).
        u32 idx = ((chunk_id * 0x9E3779B1u) ^ (chunk_id >> 16) ^ (chunk_id >> 7)) & mask;
        u32 probes_this_call = 0u;
        for (u32 probe = 0u; probe < kMaxProbe; ++probe) {
            ++probes_this_call;
            if (chunk_gens[idx] != cur_gen) {
                chunk_gens[idx] = cur_gen;
                chunk_keys[idx] = chunk_id;
                total_probes += probes_this_call;
                if (probes_this_call > max_probes_used) {
                    max_probes_used = probes_this_call;
                }
                PushMruChunk(chunk_id);
                return true;
            }
            if (chunk_keys[idx] == chunk_id) {
                total_probes += probes_this_call;
                if (probes_this_call > max_probes_used) {
                    max_probes_used = probes_this_call;
                }
                PushMruChunk(chunk_id);
                return false;
            }
            idx = (idx + probe + 1u) & mask;
        }
        total_probes += probes_this_call;
        if (probes_this_call > max_probes_used) {
            max_probes_used = probes_this_call;
        }

        // 3. Probe window exhausted: check small local overflow ring, else conservatively append
        //    `chunk_id` WITHOUT setting `has_unknown = true` or dropping any range.
        for (u8 k = 0u; k < overflow_count; ++k) {
            if (overflow_chunks[k] == chunk_id) {
                PushMruChunk(chunk_id);
                return false;
            }
        }
        if (overflow_count < kOverflowDedupSize) {
            overflow_chunks[overflow_count++] = chunk_id;
        } else {
            overflow_chunks[overflow_hand & (kOverflowDedupSize - 1u)] = chunk_id;
            overflow_hand = static_cast<u8>((overflow_hand + 1u) & (kOverflowDedupSize - 1u));
        }
        PushMruChunk(chunk_id);
        ++bounded_overflows;
        out_overflow = true;
        return false;
    }

    [[nodiscard]] bool TryInsertChunkRange(u32 first, u32 last) noexcept {
        for (u8 i = 0u; i < mru_range_count; ++i) {
            if (mru_range_first[i] <= first && last <= mru_range_last[i]) {
                return false;
            }
        }
        if (mru_range_count < kRangeMruSize) {
            mru_range_first[mru_range_count] = first;
            mru_range_last[mru_range_count] = last;
            ++mru_range_count;
        } else {
            const u8 slot = mru_range_hand & (kRangeMruSize - 1u);
            mru_range_first[slot] = first;
            mru_range_last[slot] = last;
            mru_range_hand = static_cast<u8>((mru_range_hand + 1u) & (kRangeMruSize - 1u));
        }
        return true;
    }

    /// Ultra-fast inline single-chunk dedup (no probe telemetry) for FlatChunkSink.
    [[nodiscard]] bool TryInsertChunkFast(u32 chunk_id) noexcept {
        for (u8 m = 0u; m < mru_count; ++m) {
            if (mru_chunks[m] == chunk_id) {
                return false;
            }
        }
        const u32 mask = kChunkSlots - 1u;
        u32 idx = ((chunk_id * 0x9E3779B1u) ^ (chunk_id >> 16) ^ (chunk_id >> 7)) & mask;
        for (u32 probe = 0u; probe < 8u; ++probe) {
            if (chunk_gens[idx] != cur_gen) {
                chunk_gens[idx] = cur_gen;
                chunk_keys[idx] = chunk_id;
                PushMruChunk(chunk_id);
                return true;
            }
            if (chunk_keys[idx] == chunk_id) {
                PushMruChunk(chunk_id);
                return false;
            }
            idx = (idx + probe + 1u) & mask;
        }
        PushMruChunk(chunk_id);
        return true; // conservatively emit on rare 8-probe collision
    }

    [[nodiscard]] bool TryInsertFineRange(VAddr addr, u64 size,
                                          bool bounded_mode = false) noexcept {
        if (bounded_mode) {
            for (u8 m = 0u; m < mru_fine_count; ++m) {
                if (mru_fine_addrs[m] == addr && mru_fine_sizes[m] == size) {
                    return false;
                }
            }
        }
        const u32 mask = kFineSlots - 1u;
        const u64 h = (addr >> 4) ^ (addr >> 16) ^ (size * 0x9E3779B97F4A7C15ull);
        u32 idx = static_cast<u32>((h ^ (h >> 32)) & mask);
        for (u32 probe = 0u; probe < 8u; ++probe) {
            if (fine_gens[idx] != cur_gen) {
                fine_gens[idx] = cur_gen;
                fine_addrs[idx] = addr;
                fine_sizes[idx] = size;
                if (bounded_mode) {
                    if (mru_fine_count < 2u) {
                        mru_fine_addrs[mru_fine_count] = addr;
                        mru_fine_sizes[mru_fine_count] = size;
                        ++mru_fine_count;
                    } else {
                        mru_fine_addrs[mru_fine_hand & 1u] = addr;
                        mru_fine_sizes[mru_fine_hand & 1u] = size;
                        mru_fine_hand ^= 1u;
                    }
                }
                return true;
            }
            if (fine_addrs[idx] == addr && fine_sizes[idx] == size) {
                if (bounded_mode) {
                    if (mru_fine_count < 2u) {
                        mru_fine_addrs[mru_fine_count] = addr;
                        mru_fine_sizes[mru_fine_count] = size;
                        ++mru_fine_count;
                    } else {
                        mru_fine_addrs[mru_fine_hand & 1u] = addr;
                        mru_fine_sizes[mru_fine_hand & 1u] = size;
                        mru_fine_hand ^= 1u;
                    }
                }
                return false;
            }
            idx = (idx + 1u) & mask;
        }
        return true;
    }
};

void RecordLargeOrUnknownIntoSpan(SpanChunkDedupSet& dedup, SpanDedupReadSummary& summary,
                                  VAddr address, u64 bytes) noexcept;

struct FlatChunkSink {
    static constexpr u64 kMaxRangeBytes = u64{4} << 30;
    static constexpr u64 kChunkLimit = u64{1} << 40;
    static constexpr u32 kChunkShift = 16u;

    SpanChunkDedupSet* dedup = nullptr;
    SpanDedupReadSummary* summary = nullptr;
    bool want_fine = false;
    bool saw_vsharp = false;
    u32 last_chunk = ~0u;

    void MarkUnknown(u8 reason = 0xFFu) noexcept {
        if (summary != nullptr) {
            if (!summary->has_unknown && reason != 0xFFu) {
                summary->unknown_reason = reason;
            }
            summary->has_unknown = true;
        }
    }

    void Record(VAddr address, u64 bytes, bool is_sharp = false) noexcept {
        if (bytes == 0u || address == 0u || summary == nullptr || dedup == nullptr) {
            return;
        }
        if (is_sharp) {
            saw_vsharp = true;
        }
        if (bytes > kMaxRangeBytes || address >= kChunkLimit || bytes > kChunkLimit - address) [[unlikely]] {
            RecordLargeOrUnknownIntoSpan(*dedup, *summary, address, bytes);
            return;
        }
        const u64 c0 = address >> kChunkShift;
        const u64 c1 = (address + bytes - 1ull) >> kChunkShift;
        if (!want_fine && c0 == c1) [[likely]] {
            const u32 c = static_cast<u32>(c0);
            if (c == last_chunk) [[likely]] {
                return;
            }
            last_chunk = c;
            if (dedup->TryInsertChunkFast(c)) {
                summary->unique_chunks.push_back(c);
            }
            return;
        }
        if (want_fine) [[unlikely]] {
            if (dedup->TryInsertFineRange(address, bytes, true)) {
                summary->unique_fine_ranges.push_back(SpanFineReadRange{address, bytes});
            }
        }
        if (c0 == c1) [[likely]] {
            const u32 c = static_cast<u32>(c0);
            last_chunk = c;
            if (dedup->TryInsertChunkFast(c)) {
                summary->unique_chunks.push_back(c);
            }
            return;
        }
        if (c1 - c0 >= 4ull) {
            if (dedup->TryInsertChunkRange(static_cast<u32>(c0), static_cast<u32>(c1))) {
                summary->unique_chunk_ranges.push_back(
                    SpanChunkRange{static_cast<u32>(c0), static_cast<u32>(c1)});
            }
            return;
        }
        for (u64 c = c0; c <= c1; ++c) {
            if (dedup->TryInsertChunkFast(static_cast<u32>(c))) {
                summary->unique_chunks.push_back(static_cast<u32>(c));
            }
        }
    }
};

[[nodiscard]] bool WantFineRingNow() noexcept;
[[nodiscard]] bool FlatRowChunksEnabled() noexcept;

void CollectRangeChunksIntoSpan(SpanChunkDedupSet& dedup, SpanDedupReadSummary& summary,
                                VAddr address, u64 bytes, bool is_sharp = false) noexcept;

#ifndef BINE_TASK1_STANDALONE_TEST
void CollectDrawChunksIntoSpan(SpanChunkDedupSet& dedup, SpanDedupReadSummary& summary,
                               const Pipeline& pipeline, const std::array<u32, 16>& vs_ud,
                               const std::array<u32, 16>& ps_ud, bool include_vertex_inputs,
                               const std::array<u16, 5>& ce_redirected_mask = {});
#endif

void NoteSpanDedupedChunks(const SpanDedupReadSummary& summary, u64 tick,
                           bool flush_host_barrier = true) noexcept;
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
