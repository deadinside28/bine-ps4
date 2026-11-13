// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "gnm_lib/bbport_gnm_consts.h"
#include "gnm_lib/bbport_gnm_consts_internal.h"

#include "gnm_lib/bbport_gnm_lib.h"
#include "layer/bblayer_gpu_memory.h"
#include "memory/chunk_epoch.h"
#include "shim/bb_env.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>
#include <sys/mman.h>

namespace BbGnmConsts {

namespace Detail {
std::atomic<std::uint64_t> g_hook_notes{0};
std::atomic<std::uint64_t> g_hook_origins[4]{};
std::atomic<std::uint64_t> g_hook_arena_direct{0};
std::atomic<std::uint64_t> g_inline_arena_direct{0};
std::atomic<std::uint64_t> g_trapped_direct{0};
std::atomic<std::uint64_t> g_warmup_copy{0};
std::atomic<std::uint64_t> g_wrap_hazard_copy{0};
std::atomic<std::uint64_t> g_subeop_recovered{0};
std::atomic<std::uint64_t> g_sub_eop_copy{0};
std::atomic<std::uint64_t> g_unaligned_copy{0};
std::atomic<std::uint64_t> g_no_source_copy{0};
std::atomic<std::uint64_t> g_other_copy{0};
std::atomic<std::uint64_t> g_gpu_hazard_copy{0};
std::atomic<std::uint64_t> g_chunk_cache_hits{0};
std::atomic<std::uint64_t> g_chunk_cache_misses{0};
std::atomic<std::uint64_t> g_wraps_detected{0};
std::atomic<std::uint64_t> g_hot_wraps_detected{0};
} // namespace Detail

namespace {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

constexpr u64 kAddrLimit = u64{1} << 40;
constexpr u32 kSlabShift = 14;  // 16 KiB constant-ring tracking slabs (== STREAM_THRESHOLD)
constexpr u32 kChunkShift = 16; // 64 KiB layer memory chunks
constexpr u64 kSlabSlots = kAddrLimit >> kSlabShift;
constexpr u64 kChunkSlots = kAddrLimit >> kChunkShift;
constexpr u32 kSlabMask = (1u << kSlabShift) - 1u;
constexpr u32 kChunkMask = (1u << kChunkShift) - 1u;
constexpr u32 kMaxConstBytes = 16384u;

constexpr u8 kGuestVisited = 1u << 0;
constexpr u8 kGuestRingConfirmed = 1u << 1;

constexpr u8 kStageVisited = 1u << 0;
constexpr u8 kStageRingConfirmed = 1u << 1;
constexpr u8 kStageEopProven = 1u << 2;
constexpr u8 kStageSubEop = 1u << 3;
constexpr u8 kHotWrapShift = 4;
constexpr u8 kHotWrapMask = 3u << kHotWrapShift;

struct alignas(32) SlabRing {
    // Guest-thread cursor (updated by 4.4 ns BbGnmLib hooks):
    //   [0..15] cur_off, [16..31] max_end, [32..55] cballoc_lap (u24), [56..63] flags | steps_2b.
    std::atomic<u64> guest{0};
    // Stage-A consumption cursor:
    //   [0..15] cur_off, [16..31] lap_max_end, [32..47] wrap_tail, [48..55] steps, [56..63] flags.
    std::atomic<u64> stage{0};
    std::atomic<u32> stage_lap{0};
    std::atomic<u32> last_read_tick{0};
    std::atomic<u32> wrap_gpu_tick{0};
    // [0..15] head-slab hot-wrap candidate lo, [16] candidate active, [17..31] cballoc_off4+1.
    std::atomic<u32> wrap_aux{0};
};
static_assert(sizeof(SlabRing) == 32);

struct alignas(16) ChunkReadPackets {
    std::atomic<u64> stage_a_pkt{0};
    std::atomic<u64> stage_b_pkt{0};
};
static_assert(sizeof(ChunkReadPackets) == 16);

// Lock-free O(1) 64-KiB chunk -> BbLayer::MemorySource seqlock cache (zero TLS).
constexpr u32 kSourceCacheSlots = 8192;
constexpr u32 kSourceCacheMask = kSourceCacheSlots - 1u;

struct alignas(64) SourceCacheSlot {
    std::atomic<u64> seq{0};
    u64 chunk = ~0ull;
    u64 generation = 0;
    const BbLayer::MemorySource* source = nullptr;
    u64 chunk_offset = 0;
};

SlabRing* g_slabs = nullptr;
ChunkReadPackets* g_pkt_chunks = nullptr;
SourceCacheSlot g_source_cache[kSourceCacheSlots]{};
std::once_flag g_tables_once;

std::atomic<int> g_test_mode_override{-1};
std::atomic<bool> g_test_gnm_override{false};
/// -1: not decided yet (the mode alone is used); 0/1: the draw path decided whether this GPU's
/// mode can actually bind the journaled slices.
std::atomic<int> g_slice_tracking{-1};

void EnsureTables() {
    std::call_once(g_tables_once, [] {
        void* s = mmap(nullptr, kSlabSlots * sizeof(SlabRing), PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (s != MAP_FAILED) {
            g_slabs = static_cast<SlabRing*>(s);
        }
        void* p = mmap(nullptr, kChunkSlots * sizeof(ChunkReadPackets), PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (p != MAP_FAILED) {
            g_pkt_chunks = static_cast<ChunkReadPackets*>(p);
        }
    });
}

constexpr u64 PackGuest(u16 cur, u16 max_end, u32 lap, u8 steps_sat3, u8 flags) {
    const u8 hi = u8(flags | ((steps_sat3 & 3u) << 6));
    return u64(cur) | (u64(max_end) << 16) | (u64(lap & 0xFFFFFFu) << 32) | (u64(hi) << 56);
}

constexpr u64 PackStage(u16 cur, u16 max_end, u16 wrap_tail, u8 steps, u8 flags) {
    return u64(cur) | (u64(max_end) << 16) | (u64(wrap_tail) << 32) | (u64(steps) << 48) |
           (u64(flags) << 56);
}

u32 MakeRingId(const BbLayer::MemorySource* src) {
    // Sources are allocated once and never moved; the guest range tells a reused id apart.
    u64 v = reinterpret_cast<std::uintptr_t>(src) >> 4;
    v ^= src->base * 0x9E3779B97F4A7C15ull;
    v ^= src->size * 0xC2B2AE3D27D4EB4Full;
    v ^= v >> 33;
    v *= 0xff51afd7ed558ccdull;
    v ^= v >> 33;
    const u32 id = 0x80000000u | u32(v & 0x7ffffffeu);
    return id == ~0u ? 0x80000001u : id;
}

bool GnmLayerActive() {
    return BbGnmLib::Enabled() || g_test_gnm_override.load(std::memory_order_relaxed);
}

void NoteGuestSlab(u64 slab_idx, u16 lo, u16 hi, Origin origin) {
    SlabRing& slab = g_slabs[slab_idx];
    bool cb_wrapped = false;
    if (origin == Origin::CbAlloc) {
        const u32 off4 = (u32(lo) >> 2) + 1u;
        u32 aux = slab.wrap_aux.load(std::memory_order_relaxed);
        for (;;) {
            const u32 prev_off4 = aux >> 17;
            cb_wrapped = (prev_off4 != 0 && off4 < prev_off4);
            const u32 next_aux = (aux & 0x1FFFFu) | (off4 << 17);
            if (next_aux == aux ||
                slab.wrap_aux.compare_exchange_weak(aux, next_aux, std::memory_order_relaxed)) {
                break;
            }
        }
    }

    u64 old_v = slab.guest.load(std::memory_order_relaxed);
    for (;;) {
        const u16 old_cur = u16(old_v & 0xFFFFu);
        const u16 old_max = u16((old_v >> 16) & 0xFFFFu);
        const u32 old_lap = u32((old_v >> 32) & 0xFFFFFFu);
        const u8 hi_byte = u8((old_v >> 56) & 0xFFu);
        const u8 old_flags = hi_byte & 0x3Fu;
        const u8 old_steps = (hi_byte >> 6) & 3u;

        u16 new_cur = old_cur;
        u16 new_max = std::max(old_max, hi);
        u32 new_lap = old_lap;
        u8 new_steps = old_steps;
        u8 new_flags = u8(old_flags | kGuestVisited);

        if ((old_flags & kGuestVisited) == 0) {
            new_cur = lo;
            new_max = hi;
            u8 inherited = 1u;
            if (slab_idx > 0) {
                const u8 prev_hi =
                    u8((g_slabs[slab_idx - 1].guest.load(std::memory_order_relaxed) >> 56) & 0xFFu);
                if ((prev_hi & kGuestVisited) != 0) {
                    const u8 prev_steps = (prev_hi >> 6) & 3u;
                    inherited = prev_steps < 3u ? u8(prev_steps + 1u) : 3u;
                    if ((prev_hi & kGuestRingConfirmed) != 0 || inherited >= 3u) {
                        new_flags |= kGuestRingConfirmed;
                    }
                }
            }
            new_steps = inherited;
        } else if (cb_wrapped) {
            new_cur = lo;
            new_max = hi;
            new_flags |= kGuestRingConfirmed;
            new_lap = (old_lap + 1u) & 0xFFFFFFu;
        } else if (lo > old_cur) {
            new_cur = lo;
            new_steps = old_steps < 3u ? u8(old_steps + 1u) : 3u;
            if (new_steps >= 3u) {
                new_flags |= kGuestRingConfirmed;
            }
        }

        const u64 next_v = PackGuest(new_cur, new_max, new_lap, new_steps, new_flags);
        if (next_v == old_v ||
            slab.guest.compare_exchange_weak(old_v, next_v, std::memory_order_release,
                                             std::memory_order_relaxed)) {
            return;
        }
    }
}

void ClearHeadWrapCand(SlabRing& slab) {
    u32 aux = slab.wrap_aux.load(std::memory_order_relaxed);
    while ((aux & 0x10000u) != 0 &&
           !slab.wrap_aux.compare_exchange_weak(aux, aux & ~0x1FFFFu, std::memory_order_relaxed)) {
    }
}

void SetHeadWrapCand(SlabRing& slab, u16 lo) {
    u32 aux = slab.wrap_aux.load(std::memory_order_relaxed);
    while (!slab.wrap_aux.compare_exchange_weak(aux, (aux & ~0x1FFFFu) | 0x10000u | u32(lo),
                                                std::memory_order_relaxed)) {
    }
}

RejectReason EvaluateStageSlab(u64 slab_idx, u16 slice_lo, u16 slice_hi, u32 submit_tick,
                               const std::function<bool(u64)>& is_tick_free, bool& out_from_hook) {
    SlabRing& slab = g_slabs[slab_idx];
    const u64 guest_v = slab.guest.load(std::memory_order_acquire);
    const u16 guest_max = u16((guest_v >> 16) & 0xFFFFu);
    const u32 guest_cb_lap = u32((guest_v >> 32) & 0xFFFFFFu);
    const u8 guest_hi = u8((guest_v >> 56) & 0xFFu);
    const bool guest_visited = (guest_hi & kGuestVisited) != 0;
    const bool guest_confirmed = (guest_hi & kGuestRingConfirmed) != 0;
    out_from_hook = guest_visited;

    const u64 st = slab.stage.load(std::memory_order_acquire);
    const u16 old_cur = u16(st & 0xFFFFu);
    const u16 old_max = u16((st >> 16) & 0xFFFFu);
    const u16 old_wrap_tail = u16((st >> 32) & 0xFFFFu);
    const u8 old_steps = u8((st >> 48) & 0xFFu);
    u8 flags = u8((st >> 56) & 0xFFu);

    if ((flags & kStageSubEop) != 0) {
        // BB_GNM_SUBEOP_RECOVER=1 (default off): a slab once seen wrapping faster than the GPU
        // (often while a level loads) was copied for the rest of the session (inFAMOUS: about
        // half of all constants). Long after the tick it was flagged at is done, it learns again
        // from the start, under the same rules: a hot wrap copies and flags it again.
        static const bool recover = bb_env_on("BB_GNM_SUBEOP_RECOVER") != 0;
        static constexpr u32 RecoverTicks = 600; // submissions (~8 frames in inFAMOUS)
        const u32 flagged_tick = u32(slab.wrap_gpu_tick.load(std::memory_order_acquire));
        if (!recover || flagged_tick == 0 || submit_tick - flagged_tick < RecoverTicks ||
            !is_tick_free(flagged_tick)) {
            return RejectReason::SubEopArena;
        }
        slab.wrap_gpu_tick.store(0, std::memory_order_release);
        slab.last_read_tick.store(0, std::memory_order_release);
        slab.stage.store(0, std::memory_order_release);
        Detail::g_subeop_recovered.fetch_add(1, std::memory_order_relaxed);
        return RejectReason::Warmup;
    }

    if ((flags & kStageVisited) == 0) {
        u8 steps = 1u;
        u8 new_flags = kStageVisited;
        if (guest_confirmed) {
            new_flags |= kStageRingConfirmed;
        }
        if (slab_idx > 0) {
            const u64 prev_st = g_slabs[slab_idx - 1].stage.load(std::memory_order_relaxed);
            const u8 prev_steps = u8((prev_st >> 48) & 0xFFu);
            const u8 prev_flags = u8((prev_st >> 56) & 0xFFu);
            if ((prev_flags & kStageVisited) != 0) {
                steps = prev_steps < 255u ? u8(prev_steps + 1u) : 255u;
                if (steps >= 3u || (prev_flags & kStageRingConfirmed) != 0) {
                    new_flags |= kStageRingConfirmed;
                }
            }
        }
        slab.stage.store(PackStage(slice_lo, slice_hi, 0, steps, new_flags),
                         std::memory_order_release);
        if ((new_flags & kStageRingConfirmed) != 0) {
            slab.last_read_tick.store(submit_tick, std::memory_order_release);
            return RejectReason::Warmup;
        }
        return RejectReason::Unconfirmed;
    }

    u32 cur_stage_lap = slab.stage_lap.load(std::memory_order_relaxed);
    bool neighbor_confirmed = false;
    u32 neighbor_lap = cur_stage_lap;
    if (slab_idx > 0) {
        const u64 nst = g_slabs[slab_idx - 1].stage.load(std::memory_order_acquire);
        if ((u8(nst >> 56) & kStageRingConfirmed) != 0) {
            neighbor_confirmed = true;
            neighbor_lap = g_slabs[slab_idx - 1].stage_lap.load(std::memory_order_acquire);
        }
    }

    const u32 prev_tick = slab.last_read_tick.load(std::memory_order_acquire);
    const bool tick_done =
        (prev_tick != 0) && (prev_tick != submit_tick) && is_tick_free(prev_tick);

    const u32 neighbor_delta = (neighbor_lap - cur_stage_lap) & 0xFFFFFFu;
    const bool neighbor_wrapped =
        neighbor_confirmed && neighbor_delta >= 1u && neighbor_delta < 0x800000u;
    const u32 cb_delta = (guest_cb_lap - cur_stage_lap) & 0xFFFFFFu;
    const bool cb_wrapped =
        guest_confirmed && cb_delta >= 1u && cb_delta < 0x800000u && slice_lo < old_cur;

    bool head_wrapped = false;
    if (!neighbor_confirmed && !cb_wrapped && slice_lo < old_cur) {
        const bool confirmed = ((flags & kStageRingConfirmed) != 0) || guest_confirmed;
        if (confirmed) {
            if (tick_done) {
                head_wrapped = true;
            } else {
                const u32 aux = slab.wrap_aux.load(std::memory_order_relaxed);
                const bool cand_active = (aux & 0x10000u) != 0;
                const u16 cand_lo = u16(aux & 0xFFFFu);
                if (cand_active && slice_lo > cand_lo) {
                    ClearHeadWrapCand(slab);
                    head_wrapped = true;
                } else {
                    // First backward slice in a head slab while prev_tick is still busy: copy
                    // conservatively (0% hazard on a hot wrap) without demoting a PerFrameCB rebind.
                    SetHeadWrapCand(slab, slice_lo);
                    return RejectReason::WrapHazard;
                }
            }
        }
    }

    if (neighbor_wrapped || cb_wrapped || head_wrapped) {
        ClearHeadWrapCand(slab);
        cur_stage_lap = neighbor_wrapped
                            ? neighbor_lap
                            : ((slab.stage_lap.fetch_add(1, std::memory_order_acq_rel) + 1u) &
                               0xFFFFFFu);
        if (neighbor_wrapped) {
            slab.stage_lap.store(cur_stage_lap, std::memory_order_release);
        }
        Detail::g_wraps_detected.fetch_add(1, std::memory_order_relaxed);
        if (guest_confirmed) {
            flags |= kStageRingConfirmed;
        }
        if ((flags & kStageRingConfirmed) == 0) {
            slab.stage.store(PackStage(slice_lo, slice_hi, 0, 1u, kStageVisited),
                             std::memory_order_release);
            return RejectReason::Unconfirmed;
        }
        if (tick_done) {
            u8 hw = (flags >> kHotWrapShift) & 3u;
            if (hw > 0) {
                --hw;
            }
            flags = u8((flags & ~kHotWrapMask) | (hw << kHotWrapShift) | kStageEopProven);
            slab.wrap_gpu_tick.store(0, std::memory_order_release);
            slab.stage.store(PackStage(slice_lo, slice_hi, 0, old_steps, flags),
                             std::memory_order_release);
        } else {
            Detail::g_hot_wraps_detected.fetch_add(1, std::memory_order_relaxed);
            const u8 hw = u8(((flags >> kHotWrapShift) & 3u) + 1u);
            if (prev_tick == submit_tick || hw >= 3u) {
                flags = u8((flags & ~(kStageEopProven | kHotWrapMask)) | kStageSubEop);
                slab.wrap_gpu_tick.store(prev_tick, std::memory_order_release);
                slab.stage.store(PackStage(slice_lo, slice_hi, old_max, old_steps, flags),
                                 std::memory_order_release);
                return RejectReason::SubEopArena;
            }
            flags = u8((flags & ~kHotWrapMask) | (hw << kHotWrapShift));
            const u16 new_tail = std::max(old_max, old_wrap_tail);
            slab.wrap_gpu_tick.store(prev_tick, std::memory_order_release);
            slab.stage.store(PackStage(slice_lo, slice_hi, new_tail, old_steps, flags),
                             std::memory_order_release);
        }
    } else if (slice_lo > old_cur) {
        ClearHeadWrapCand(slab);
        const u8 steps = old_steps < 255u ? u8(old_steps + 1u) : 255u;
        if (steps >= 3u || guest_confirmed) {
            flags |= kStageRingConfirmed;
        }
        const u16 new_max = std::max(old_max, slice_hi);
        slab.stage.store(PackStage(slice_lo, new_max, old_wrap_tail, steps, flags),
                         std::memory_order_release);
    } else {
        if (guest_confirmed) {
            flags |= kStageRingConfirmed;
        }
        const u16 new_max = std::max(old_max, slice_hi);
        if (new_max != old_max || flags != u8((st >> 56) & 0xFFu)) {
            slab.stage.store(PackStage(old_cur, new_max, old_wrap_tail, old_steps, flags),
                             std::memory_order_release);
        }
    }

    if ((flags & kStageRingConfirmed) == 0) {
        return RejectReason::Unconfirmed;
    }

    // If the guest CPU thread already wrapped CbAlloc ahead onto the next lap and overwrote
    // [0, guest_max), reject immediately before binding overwritten bytes.
    if (guest_confirmed) {
        const u32 ahead = (guest_cb_lap - cur_stage_lap) & 0xFFFFFFu;
        if ((ahead > 1u && ahead < 0x800000u) || (ahead == 1u && slice_lo < guest_max)) {
            Detail::g_hot_wraps_detected.fetch_add(1, std::memory_order_relaxed);
            return RejectReason::WrapHazard;
        }
    }

    const u32 wtick = slab.wrap_gpu_tick.load(std::memory_order_acquire);
    const u16 cur_tail = u16((slab.stage.load(std::memory_order_relaxed) >> 32) & 0xFFFFu);
    if (wtick != 0 && slice_lo < cur_tail) {
        if (wtick == submit_tick || !is_tick_free(wtick)) {
            return RejectReason::WrapHazard;
        }
        slab.wrap_gpu_tick.store(0, std::memory_order_release);
    }

    slab.last_read_tick.store(submit_tick, std::memory_order_release);
    if ((flags & kStageEopProven) == 0) {
        return RejectReason::Warmup;
    }
    return RejectReason::None;
}

bool LookupChunkSource(u64 chunk, u64 generation, const BbLayer::MemorySource*& out_source,
                       u64& out_chunk_offset) {
    SourceCacheSlot& slot =
        g_source_cache[((chunk * 0x9E3779B97F4A7C15ull) >> 48) & kSourceCacheMask];
    const u64 s1 = slot.seq.load(std::memory_order_acquire);
    if ((s1 & 1ull) == 0) {
        const u64 c = slot.chunk;
        const u64 g = slot.generation;
        const BbLayer::MemorySource* src = slot.source;
        const u64 off = slot.chunk_offset;
        const u64 s2 = slot.seq.load(std::memory_order_acquire);
        if (s1 == s2 && c == chunk && g == generation) {
            if (src != nullptr) {
                Detail::g_chunk_cache_hits.fetch_add(1, std::memory_order_relaxed);
                out_source = src;
                out_chunk_offset = off;
                return true;
            }
            out_source = nullptr;
            out_chunk_offset = 0;
            return false;
        }
    }
    Detail::g_chunk_cache_misses.fetch_add(1, std::memory_order_relaxed);
    const auto span =
        BbLayer::GpuMemory::Get().ResolveInPlace(chunk << kChunkShift, 1ull << kChunkShift);
    if (!span || span->size != (1ull << kChunkShift) || !span->source ||
        span->source->buffer == VK_NULL_HANDLE) {
        u64 expected = s1 & ~1ull;
        if (slot.seq.compare_exchange_strong(expected, expected + 1ull, std::memory_order_acq_rel,
                                             std::memory_order_relaxed)) {
            slot.chunk = chunk;
            slot.generation = generation;
            slot.source = nullptr;
            slot.chunk_offset = 0;
            slot.seq.store(expected + 2ull, std::memory_order_release);
        }
        return false;
    }
    u64 expected = s1 & ~1ull;
    if (slot.seq.compare_exchange_strong(expected, expected + 1ull, std::memory_order_acq_rel,
                                         std::memory_order_relaxed)) {
        slot.chunk = chunk;
        slot.generation = generation;
        slot.source = span->source;
        slot.chunk_offset = span->offset;
        slot.seq.store(expected + 2ull, std::memory_order_release);
    }
    out_source = span->source;
    out_chunk_offset = span->offset;
    return true;
}

bool IsChunkKnownWithoutSource(u64 chunk, u64 generation) {
    const SourceCacheSlot& slot =
        g_source_cache[((chunk * 0x9E3779B97F4A7C15ull) >> 48) & kSourceCacheMask];
    const u64 s1 = slot.seq.load(std::memory_order_acquire);
    if ((s1 & 1ull) != 0) {
        return false;
    }
    const u64 c = slot.chunk;
    const u64 g = slot.generation;
    const BbLayer::MemorySource* src = slot.source;
    const u64 s2 = slot.seq.load(std::memory_order_acquire);
    return s1 == s2 && c == chunk && g == generation && src == nullptr;
}

} // namespace

Mode GetMode() {
    const int override_mode = g_test_mode_override.load(std::memory_order_relaxed);
    if (override_mode >= 0) {
        return static_cast<Mode>(override_mode);
    }
    static const Mode mode = [] {
        const char* env = bb_env("BB_GNM_DIRECT_CONSTS");
        if (!env || !*env) {
            // UMA / integrated: the guest bytes are already where the GPU reads them. A discrete
            // GPU needs =1 (the copy over the bus is usually still cheaper than reading guest
            // memory over PCIe).
            return Mode::Uma;
        }
        if (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0) {
            return Mode::Off;
        }
        if (std::strcmp(env, "shadow") == 0) {
            return Mode::Shadow;
        }
        if (std::strcmp(env, "uma") == 0 || std::strcmp(env, "auto") == 0) {
            return Mode::Uma;
        }
        return (std::strcmp(env, "1") == 0 || std::strcmp(env, "on") == 0) ? Mode::On : Mode::Off;
    }();
    return mode;
}

bool DirectEnabled(bool small_reads_in_place, bool layer_memory) {
    if (!layer_memory || !GnmLayerActive()) {
        return false;
    }
    const Mode m = GetMode();
    return m == Mode::On || (m == Mode::Uma && small_reads_in_place);
}

bool ShadowEnabled(bool layer_memory) {
    return layer_memory && GnmLayerActive() && GetMode() == Mode::Shadow;
}

bool SliceTracking() {
    const int on = g_slice_tracking.load(std::memory_order_relaxed);
    return on < 0 ? GetMode() != Mode::Off : on != 0;
}

void SetSliceTracking(bool on) {
    g_slice_tracking.store(on ? 1 : 0, std::memory_order_relaxed);
}

u64 MakeChunkCacheGeneration(u64 unmaps_queued, u64 layer_generation, u64 source_version) {
    // Mixed, not XORed raw: unmaps 1 and 2 with the same other terms differ in bit 0 only, and
    // the |1 that keeps the key non-zero then made them collide.
    u64 v = unmaps_queued + 1ull;
    v ^= layer_generation * 0x9E3779B97F4A7C15ull;
    v ^= source_version * 0xC2B2AE3D27D4EB4Full;
    v ^= v >> 33;
    v *= 0xff51afd7ed558ccdull;
    v ^= v >> 33;
    return v | 1ull;
}

void NoteSlice(u64 address, u32 size, Origin origin) {
    // Nothing to track while the feature is off (the default): the hooks stay 4.4 ns paths.
    if (GetMode() == Mode::Off || size == 0 || size > kMaxConstBytes) {
        return;
    }
    address &= (kAddrLimit - 1ull);
    if (address == 0 || address >= kAddrLimit || size > kAddrLimit - address) {
        return;
    }
    EnsureTables();
    if (!g_slabs) {
        return;
    }
    Detail::g_hook_notes.fetch_add(1, std::memory_order_relaxed);
    Detail::g_hook_origins[u8(origin) & 3u].fetch_add(1, std::memory_order_relaxed);

    const u64 s0 = address >> kSlabShift;
    const u64 s1 = (address + size - 1u) >> kSlabShift;
    const u16 lo0 = u16(address & kSlabMask);
    const u16 hi0 = u16(std::min<u64>(u64(lo0) + size, 1ull << kSlabShift));
    NoteGuestSlab(s0, lo0, hi0, origin);
    if (s1 != s0 && s1 < kSlabSlots) {
        const u16 hi1 = u16((address + size) - (s1 << kSlabShift));
        NoteGuestSlab(s1, 0, hi1, origin);
    }
}

void NoteGpuHazardCopy() {
    Detail::g_gpu_hazard_copy.fetch_add(1, std::memory_order_relaxed);
}

DirectSlice TryResolveDirect(u64 address, u32 size, u64 storage_alignment, u64 cache_generation,
                             u64 current_submit_tick,
                             const std::function<bool(u64)>& is_tick_free) {
    DirectSlice out{};
    if (size == 0 || size > kMaxConstBytes || address == 0 || address >= kAddrLimit ||
        size > kAddrLimit - address) {
        Detail::g_other_copy.fetch_add(1, std::memory_order_relaxed);
        out.reject = RejectReason::Unconfirmed;
        return out;
    }
    EnsureTables();
    if (!g_slabs) {
        Detail::g_other_copy.fetch_add(1, std::memory_order_relaxed);
        out.reject = RejectReason::NoChunkSource;
        return out;
    }

    const u64 c0 = address >> kChunkShift;
    const u64 c1 = (address + size - 1u) >> kChunkShift;
    if (c0 == c1 && IsChunkKnownWithoutSource(c0, cache_generation)) {
        Detail::g_no_source_copy.fetch_add(1, std::memory_order_relaxed);
        out.reject = RejectReason::NoChunkSource;
        return out;
    }

    const bool trapped = BbMem::ChunkEpoch::Trapped(address, size);
    bool from_hook = false;

    if (!trapped) {
        const u32 submit_tick32 = current_submit_tick == 0 ? 1u : u32(current_submit_tick);
        const u64 s0 = address >> kSlabShift;
        const u64 s1 = (address + size - 1u) >> kSlabShift;
        // A slice spanning two tracked slabs would need both to be in the same proven ring;
        // =shadow caught load-time rewrites of such slices (48 B straddling a slab boundary)
        // that one slab's wrap state missed, so they keep the ring copy.
        if (s1 != s0) {
            Detail::g_other_copy.fetch_add(1, std::memory_order_relaxed);
            out.reject = RejectReason::Unconfirmed;
            return out;
        }
        const u16 lo0 = u16(address & kSlabMask);
        const u16 hi0 = u16(std::min<u64>(u64(lo0) + size, 1ull << kSlabShift));
        bool hook0 = false;
        const RejectReason r =
            EvaluateStageSlab(s0, lo0, hi0, submit_tick32, is_tick_free, hook0);
        if (r != RejectReason::None) {
            switch (r) {
            case RejectReason::Warmup:
                Detail::g_warmup_copy.fetch_add(1, std::memory_order_relaxed);
                break;
            case RejectReason::WrapHazard:
                Detail::g_wrap_hazard_copy.fetch_add(1, std::memory_order_relaxed);
                break;
            case RejectReason::SubEopArena:
                Detail::g_sub_eop_copy.fetch_add(1, std::memory_order_relaxed);
                break;
            default: Detail::g_other_copy.fetch_add(1, std::memory_order_relaxed); break;
            }
            out.reject = r;
            return out;
        }
        from_hook = hook0;
    }

    const BbLayer::MemorySource* src0 = nullptr;
    u64 chunk_off0 = 0;
    bool resolved = LookupChunkSource(c0, cache_generation, src0, chunk_off0);
    u64 direct_offset = chunk_off0 + (address & kChunkMask);
    if (resolved && c1 != c0) {
        const BbLayer::MemorySource* src1 = nullptr;
        u64 chunk_off1 = 0;
        resolved = LookupChunkSource(c1, cache_generation, src1, chunk_off1) && src1 == src0 &&
                   chunk_off1 == chunk_off0 + (1ull << kChunkShift);
    }
    if (!resolved) {
        const auto span = BbLayer::GpuMemory::Get().ResolveInPlace(address, size);
        if (!span || span->size != size || !span->source || span->source->buffer == VK_NULL_HANDLE) {
            Detail::g_no_source_copy.fetch_add(1, std::memory_order_relaxed);
            out.reject = RejectReason::NoChunkSource;
            return out;
        }
        src0 = span->source;
        direct_offset = span->offset;
    }

    if (storage_alignment > 1 && (direct_offset & (storage_alignment - 1ull)) != 0) {
        Detail::g_unaligned_copy.fetch_add(1, std::memory_order_relaxed);
        out.reject = RejectReason::Unaligned;
        return out;
    }

    out.source = src0;
    out.offset = direct_offset;
    out.ring_id = MakeRingId(src0);
    out.from_trapped = trapped;
    out.from_hook = from_hook;
    out.reject = RejectReason::None;
    if (trapped) {
        Detail::g_trapped_direct.fetch_add(1, std::memory_order_relaxed);
    } else if (from_hook) {
        Detail::g_hook_arena_direct.fetch_add(1, std::memory_order_relaxed);
    } else {
        Detail::g_inline_arena_direct.fetch_add(1, std::memory_order_relaxed);
    }
    return out;
}

DirectSlice ResolveChunkOnly(u64 address, u32 size, u64 storage_alignment, u64 cache_generation) {
    DirectSlice out{};
    out.reject = RejectReason::Unconfirmed;
    if (size == 0 || size > kMaxConstBytes || address == 0 || address >= kAddrLimit ||
        size > kAddrLimit - address) {
        return out;
    }
    EnsureTables();
    if (!g_slabs) {
        return out;
    }
    const u64 c0 = address >> kChunkShift;
    const u64 c1 = (address + size - 1u) >> kChunkShift;
    const BbLayer::MemorySource* src0 = nullptr;
    u64 chunk_off0 = 0;
    if (c1 != c0 || !LookupChunkSource(c0, cache_generation, src0, chunk_off0)) {
        return out;
    }
    const u64 direct_offset = chunk_off0 + (address & kChunkMask);
    if (storage_alignment > 1 && (direct_offset & (storage_alignment - 1ull)) != 0) {
        return out;
    }
    out.source = src0;
    out.offset = direct_offset;
    out.ring_id = MakeRingId(src0);
    out.reject = RejectReason::None;
    return out;
}

void NoteStageARead(u64 address, u64 size, u64 packet) {
    EnsureTables();
    if (!g_pkt_chunks || size == 0 || packet == 0 || address >= kAddrLimit) {
        return;
    }
    const u64 c0 = address >> kChunkShift;
    const u64 c1 = std::min<u64>((address + size - 1u) >> kChunkShift, kChunkSlots - 1u);
    for (u64 c = c0; c <= c1; ++c) {
        u64 prev = g_pkt_chunks[c].stage_a_pkt.load(std::memory_order_relaxed);
        while (packet > prev &&
               !g_pkt_chunks[c].stage_a_pkt.compare_exchange_weak(
                   prev, packet, std::memory_order_release, std::memory_order_relaxed)) {
        }
    }
}

void NoteStageBRead(u64 address, u64 size, u64 packet, u64 current_tick) {
    EnsureTables();
    if (size == 0 || address >= kAddrLimit) {
        return;
    }
    if (g_pkt_chunks && packet != 0) {
        const u64 c0 = address >> kChunkShift;
        const u64 c1 = std::min<u64>((address + size - 1u) >> kChunkShift, kChunkSlots - 1u);
        for (u64 c = c0; c <= c1; ++c) {
            u64 prev = g_pkt_chunks[c].stage_b_pkt.load(std::memory_order_relaxed);
            while (packet > prev &&
                   !g_pkt_chunks[c].stage_b_pkt.compare_exchange_weak(
                       prev, packet, std::memory_order_release, std::memory_order_relaxed)) {
            }
        }
    }
    if (g_slabs && current_tick != 0) {
        const u32 tick32 = u32(current_tick);
        const u64 s0 = address >> kSlabShift;
        const u64 s1 = std::min<u64>((address + size - 1u) >> kSlabShift, kSlabSlots - 1u);
        for (u64 s = s0; s <= s1; ++s) {
            if ((g_slabs[s].stage.load(std::memory_order_relaxed) >> 56) & kStageRingConfirmed) {
                g_slabs[s].last_read_tick.store(tick32, std::memory_order_release);
            }
        }
    }
}

u64 NewestStageARead(u64 address, u64 size) {
    if (!g_pkt_chunks || size == 0 || address >= kAddrLimit) {
        return 0;
    }
    const u64 c0 = address >> kChunkShift;
    const u64 c1 = std::min<u64>((address + size - 1u) >> kChunkShift, kChunkSlots - 1u);
    u64 newest = 0;
    for (u64 c = c0; c <= c1; ++c) {
        newest = std::max(newest, g_pkt_chunks[c].stage_a_pkt.load(std::memory_order_acquire));
    }
    return newest;
}

u64 NewestStageBRead(u64 address, u64 size) {
    if (!g_pkt_chunks || size == 0 || address >= kAddrLimit) {
        return 0;
    }
    const u64 c0 = address >> kChunkShift;
    const u64 c1 = std::min<u64>((address + size - 1u) >> kChunkShift, kChunkSlots - 1u);
    u64 newest = 0;
    for (u64 c = c0; c <= c1; ++c) {
        newest = std::max(newest, g_pkt_chunks[c].stage_b_pkt.load(std::memory_order_acquire));
    }
    return newest;
}

void SetModeForTest(Mode mode, bool force_gnm_lib) {
    g_test_mode_override.store(int(mode), std::memory_order_relaxed);
    g_test_gnm_override.store(force_gnm_lib, std::memory_order_relaxed);
}

void ResetForTest() {
    EnsureTables();
    g_slice_tracking.store(-1, std::memory_order_relaxed);
    if (g_slabs) {
        madvise(g_slabs, kSlabSlots * sizeof(SlabRing), MADV_DONTNEED);
    }
    if (g_pkt_chunks) {
        madvise(g_pkt_chunks, kChunkSlots * sizeof(ChunkReadPackets), MADV_DONTNEED);
    }
    for (auto& slot : g_source_cache) {
        slot.seq.store(0, std::memory_order_relaxed);
        slot.chunk = ~0ull;
        slot.generation = 0;
        slot.source = nullptr;
        slot.chunk_offset = 0;
    }
    Detail::g_hook_notes.store(0, std::memory_order_relaxed);
    for (auto& o : Detail::g_hook_origins) {
        o.store(0, std::memory_order_relaxed);
    }
    Detail::g_hook_arena_direct.store(0, std::memory_order_relaxed);
    Detail::g_inline_arena_direct.store(0, std::memory_order_relaxed);
    Detail::g_trapped_direct.store(0, std::memory_order_relaxed);
    Detail::g_warmup_copy.store(0, std::memory_order_relaxed);
    Detail::g_wrap_hazard_copy.store(0, std::memory_order_relaxed);
    Detail::g_sub_eop_copy.store(0, std::memory_order_relaxed);
    Detail::g_unaligned_copy.store(0, std::memory_order_relaxed);
    Detail::g_no_source_copy.store(0, std::memory_order_relaxed);
    Detail::g_other_copy.store(0, std::memory_order_relaxed);
    Detail::g_gpu_hazard_copy.store(0, std::memory_order_relaxed);
    Detail::g_chunk_cache_hits.store(0, std::memory_order_relaxed);
    Detail::g_chunk_cache_misses.store(0, std::memory_order_relaxed);
    Detail::g_wraps_detected.store(0, std::memory_order_relaxed);
    Detail::g_hot_wraps_detected.store(0, std::memory_order_relaxed);
    Detail::ResetShadowForTest();
}

} // namespace BbGnmConsts
