// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/v2_ready_reads.h"
#include "memory/chunk_epoch.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64)
#include <x86intrin.h>
#endif
#include <pthread.h>
#ifndef _WIN32
#include <sys/mman.h>
#endif

#include "shim/bb_env.h"
#include "shim/bbport_contributors.h"
#include "shim/bine_host_bridge.h"

#if !defined(BINE_TASK1_STANDALONE_TEST) || defined(BINE_DIRECT_BINDLESS_STANDALONE_TEST)
#include "render/v2_direct_bindless_row.h"
#endif

#ifndef BINE_TASK1_STANDALONE_TEST
#include "render/v2_ready_gpu_prep.h"
#include "render/vk_draw_pipe.h"
#include "render/pass_pool.h"
#include "render/pipeline.h"
#include "render/rasterizer.h"
#include "render/scheduler.h"
#include "render/shader_v2.h"
#include "render/v2_bind_tables.h"
#include "render/v2_ready.h"
#include "render/v2_ready_ce_ring.h"
#include "render/v2_vertex_pull.h"
#include "cp/command_processor.h"
#include "shader/info.h"

namespace Vulkan {

const Pipeline::ReadyReadPlan& Pipeline::GetReadyReadPlan() const {
    std::call_once(ready_read_plan_once, [this] {
        auto& plan = ready_read_plan;
        for (const auto* stage : GetStages()) {
            if (!stage) {
                continue;
            }
            u8 ud_slot = 0;
            switch (stage->sw_stage) {
            case Shader::SwStage::Vertex:
                ud_slot = 0;
                break;
            case Shader::SwStage::Fragment:
                ud_slot = 1;
                break;
            case Shader::SwStage::TessellationControl:
                ud_slot = 2;
                break;
            case Shader::SwStage::TessellationEval:
                ud_slot = 3;
                break;
            case Shader::SwStage::Geometry:
                ud_slot = 4;
                break;
            default:
                plan.always_unbounded = true;
                return;
            }
            const u32 st = u32(stage->sw_stage);
            const auto& summary = GetV2StageSummary(st);
            const u32 mask = (u32(ReadyRootMask(st)) | summary.pending_read_mask) & 0xFFFFu;
            const u16 flat_mask = ReadyRootMask(st);
            const auto root_bytes = ReadyRootBytes(st);
            for (u32 m = mask; m != 0; m &= m - 1) {
                const u32 root = u32(std::countr_zero(m));
                const u32 rb = root < root_bytes.size() ? root_bytes[root] : 0u;
                const u32 bytes = std::max(
                    rb,
                    root < summary.pending_read_bytes.size() ? summary.pending_read_bytes[root] : 0u);
                if (root >= 15u || (flat_mask & (1u << root)) == 0u || rb < bytes || bytes == 0u) {
                    plan.flat_roots_cover_all = false;
                }
                plan.roots.push_back({ud_slot, u8(st), u8(root), bytes});
            }
            const auto descs = V2Descriptors(st);
            for (const u16 idx : summary.non_image_descriptors) {
                const auto& desc = descs[idx];
                if (desc.kind == ShaderV2::DescriptorKind::Constants) {
                    const u64 bytes = u64(desc.immediate[0]) + u64(desc.dwords) * 4;
                    const u32 croot = desc.source[0];
                    if (croot >= 15u || (flat_mask & (1u << croot)) == 0u ||
                        croot >= root_bytes.size() || u64(root_bytes[croot]) < bytes) {
                        plan.flat_roots_cover_all = false;
                    }
                    plan.consts.push_back({ud_slot, u8(st), u8(desc.source[0]), bytes});
                } else if (desc.kind == ShaderV2::DescriptorKind::StorageBuffer) {
                    if (desc.dwords < 3) {
                        plan.max_sb_table_index = 0xFFFFFFFFu;
                    } else if (desc.table_index > plan.max_sb_table_index) {
                        plan.max_sb_table_index = desc.table_index;
                    }
                    u8 fast_root = 0;
                    u8 fast_bytes = 0;
                    u16 fast_base_off = 0;
                    if (desc.dwords >= 3) {
                        const u32 count = std::min<u32>(desc.dwords, 8);
                        const u32 full_mask = (1u << count) - 1;
                        if (desc.nested_mask == 0 && (desc.table_mask & full_mask) == full_mask &&
                            desc.source[0] + 1 < 16 && desc.table_offset[0] <= 0xFFFFu) {
                            const u32 base_off = desc.table_offset[0];
                            bool contiguous = true;
                            for (u32 i = 1; i < count; ++i) {
                                if (u64(desc.table_offset[i]) != u64(base_off) + u64(i) * sizeof(u32)) {
                                    contiguous = false;
                                    break;
                                }
                            }
                            if (contiguous) {
                                fast_root = u8(desc.source[0]);
                                fast_bytes = u8(count * sizeof(u32));
                                fast_base_off = u16(base_off);
                            }
                        }
                    }
                    plan.sbs.push_back({ud_slot, u8(st), idx, fast_root, fast_bytes, fast_base_off});
                }
            }
            if (stage->sw_stage == Shader::SwStage::Vertex && !IsCompute()) {
                const auto& fetch = static_cast<const GraphicsPipeline*>(this)->GetFetchShader();
                if (fetch.has_value()) {
                    plan.has_vertex_attrs = true;
                    plan.vertex_pull_attr_count =
                        static_cast<u8>(std::min<size_t>(fetch->attributes.size(), 255u));
                    for (const auto& attrib : fetch->attributes) {
                        if (u32(attrib.sgpr_base) + 1 >= 16) {
                            plan.vertex_always_unbounded = true;
                            break;
                        }
                        bool merged = false;
                        for (auto& existing : plan.vertex_attrs) {
                            if (existing.sgpr_base == attrib.sgpr_base &&
                                existing.dword_offset == attrib.dword_offset) {
                                existing.max_inst_offset =
                                    std::max<u32>(existing.max_inst_offset, attrib.inst_offset);
                                merged = true;
                                break;
                            }
                        }
                        if (!merged) {
                            plan.vertex_attrs.push_back({u8(attrib.sgpr_base),
                                                         u16(attrib.dword_offset),
                                                         attrib.inst_offset});
                        }
                    }
                }
            }
        }
    });
    return ready_read_plan;
}

} // namespace Vulkan
#endif // !BINE_TASK1_STANDALONE_TEST

namespace Vulkan::V2ReadyReads {

namespace {
std::atomic<int> g_chunk_ticks_override{-1};
} // namespace

bool ChunkTicksEnabled() noexcept {
    const int ov = g_chunk_ticks_override.load(std::memory_order_relaxed);
    if (ov >= 0) {
        return ov != 0;
    }
    static std::atomic<u64> cached_state{0};
    const u32 ep = bb_env_cache_epoch();
    const u64 cur = cached_state.load(std::memory_order_relaxed);
    if (static_cast<u32>(cur >> 32) == ep && (cur & 2ull) != 0ull) {
        return (cur & 1ull) != 0ull;
    }
    const bool on = !bb_env_off("BB_V2_READY_CHUNK_TICKS");
    cached_state.store((u64(ep) << 32) | 2ull | (on ? 1ull : 0ull), std::memory_order_relaxed);
    return on;
}

void SetChunkTicksEnabledForTest(int mode_override) noexcept {
    g_chunk_ticks_override.store(mode_override, std::memory_order_relaxed);
}

namespace {

/// One logged Ready draw. The pipeline outlives its queued draws (the cache never frees one while
/// the port runs); the user data is the raw register copy the push block carries.
struct Entry {
    u64 tick = 0;
    u64 note_cpu_epoch = 0;
    u64 srt_epoch_sum = 0;
    const Pipeline* pipeline = nullptr;
    std::array<u32, 16> vs_ud{};
    std::array<u32, 16> ps_ud{};
    std::array<std::array<u32, 16>, 3> aux_ud{}; ///< HS (0), DS (1), GS (2)
    std::array<u16, 5> ce_redirected_mask{};
    bool include_vertex_inputs = false;
    bool srt_epoch_valid = false;
};

#ifndef BINE_TASK1_STANDALONE_TEST
[[nodiscard]] inline bool CaptureSrtRootsEpochSum(const Pipeline& pipeline,
                                                  const std::array<u32, 16>& vs_ud,
                                                  const std::array<u32, 16>& ps_ud,
                                                  u64& out_sum) noexcept {
    out_sum = 0;
    if (BbMem::ChunkEpoch::GetMode() != BbMem::ChunkEpoch::Mode::On ||
        BbMem::ChunkEpoch::table == nullptr || pipeline.IsMultiStageReady()) {
        return false;
    }
    const u64 address_mask = BbContributors::OrbisVAddrMask();
    auto acc_stage = [&](u32 stage, const std::array<u32, 16>& ud) -> bool {
        u32 m = u32(pipeline.ReadyRootMask(stage)) & 0xFFFFu;
        const auto root_bytes = pipeline.ReadyRootBytes(stage);
        while (m != 0) {
            const u32 root = u32(std::countr_zero(m));
            m &= m - 1u;
            if (root + 1u >= ud.size()) {
                return false;
            }
            const VAddr va = (u64(ud[root]) | (u64(ud[root + 1u]) << 32)) & address_mask;
            const u32 bytes = root < root_bytes.size() ? root_bytes[root] : 256u;
            const u32 span = bytes != 0 ? bytes : 256u;
            if (va == 0) {
                continue;
            }
            if (!BbMem::ChunkEpoch::Covers(va, span) || !BbMem::ChunkEpoch::Trapped(va, span)) {
                return false;
            }
            out_sum += BbMem::ChunkEpoch::Digest(va, span);
        }
        if (stage == u32(Shader::SwStage::Vertex) && !pipeline.IsCompute()) {
            const auto& fetch = static_cast<const GraphicsPipeline*>(&pipeline)->GetFetchShader();
            if (fetch.has_value()) {
                for (const auto& attrib : fetch->attributes) {
                    if (u32(attrib.sgpr_base) + 1u >= ud.size()) {
                        return false;
                    }
                    const VAddr t =
                        (u64(ud[attrib.sgpr_base]) |
                         (u64(ud[attrib.sgpr_base + 1u] & 0xFFFFu) << 32)) &
                        address_mask;
                    if (t == 0) {
                        continue;
                    }
                    const VAddr waddr = t + u64(attrib.dword_offset) * 4u;
                    if (!BbMem::ChunkEpoch::Covers(waddr, 16u) ||
                        !BbMem::ChunkEpoch::Trapped(waddr, 16u)) {
                        return false;
                    }
                    out_sum += BbMem::ChunkEpoch::Digest(waddr, 16u);
                }
            }
        }
        return true;
    };
    return acc_stage(u32(Shader::SwStage::Vertex), vs_ud) &&
           acc_stage(u32(Shader::SwStage::Fragment), ps_ud);
}
#endif // !BINE_TASK1_STANDALONE_TEST

/// The read ranges of resolved draws, hashed per granule: 256 bytes for ranges up to 64 KiB (SRT
/// roots are at most 4 KiB, raw constant buffers small), 64 KiB above. A slot holds the newest
/// tick noted over it; old ticks are simply free, so nothing is ever cleared. A collision only
/// makes a store wait longer.
///
/// A range above MaxRangeBytes is not tabled: a 64 KiB granule per step would resolve a 256 MiB
/// storage buffer into 4096 inserts on the first write after the draw, so the cost of one write
/// would follow the size of a buffer, not the number of draws. Such a draw counts as unbounded
/// instead (any write waits for it whole); the limit and the granules inserted are logged.
constexpr u64 MaxRangeBytes = 16_MB;

struct Ranges {
    static constexpr u32 SmallShift = 8;
    static constexpr u32 MediumShift = 12;
    static constexpr u32 LargeShift = 16;
    static constexpr u64 SmallLimit = 4_KB;
    static constexpr u64 MediumLimit = 64_KB;
    static constexpr u32 SmallBits = 18;
    static constexpr u32 MediumBits = 16;
    static constexpr u32 LargeBits = 16;
    static constexpr u32 DedupSets = 512;
    static constexpr u32 DedupSetMask = DedupSets - 1u;

    struct DedupSlot {
        u64 first = 0;
        u64 last = 0;
        u64 tick = 0;
        u32 tier = 0;
    };

    std::vector<u64> small = std::vector<u64>(1u << SmallBits);
    std::vector<u64> small_summary = std::vector<u64>(1u << LargeBits);  ///< per 64 KiB granule
    std::vector<u64> medium = std::vector<u64>(1u << MediumBits);        ///< per 4 KiB page
    std::vector<u64> medium_summary = std::vector<u64>(1u << LargeBits); ///< per 64 KiB granule
    std::vector<u64> large = std::vector<u64>(1u << LargeBits);
    std::array<std::array<DedupSlot, 2>, DedupSets> dedup{};
    u32 dedup_victim = 0;
    std::atomic<u64> granules{0}; ///< inserted, the CPU cost of resolving a write's range

    static bool OptEnabled() noexcept {
        static const bool on = !bb_env_off("BB_V2_READY_READS_OPT");
        return on;
    }

    static u64 Slot(u64 granule, u32 bits) {
        return (granule * 0x9E3779B97F4A7C15ull) >> (64 - bits);
    }
    static void Raise(u64& slot, u64 tick) {
        slot = std::max(slot, tick);
    }
    u64 Note(VAddr address, u64 size, u64 tick) {
        if (size == 0) {
            return 0;
        }
        const bool opt = OptEnabled();
        const VAddr end = address + size;
        const u64 small_limit = opt ? SmallLimit : MediumLimit;
        const u32 tier = (size <= small_limit) ? 0u : ((opt && size <= MediumLimit) ? 1u : 2u);
        const u32 shift = (tier == 0u) ? SmallShift : ((tier == 1u) ? MediumShift : LargeShift);
        const u64 first = address >> shift;
        const u64 last = (end - 1) >> shift;
        if (opt) {
            const u64 h = (first * 0x9E3779B97F4A7C15ull) ^ (last * 0xBF58476D1CE4E5B9ull) ^
                          (u64(tier) * 0x94D049BB133111EBull);
            auto& set = dedup[(h >> 55) & DedupSetMask];
            if ((set[0].tick == tick && set[0].first == first && set[0].last == last &&
                 set[0].tier == tier) ||
                (set[1].tick == tick && set[1].first == first && set[1].last == last &&
                 set[1].tier == tier)) {
                if (address < min_va) {
                    min_va = address;
                }
                if (end > max_va) {
                    max_va = end;
                }
                region_mask |= CoarseRegionMask(address, size);
                return 0;
            }
            const u32 way = (set[0].tick < tick) ? 0u : ((set[1].tick < tick) ? 1u : (dedup_victim ^= 1u));
            set[way] = {first, last, tick, tier};
        }
        u64 count = 0;
        if (tier == 0u) {
            for (u64 g = first; g <= last; ++g) {
                Raise(small[Slot(g, SmallBits)], tick);
                ++count;
            }
            for (u64 g = address >> LargeShift; g <= (end - 1) >> LargeShift; ++g) {
                Raise(small_summary[Slot(g, LargeBits)], tick);
                ++count;
            }
        } else if (tier == 1u) {
            for (u64 p = first; p <= last; ++p) {
                Raise(medium[Slot(p, MediumBits)], tick);
                ++count;
            }
            for (u64 g = address >> LargeShift; g <= (end - 1) >> LargeShift; ++g) {
                Raise(medium_summary[Slot(g, LargeBits)], tick);
                ++count;
            }
        } else {
            for (u64 g = first; g <= last; ++g) {
                Raise(large[Slot(g, LargeBits)], tick);
                ++count;
            }
        }
        // Update coarse 64-bit region summary (64 MiB regions) and [min_va, max_va) bounds.
        if (address < min_va) {
            min_va = address;
        }
        if (end > max_va) {
            max_va = end;
        }
        region_mask |= CoarseRegionMask(address, size);
        return count;
    }

    u64 NoteCoarse(VAddr address, u64 size, u64 tick) {
        if (size == 0) {
            return 0;
        }
        const VAddr end = address + size;
        const u64 first = address >> LargeShift;
        const u64 last = (end - 1) >> LargeShift;
        const u64 h = (first * 0x9E3779B97F4A7C15ull) ^ (last * 0xBF58476D1CE4E5B9ull);
        auto& set = dedup[(h >> 55) & DedupSetMask];
        if ((set[0].tick == tick && set[0].first == first && set[0].last == last &&
             set[0].tier == 2u) ||
            (set[1].tick == tick && set[1].first == first && set[1].last == last &&
             set[1].tier == 2u)) {
            if (address < min_va) {
                min_va = address;
            }
            if (end > max_va) {
                max_va = end;
            }
            region_mask |= CoarseRegionMask(address, size);
            return 0;
        }
        const u32 way = (set[0].tick < tick) ? 0u : ((set[1].tick < tick) ? 1u : (dedup_victim ^= 1u));
        set[way] = {first, last, tick, 2u};
        u64 count = 0;
        for (u64 g = first; g <= last; ++g) {
            Raise(large[Slot(g, LargeBits)], tick);
            ++count;
        }
        if (address < min_va) {
            min_va = address;
        }
        if (end > max_va) {
            max_va = end;
        }
        region_mask |= CoarseRegionMask(address, size);
        return count;
    }

    void FinishNoteBatch(u64 added_granules) {
        if (added_granules != 0) {
            generation.store(generation.load(std::memory_order_relaxed) + 1,
                             std::memory_order_release);
            granules.fetch_add(added_granules, std::memory_order_relaxed);
        }
    }

    static constexpr u32 CoarseShift = 26; ///< 64 MiB per bit in the 64-bit coarse region mask
    static u64 CoarseRegionMask(VAddr address, u64 size) noexcept {
        if (size == 0) {
            return 0;
        }
        const u64 first = address >> CoarseShift;
        const u64 last = (address + size - 1) >> CoarseShift;
        if (last - first >= 64u) {
            return ~0ull;
        }
        u64 mask = 0;
        for (u64 r = first; r <= last; ++r) {
            mask |= u64{1} << (r & 63u);
        }
        return mask;
    }

    VAddr min_va = ~VAddr{0};
    VAddr max_va = 0;
    u64 region_mask = 0;
    std::atomic<u64> generation{0};

    /// The newest tick above `done` noted over the range (0 when none).
    u64 Newest(VAddr address, u64 size, u64 done) const {
        const VAddr end = address + size;
        if (size == 0 || end <= min_va || address >= max_va ||
            (CoarseRegionMask(address, size) & region_mask) == 0) {
            return 0;
        }
        u64 newest = 0;
        for (u64 c = address >> LargeShift; c <= (end - 1) >> LargeShift; ++c) {
            const u64 slot = Slot(c, LargeBits);
            if (large[slot] > done) {
                newest = std::max(newest, large[slot]);
            }
            if (medium_summary[slot] > done) {
                const VAddr lo = std::max<u64>(address, c << LargeShift);
                const VAddr hi = std::min<u64>(end, (c + 1) << LargeShift);
                for (u64 p = lo >> MediumShift; p <= (hi - 1) >> MediumShift; ++p) {
                    const u64 tick = medium[Slot(p, MediumBits)];
                    if (tick > done) {
                        newest = std::max(newest, tick);
                    }
                }
            }
            if (small_summary[slot] > done) {
                const VAddr lo = std::max<u64>(address, c << LargeShift);
                const VAddr hi = std::min<u64>(end, (c + 1) << LargeShift);
                for (u64 g = lo >> SmallShift; g <= (hi - 1) >> SmallShift; ++g) {
                    const u64 tick = small[Slot(g, SmallBits)];
                    if (tick > done) {
                        newest = std::max(newest, tick);
                    }
                }
            }
        }
        return newest;
    }

    u64 NewestCoarse(VAddr address, u64 size, u64 done) const {
        const VAddr end = address + size;
        if (size == 0 || end <= min_va || address >= max_va ||
            (CoarseRegionMask(address, size) & region_mask) == 0) {
            return 0;
        }
        u64 newest = 0;
        for (u64 c = address >> LargeShift; c <= (end - 1) >> LargeShift; ++c) {
            const u64 tick = large[Slot(c, LargeBits)];
            if (tick > done) {
                newest = std::max(newest, tick);
            }
        }
        return newest;
    }
};

constexpr u64 RingSize = 1u << 15;

struct State {
    std::unique_ptr<Entry[]> ring = std::make_unique<Entry[]>(RingSize);
    std::atomic<u64> head{0};          ///< written by the recording thread only
    /// The newest tick handed to NoteDraw (before `head` becomes visible): a ring overflow raises
    /// `unknown_tick` to it, so a draw lost from the ring is never under-waited even if the ticks
    /// of the ring are not monotonic (the ring producer is one thread, but a second one would
    /// break the "oldest kept bounds the lost" rule).
    std::atomic<u64> max_noted{0};
    /// Writer side; the mutex only orders stage A (drained) and stage B handing it over.
    std::mutex mutex;
    u64 cursor = 0;
    Ranges ranges;
    /// The newest tick of a draw whose reads are unknown (unresolvable descriptor, a draw
    /// recorded off the sequencer, an entry overwritten before it was resolved): any write waits.
    std::atomic<u64> unknown_tick{0};
    // Statistics (per frame line).
    std::atomic<u64> checks{0}, waits{0}, wait_cycles{0}, resolved{0}, skipped{0}, unknown{0},
        lost{0}, vsharp{0}, worker{0}, probe_ok{0}, probe_bad{0}, unknown_skipped{0};
    /// Per-branch why a draw's reads could not be bounded (Unbounded).
    std::array<std::atomic<u64>, 6> unbounded{};
    /// A trap write that found the draw pipe busy: no queued read over its range at all, the
    /// newest queued read already finished (a later unrecorded draw may still read it), and the
    /// ones BB_READY_WAIT_PIPE flushed first (diagnostic of the early return).
    std::atomic<u64> no_tick_pipe{0}, stale_tick_pipe{0}, pipe_flushed{0};
    /// Serializes the ring write. The ring is written by stage B's recording thread and by a
    /// BB_GAME_VK_DIRECT flush on the GPU thread: D1 spans are logged when the flush records them
    /// (their tick is that submission's), and an explicit BB_DRAW_PIPE=1 beside D1 keeps stage B
    /// alive for the spans D1 refuses. Uncontended in the default single-producer modes.
    std::mutex note_mutex;
    u32 logged = 0;

    /// Batch-local 4 KiB mapped-page cache for descriptor-table reads under `mutex`.
    struct BatchMappedCache {
        const BineGuestMemoryOps* mem = nullptr;
        const volatile u64* gen_ptr = nullptr;
        u64 generation = 1; // odd = invalid
        bool gen_valid = false;
        static constexpr unsigned kPageSlots = 512u;
        std::array<uintptr_t, kPageSlots> pages{};

        void BeginBatch() noexcept {
            mem = BineHost::GuestMemory();
            gen_ptr = mem && mem->memory_generation ? mem->memory_generation() : nullptr;
            if (!gen_ptr) {
                gen_valid = false;
                pages.fill(~uintptr_t(0));
                return;
            }
            const u64 g = __atomic_load_n(gen_ptr, __ATOMIC_ACQUIRE);
            if (!gen_valid || g != generation || (g & 1u) != 0) {
                generation = g;
                gen_valid = (g & 1u) == 0;
                pages.fill(~uintptr_t(0));
            }
        }

        bool IsMapped(u64 lo, u32 bytes) noexcept {
            if (bytes == 0) {
                return true;
            }
            const uintptr_t page = lo & ~uintptr_t(0xFFF);
            const uintptr_t end_page = (lo + bytes - 1) & ~uintptr_t(0xFFF);
            if (!gen_valid || end_page != page) {
                return mem && mem->is_mapped && mem->is_mapped(lo, bytes) != 0;
            }
            const unsigned slot = unsigned(((page >> 12) ^ (page >> 21)) & (kPageSlots - 1u));
            if (pages[slot] == page) {
                return true;
            }
            if (!mem || !mem->is_mapped || !mem->is_mapped(lo, bytes)) {
                return false;
            }
            pages[slot] = page;
            return true;
        }
    };

    struct CleanCacheEntry {
        VAddr addr = 0;
        u64 size = 0;
        u64 verified_cursor = 0;
    };
    std::atomic<u64> evicted_tick{0};
    u64 active_tail = 0;
    std::array<CleanCacheEntry, 16> clean_cache{};
    u32 clean_cache_next = 0;
    BatchMappedCache mapped_cache;
    std::vector<Entry> resolve_scratch;
    std::vector<Entry> refine_scratch;

    // BB_V2_READY_CHUNK_TICKS=1: flat 16M-slot 64 KiB chunk read-tick table (`[0, 1 TiB)`) +
    // lock-free fine-range ring used only on the rare (`<0.01%`) `newest > refreshed_done` path.
    static constexpr u64 kChunkShift = 16u;
    static constexpr u64 kChunkLimit = 1ull << 40;
    static constexpr u64 kChunkSlots = kChunkLimit >> kChunkShift; // 1 << 24 = 16,777,216
    static constexpr u64 kFineRingSize = 1ull << 15;               // 32,768 fine ranges
    static constexpr u64 kLargeRangeLimit = u64{4} << 30;          // up to 4 GiB tracked precisely
    static constexpr u32 kLargeRangeSlots = 64u;

    struct FineSpan {
        std::atomic<u64> tick{0};
        std::atomic<VAddr> addr{0};
        std::atomic<u64> size{0};
    };

    std::atomic<u64> chunk_atomic_updates{0};
    std::atomic<u64>* chunk_read_tick = nullptr;
    std::once_flag chunk_table_once{};
    std::unique_ptr<FineSpan[]> fine_ring = std::make_unique<FineSpan[]>(kFineRingSize);
    std::atomic<u64> fine_head{0};
    std::atomic<u64> evicted_fine_tick{0};
    std::atomic<u64> fine_demand_until{0};
    std::array<FineSpan, kLargeRangeSlots> large_ranges{};
    std::atomic<u64> large_max_tick{0};
    std::atomic<u64> evicted_large_tick{0};

    std::atomic<u64>* EnsureChunkTable() noexcept {
        std::call_once(chunk_table_once, [this]() noexcept {
            const size_t bytes = size_t(kChunkSlots) * sizeof(std::atomic<u64>);
#ifndef _WIN32
            void* mem = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                               MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
            if (mem != MAP_FAILED) {
                chunk_read_tick = static_cast<std::atomic<u64>*>(mem);
            }
#else
            chunk_read_tick = static_cast<std::atomic<u64>*>(std::calloc(kChunkSlots, sizeof(u64)));
#endif
        });
        return chunk_read_tick;
    }
};

/// Why NoteEntry could not bound a draw's reads (diagnostics: the first branch that failed).
enum class Unbounded : u32 {
    Stage,      ///< a stage the Ready read enumeration does not know
    Root,       ///< an SRT root pointer or length missing from the user data
    Constants,  ///< a constants descriptor's root missing
    Resolve,    ///< a storage V# the bind tables could not resolve
    Large,      ///< a storage range above MaxRangeBytes
    VertexPull, ///< BB_V2_READY_VERTEX_PULL could not bound a pulled attribute
    Count,
};
static_assert(u32(Unbounded::Count) == 6);

State& GetState() {
    static State* state = new State;
    return *state;
}

void RaiseUnknown(State& s, u64 tick) {
    u64 seen = s.unknown_tick.load(std::memory_order_relaxed);
    while (seen < tick && !s.unknown_tick.compare_exchange_weak(seen, tick, std::memory_order_relaxed)) {
    }
}

/// Counts one unresolvable read and returns false (NoteEntry's failure).
bool NoteUnbounded(State* s, Unbounded why) {
    if (s != nullptr) {
        s->unbounded[u32(why)].fetch_add(1, std::memory_order_relaxed);
    }
    return false;
}

inline void RaiseAtomicMaxRelease(std::atomic<u64>& target, u64 val) noexcept {
    u64 prev = target.load(std::memory_order_relaxed);
    if (prev >= val) {
        return;
    }
    while (prev < val &&
           !target.compare_exchange_weak(prev, val, std::memory_order_acq_rel,
                                         std::memory_order_relaxed)) {
    }
}

/// Computes 40-bit base VA and 64-bit byte span (`u64(num_records) * u64(stride)`) without 32-bit wrap.
inline void ComputeVSharpByteSpan(const u32* words, VAddr& out_base, u64& out_size) noexcept {
    out_base = u64(words[0]) | (u64(words[1] & 0xFFu) << 32);
    const u32 stride = (words[1] >> 16) & 0x3FFFu;
    out_size = stride == 0u ? u64(words[2]) : (u64(words[2]) * u64(stride));
}

/// Heap-allocated per-thread 16-slot `(chunk, tick)` filter + 32-slot fine-span dedup + mapped cache.
/// TLS footprint: 8 bytes (`unique_ptr` pointer).
struct ChunkNoteThreadFilter {
    static constexpr size_t kChunkCacheSize = 1024;
    static constexpr size_t kSpanCacheSize = 2048;
    static constexpr size_t kDrawCacheSize = 64;

    struct ChunkSlot {
        u64 chunk = ~0ull;
        u64 tick = 0;
    };
    struct SpanSlot {
        VAddr addr = ~VAddr{0};
        u64 size = 0;
        u64 tick = 0;
    };
    struct DrawSlot {
        const Pipeline* pipeline = nullptr;
        u64 tick = 0;
        u64 cpu_epoch = 0;
        std::array<u32, 16> vs_ud{};
        std::array<u32, 16> ps_ud{};
        std::array<u16, 5> ce_mask{};
        bool inc_vi = false;
    };
    std::array<ChunkSlot, kChunkCacheSize> chunks{};
    std::array<SpanSlot, kSpanCacheSize> spans{};
    std::array<DrawSlot, kDrawCacheSize> draw_cache{};
    State::BatchMappedCache mapped_cache{};
    u64 known_evicted_fine_tick = 0;
    const Pipeline* last_pipeline = nullptr;
    u64 last_tick = 0;
    u64 last_cpu_epoch = 0;
    std::array<u32, 16> last_vs_ud{};
    std::array<u32, 16> last_ps_ud{};
    std::array<u16, 5> last_ce_mask{};
    bool last_inc_vi = false;

    void Clear() noexcept {
        for (auto& c : chunks) {
            c = ChunkSlot{};
        }
        for (auto& sp : spans) {
            sp = SpanSlot{};
        }
        for (auto& d : draw_cache) {
            d = DrawSlot{};
        }
        known_evicted_fine_tick = 0;
        last_pipeline = nullptr;
        last_tick = 0;
    }
};

struct BatchNoteCounters {
    u64 resolved = 0;
    u64 vsharp = 0;
    u64 unknown = 0;
    u64 chunk_updates = 0;
    bool noted_any = false;
};

[[nodiscard]] bool NoteBatchOptEnabled() noexcept {
    static const bool on = !bb_env_off("BB_V2_READY_NOTE_BATCH_OPT");
    return on;
}

[[nodiscard]] bool FineRingLazyEnabled() noexcept {
    static const bool on = !bb_env_off("BB_V2_READY_FINE_RING_LAZY");
    return on;
}

[[nodiscard]] bool LargeRangesEnabled() noexcept {
    static std::atomic<u64> cached_state{0};
    const u32 ep = bb_env_cache_epoch();
    const u64 cur = cached_state.load(std::memory_order_relaxed);
    if (static_cast<u32>(cur >> 32) == ep && (cur & 2ull) != 0ull) {
        return (cur & 1ull) != 0ull;
    }
    const bool on = !bb_env_off("BB_V2_READY_LARGE_RANGES");
    cached_state.store((u64(ep) << 32) | 2ull | (on ? 1ull : 0ull), std::memory_order_relaxed);
    return on;
}

/// Clamps sentinel V# spans (`num_records * stride > 4 GiB`, e.g. `0xFFFFFFFF * 16`) to the
/// actually mapped guest range at `address`. Returns `0` when host clamp is unavailable or the
/// address is unmapped (preserving `Unbounded::Large` in standalone tests and invalid addresses).
inline u64 ClampSentinelLargeRange(VAddr address, u64 bytes) noexcept {
#ifndef BINE_TASK1_STANDALONE_TEST
    const BineGuestMemoryOps* const mem = BineHost::GuestMemory();
    if (mem != nullptr && mem->clamp_range != nullptr) {
        const u64 clamped = mem->clamp_range(address, bytes);
        if (clamped != 0ull && clamped <= State::kLargeRangeLimit) {
            return clamped;
        }
    }
#else
    (void)address;
    (void)bytes;
#endif
    return 0ull;
}

/// O(1) exact lock-free tracking for large buffers (`16 MiB < bytes <= 4 GiB`) so they do not
/// trigger global `Unbounded::Large` -> `unknown_tick` waits on unrelated CPU writes.
bool NoteLargeRange(State& s, VAddr address, u64 bytes, u64 tick) noexcept {
    if (bytes == 0u || address == 0u) {
        return true;
    }
    if (bytes > State::kLargeRangeLimit || bytes > ~u64{0} - address) {
        const u64 clamped = ClampSentinelLargeRange(address, bytes);
        if (clamped == 0ull || clamped > ~u64{0} - address) {
            return NoteUnbounded(&s, Unbounded::Large);
        }
        bytes = clamped;
    }
    u32 victim_idx = 0u;
    u64 victim_tick = ~u64{0};
    for (u32 i = 0u; i < State::kLargeRangeSlots; ++i) {
        auto& lr = s.large_ranges[i];
        const u64 lt = lr.tick.load(std::memory_order_relaxed);
        if (lt != 0ull && lr.addr.load(std::memory_order_relaxed) == address &&
            lr.size.load(std::memory_order_relaxed) == bytes) {
            if (lt < tick) {
                lr.tick.store(tick, std::memory_order_release);
            }
            RaiseAtomicMaxRelease(s.large_max_tick, tick);
            return true;
        }
        if (lt < victim_tick) {
            victim_tick = lt;
            victim_idx = i;
        }
    }
    auto& lr = s.large_ranges[victim_idx];
    if (victim_tick != 0ull) {
        RaiseAtomicMaxRelease(s.evicted_large_tick, victim_tick);
    }
    lr.tick.store(0ull, std::memory_order_relaxed);
    lr.addr.store(address, std::memory_order_relaxed);
    lr.size.store(bytes, std::memory_order_relaxed);
    lr.tick.store(tick, std::memory_order_release);
    RaiseAtomicMaxRelease(s.large_max_tick, tick);
    return true;
}

u64 NewestOverLargeRanges(const State& s, VAddr address, u64 size, u64 done) noexcept {
    const u64 lmax = s.large_max_tick.load(std::memory_order_acquire);
    if (lmax <= done) {
        return 0ull;
    }
    const u64 ev = s.evicted_large_tick.load(std::memory_order_acquire);
    u64 newest = (ev > done) ? ev : 0ull;
    const VAddr end = (size > ~VAddr{0} - address) ? ~VAddr{0} : (address + size);
    for (u32 i = 0u; i < State::kLargeRangeSlots; ++i) {
        const auto& lr = s.large_ranges[i];
        const u64 t1 = lr.tick.load(std::memory_order_acquire);
        if (t1 == 0ull) {
            // Empty slot (addr == 0) vs mid-write by producer (addr != 0 -> stay conservative).
            if (lr.addr.load(std::memory_order_relaxed) != 0u) {
                newest = std::max(newest, lmax);
                break;
            }
            continue;
        }
        if (t1 <= done || t1 <= newest) {
            continue;
        }
        const VAddr la = lr.addr.load(std::memory_order_relaxed);
        const u64 ls = lr.size.load(std::memory_order_relaxed);
        const u64 t2 = lr.tick.load(std::memory_order_acquire);
        if (t1 != t2) {
            newest = std::max(newest, lmax);
            break;
        }
        if (ls != 0u && la < end && address < la + ls) {
            newest = std::max(newest, t1);
        }
    }
    return newest;
}

ChunkNoteThreadFilter& GetChunkNoteThreadFilter() {
    static thread_local std::unique_ptr<ChunkNoteThreadFilter> tls_filter;
    if (!tls_filter) {
        tls_filter = std::make_unique<ChunkNoteThreadFilter>();
    }
    return *tls_filter;
}

inline bool NoteChunkReadRangeNoFine(State& s, ChunkNoteThreadFilter& flt, VAddr address,
                                     u64 bytes, u64 tick, std::atomic<u64>* table,
                                     BatchNoteCounters* batch) noexcept {
    if (bytes == 0u || address == 0u) {
        return true;
    }
    if (bytes > MaxRangeBytes) {
        if (LargeRangesEnabled()) {
            return NoteLargeRange(s, address, bytes, tick);
        }
        return NoteUnbounded(&s, Unbounded::Large);
    }
    if (address >= State::kChunkLimit || bytes > State::kChunkLimit - address || table == nullptr) {
        return false;
    }
    constexpr size_t kChunkMask = ChunkNoteThreadFilter::kChunkCacheSize - 1u;
    const u64 c0 = address >> State::kChunkShift;
    const u64 c1 = (address + bytes - 1ull) >> State::kChunkShift;
    if (c0 == c1) {
        const size_t c_idx = static_cast<size_t>((c0 ^ (c0 >> 6)) & kChunkMask);
        auto& c_slot = flt.chunks[c_idx];
        if (c_slot.chunk == c0 && c_slot.tick >= tick) {
            return true;
        }
        c_slot = {c0, tick};
        if (table[c0].load(std::memory_order_relaxed) < tick) {
            // Single-producer on bb:GpuComm (InPassWorker() returned early in NoteDrawsBatch):
            // release store avoids ~900k lock cmpxchg/s while keeping full acquire visibility.
            table[c0].store(tick, std::memory_order_release);
            ++batch->chunk_updates;
        }
        return true;
    }
    for (u64 c = c0; c <= c1; ++c) {
        const size_t c_idx = static_cast<size_t>((c ^ (c >> 6)) & kChunkMask);
        auto& c_slot = flt.chunks[c_idx];
        if (c_slot.chunk == c && c_slot.tick >= tick) {
            continue;
        }
        c_slot = {c, tick};
        if (table[c].load(std::memory_order_relaxed) < tick) {
            table[c].store(tick, std::memory_order_release);
            ++batch->chunk_updates;
        }
    }
    return true;
}

bool NoteChunkReadRange(State& s, ChunkNoteThreadFilter& flt, VAddr address, u64 bytes,
                        u64 tick, std::atomic<u64>* table_override = nullptr,
                        BatchNoteCounters* batch = nullptr) noexcept {
    if (bytes == 0u || address == 0u) {
        return true;
    }
    if (bytes > MaxRangeBytes) {
        if (LargeRangesEnabled()) {
            return NoteLargeRange(s, address, bytes, tick);
        }
        return NoteUnbounded(&s, Unbounded::Large);
    }
    if (address >= State::kChunkLimit || bytes > State::kChunkLimit - address) {
        return false;
    }
    auto* const table = table_override != nullptr ? table_override : s.EnsureChunkTable();
    if (table == nullptr) {
        return false;
    }

    // Deduplicate fine-span publication per `(address, bytes, tick)` on this thread.
    // When `BB_V2_READY_FINE_RING_LAZY=1`, skip high-rate `fine_ring` publication once the ring
    // has warmed up unless a recent `NewestOver` slow path actually demanded sub-chunk refinement.
    const bool batch_opt = NoteBatchOptEnabled();
    const bool want_fine =
        !FineRingLazyEnabled() ||
        tick <= s.fine_demand_until.load(std::memory_order_relaxed) ||
        s.fine_head.load(std::memory_order_relaxed) < (State::kFineRingSize / 4u);
    if (want_fine) {
        const size_t span_mask =
            batch_opt ? (ChunkNoteThreadFilter::kSpanCacheSize - 1u) : 127u;
        const size_t sp_idx =
            static_cast<size_t>(((address >> 4) ^ (address >> 16) ^ bytes) & span_mask);
        auto& sp_slot = flt.spans[sp_idx];
        if (sp_slot.tick == tick && sp_slot.addr == address && sp_slot.size == bytes) {
            if (batch_opt) {
                // Both fine_ring and chunk table [c0..c1] were already published for this (addr, bytes, tick).
                return true;
            }
        } else {
            sp_slot = {address, bytes, tick};
            const u64 fidx = s.fine_head.fetch_add(1ull, std::memory_order_relaxed);
            auto& fe = s.fine_ring[fidx & (State::kFineRingSize - 1ull)];
            if (fidx >= State::kFineRingSize) {
                const u64 old_tick = fe.tick.load(std::memory_order_relaxed);
                if (old_tick > flt.known_evicted_fine_tick) {
                    RaiseAtomicMaxRelease(s.evicted_fine_tick, old_tick);
                    flt.known_evicted_fine_tick = old_tick;
                }
            }
            // Temporarily mark slot invalid (`tick = 0`) while writing `(addr, size)`, then publish `tick`:
            fe.tick.store(0ull, std::memory_order_relaxed);
            fe.addr.store(address, std::memory_order_relaxed);
            fe.size.store(bytes, std::memory_order_relaxed);
            fe.tick.store(tick, std::memory_order_release);
        }
    } else if (tick > flt.known_evicted_fine_tick) {
        RaiseAtomicMaxRelease(s.evicted_fine_tick, tick);
        flt.known_evicted_fine_tick = tick;
    }

    const size_t chunk_mask =
        batch_opt ? (ChunkNoteThreadFilter::kChunkCacheSize - 1u) : 63u;
    const u64 c0 = address >> State::kChunkShift;
    const u64 c1 = (address + bytes - 1ull) >> State::kChunkShift;
    for (u64 c = c0; c <= c1; ++c) {
        const size_t c_idx = static_cast<size_t>((c ^ (c >> 6)) & chunk_mask);
        auto& c_slot = flt.chunks[c_idx];
        if (c_slot.chunk == c && c_slot.tick >= tick) {
            continue;
        }
        c_slot = {c, tick};
        if (table[c].load(std::memory_order_relaxed) < tick) {
            RaiseAtomicMaxRelease(table[c], tick);
            if (batch != nullptr) {
                ++batch->chunk_updates;
            } else {
                s.chunk_atomic_updates.fetch_add(1ull, std::memory_order_relaxed);
            }
        }
    }
    return true;
}

u64 NewestOverChunkTicksCore(State& s, u64 known_done, u64 (*refresh_fn)(void*) noexcept,
                             void* refresh_ctx,
                             bool (*any_ready_backed_fn)(VAddr, u64) noexcept,
                             bool unknown_scoped, VAddr address, u64 size) noexcept {
    s.checks.fetch_add(1, std::memory_order_relaxed);
    if (size == 0u) {
        return 0u;
    }

    const auto* const table = s.EnsureChunkTable();
    u64 chunk_newest = 0u;
    if (table != nullptr && address < State::kChunkLimit) {
        const u64 clamped = std::min<u64>(size, State::kChunkLimit - address);
        const u64 c0 = address >> State::kChunkShift;
        const u64 c1 = (address + clamped - 1ull) >> State::kChunkShift;
        for (u64 c = c0; c <= c1; ++c) {
            const u64 t = table[c].load(std::memory_order_acquire);
            if (t > chunk_newest) {
                chunk_newest = t;
            }
        }
    }

    const u64 large_newest =
        LargeRangesEnabled() ? NewestOverLargeRanges(s, address, size, known_done) : 0ull;
    const u64 unk = s.unknown_tick.load(std::memory_order_acquire);
    const bool check_unk = (unk > known_done);
    bool unk_applies = true;
    if (check_unk && unknown_scoped && any_ready_backed_fn != nullptr) {
        unk_applies = any_ready_backed_fn(address, size);
    }
    const u64 effective_unk = (check_unk && unk_applies) ? unk : 0u;
    const u64 coarse_newest = std::max(std::max(chunk_newest, effective_unk), large_newest);

    // Lock-free ~5 ns fast path: no semaphore Refresh() ioctl, no mutex!
    if (coarse_newest <= known_done) {
        if (unk > known_done && !unk_applies) {
            s.unknown_skipped.fetch_add(1, std::memory_order_relaxed);
        }
        return 0u;
    }

    // Rare slow path (`newest > known_done`): refresh GPU timeline counter once.
    const u64 refreshed_done =
        refresh_fn != nullptr ? std::max(known_done, refresh_fn(refresh_ctx)) : known_done;
    if (coarse_newest <= refreshed_done) {
        return 0u;
    }

    u64 final_unk = 0u;
    if (unk > refreshed_done) {
        if (unknown_scoped && any_ready_backed_fn != nullptr && !check_unk) {
            unk_applies = any_ready_backed_fn(address, size);
        }
        if (unk_applies) {
            final_unk = unk;
        } else {
            s.unknown_skipped.fetch_add(1, std::memory_order_relaxed);
        }
    }
    const u64 exact_non_chunk =
        std::max<u64>(final_unk, large_newest > refreshed_done ? large_newest : u64{0});

    if (chunk_newest <= refreshed_done || address >= State::kChunkLimit ||
        size > State::kChunkLimit - address) {
        const u64 out = (address >= State::kChunkLimit || size > State::kChunkLimit - address)
                            ? std::max(chunk_newest, exact_non_chunk)
                            : exact_non_chunk;
        return out > refreshed_done ? out : 0u;
    }

    // Refine `chunk_newest` against `fine_ring` if no active fine entry was evicted, eliminating
    // false waits on unrelated neighbor writes sharing the same 64 KiB chunk.
    if (FineRingLazyEnabled()) {
        RaiseAtomicMaxRelease(s.fine_demand_until, chunk_newest + 128ull);
    }
    u64 refined_chunk = chunk_newest;
    if (s.evicted_fine_tick.load(std::memory_order_acquire) <= refreshed_done) {
        const u64 fhead = s.fine_head.load(std::memory_order_acquire);
        const u64 fstart = fhead > State::kFineRingSize ? (fhead - State::kFineRingSize) : 0ull;
        const VAddr end = address + size;
        u64 exact = 0u;
        bool race_evicted = false;
        for (u64 idx = fstart; idx < fhead; ++idx) {
            const auto& fe = s.fine_ring[idx & (State::kFineRingSize - 1ull)];
            const u64 ft1 = fe.tick.load(std::memory_order_acquire);
            if (ft1 == 0ull) {
                // Slot is mid-write by a concurrent producer: stay conservative with `chunk_newest`.
                race_evicted = true;
                break;
            }
            if (ft1 <= refreshed_done || ft1 <= exact) {
                continue;
            }
            const VAddr fa = fe.addr.load(std::memory_order_relaxed);
            const u64 fs = fe.size.load(std::memory_order_relaxed);
            const u64 ft2 = fe.tick.load(std::memory_order_acquire);
            if (ft1 != ft2) {
                // Slot wrapped concurrently during scan: stay conservative with `chunk_newest`.
                race_evicted = true;
                break;
            }
            if (fs != 0u && fa < end && address < fa + fs) {
                exact = std::max(exact, ft1);
            }
        }
        if (!race_evicted &&
            s.evicted_fine_tick.load(std::memory_order_acquire) <= refreshed_done) {
            refined_chunk = exact;
        }
    }

    const u64 res = std::max(refined_chunk, exact_non_chunk);
    return res > refreshed_done ? res : 0u;
}

} // namespace

#ifndef BINE_TASK1_STANDALONE_TEST
namespace {
template <typename OnRange>
bool ForEachEntryRead(State* s, const Pipeline& pipeline, const std::array<u32, 16>& vs_ud,
                      const std::array<u32, 16>& ps_ud, const std::array<std::array<u32, 16>, 3>& aux_ud,
                      const std::array<u16, 5>& ce_redirected_mask, bool include_vertex_inputs,
                      OnRange&& on_range) {
    for (const auto* stage : pipeline.GetStages()) {
        if (!stage) {
            continue;
        }
        const bool vertex = stage->sw_stage == Shader::SwStage::Vertex;
        std::span<const u32> ud;
        switch (stage->sw_stage) {
        case Shader::SwStage::Vertex:
            ud = vs_ud;
            break;
        case Shader::SwStage::Fragment:
            ud = ps_ud;
            break;
        case Shader::SwStage::TessellationControl:
            ud = aux_ud[0];
            break;
        case Shader::SwStage::TessellationEval:
            ud = aux_ud[1];
            break;
        case Shader::SwStage::Geometry:
            ud = aux_ud[2];
            break;
        default:
            return NoteUnbounded(s, Unbounded::Stage);
        }
        const u32 st = u32(stage->sw_stage);
        const u16 ce_redir =
            (!ShaderV2::ReadyVerifyWanted() && st < ce_redirected_mask.size())
                ? ce_redirected_mask[st]
                : 0;
        const auto& summary = pipeline.GetV2StageSummary(st);
        const u32 mask = u32(pipeline.ReadyRootMask(st)) | summary.pending_read_mask;
        const auto root_bytes = pipeline.ReadyRootBytes(st);
        for (u32 root = 0; root < 16; ++root) {
            if ((mask & (1u << root)) == 0 || (ce_redir & (1u << root)) != 0) {
                continue;
            }
            const u32 bytes = std::max(root < root_bytes.size() ? root_bytes[root] : 0u,
                                       root < summary.pending_read_bytes.size()
                                           ? summary.pending_read_bytes[root] : 0u);
            if (root + 1 >= ud.size() || bytes == 0) {
                return NoteUnbounded(s, Unbounded::Root);
            }
            const VAddr address = u64(ud[root]) | (u64(ud[root + 1] & 0xFFFFu) << 32);
            if (address != 0 && !on_range(address, bytes, false)) {
                return true;
            }
        }
        for (const auto& desc : pipeline.V2Descriptors(st)) {
            if (desc.kind == ShaderV2::DescriptorKind::Constants) {
                const u32 root = desc.source[0];
                if (root < 16 && (ce_redir & (1u << root)) != 0) {
                    continue;
                }
                if (root + 1 >= ud.size()) {
                    return NoteUnbounded(s, Unbounded::Constants);
                }
                const VAddr address = u64(ud[root]) | (u64(ud[root + 1] & 0xFFFFu) << 32);
                const u64 bytes = u64(desc.immediate[0]) + u64(desc.dwords) * 4;
                if (address != 0 && bytes != 0 && !on_range(address, bytes, false)) {
                    return true;
                }
                continue;
            }
            if (desc.kind != ShaderV2::DescriptorKind::StorageBuffer) {
                continue; // images and samplers are read from the texture cache's copies
            }
            std::array<u32, 8> words{};
            if (desc.dwords < 3 || !V2BindTables::Resolve(desc, ud, words)) {
                return NoteUnbounded(s, Unbounded::Resolve);
            }
            // As the module computes it (ReadyLoad): a 40-bit base, Gcn::Buffer::GetSize.
            VAddr base = 0;
            u64 size = 0;
            ComputeVSharpByteSpan(words.data(), base, size);
            if (base == 0 || size == 0) {
                continue;
            }
            const bool allow_large = LargeRangesEnabled() && ChunkTicksEnabled();
            const u64 sb_max_bytes = allow_large ? State::kLargeRangeLimit : MaxRangeBytes;
            if (size > sb_max_bytes) {
                const u64 clamped = allow_large ? ClampSentinelLargeRange(base, size) : 0ull;
                if (clamped == 0ull) {
                    return NoteUnbounded(s, Unbounded::Large);
                }
                size = clamped;
            }
            if (!on_range(base, size, true)) {
                return true;
            }
        }
        // BB_V2_READY_VERTEX_PULL (and D1 HW-VFETCH): the vertex data the module or hardware
        // vertex input loads directly from guest memory (its V# tables are roots above).
        if (vertex) {
            struct VertexCtx {
                std::remove_reference_t<OnRange>* on_range;
                bool stopped;
            } vctx{&on_range, false};
            const bool ok = V2VertexPull::NoteReads(
                pipeline, ud,
                [](void* p, VAddr address, u64 bytes) -> bool {
                    auto* c = static_cast<VertexCtx*>(p);
                    if (!(*c->on_range)(address, bytes, false)) {
                        c->stopped = true;
                        return false;
                    }
                    return true;
                },
                &vctx, include_vertex_inputs);
            if (vctx.stopped) {
                return true;
            }
            if (!ok) {
                return NoteUnbounded(s, Unbounded::VertexPull);
            }
        }
    }
    return true;
}

/// Notes one draw's reads: the SRT roots its S_LOADs read (bounded by V2Ready::RootSpans at
/// compile time) and the raw V# buffers of its plan, resolved from the same user data and tables
/// the GPU will read. False when a read cannot be bounded. `probe` is the last range noted (the
/// self-check looks it up again), `sharp` says a V# buffer was among them.
bool NoteEntry(State& s, const Entry& e, VAddr& probe, bool& sharp, u64& granules_added) {
    Ranges& ranges = s.ranges;
    return ForEachEntryRead(&s, *e.pipeline, e.vs_ud, e.ps_ud, e.aux_ud, e.ce_redirected_mask,
                            e.include_vertex_inputs,
                            [&](VAddr address, u64 bytes, bool is_sharp) -> bool {
                                granules_added += ranges.Note(address, bytes, e.tick);
                                probe = address;
                                if (is_sharp) {
                                    sharp = true;
                                }
                                return true;
                            });
}

bool EntryCacheEnabled() noexcept {
    static const bool on = !bb_env_off("BB_V2_READY_ENTRY_CACHE");
    return on;
}

[[maybe_unused]] u64 HashEntryKey(const Pipeline* pipeline, const std::array<u32, 16>& vs_ud,
                 const std::array<u32, 16>& ps_ud, const std::array<u16, 5>& ce_redirected_mask,
                 bool include_vertex_inputs) noexcept {
    u64 h = u64(uintptr_t(pipeline)) * 0x9E3779B97F4A7C15ull;
    h ^= u64(include_vertex_inputs) << 63;
    for (u32 i = 0; i < 5; ++i) {
        h ^= u64(ce_redirected_mask[i]) << (i * 12);
    }
    for (u32 i = 0; i < 16; i += 2) {
        const u64 v = u64(vs_ud[i]) | (u64(vs_ud[i + 1]) << 32);
        const u64 p = u64(ps_ud[i]) | (u64(ps_ud[i + 1]) << 32);
        h = (h ^ v) * 0xBF58476D1CE4E5B9ull;
        h = (h ^ p) * 0x94D049BB133111EBull;
    }
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ull;
    h ^= h >> 27;
    return h;
}

template <typename OnRange, typename OnTableCheck>
bool ForEachEntryReadFast(State* s, State::BatchMappedCache* mapped_cache, const Pipeline& pipeline,
                          const std::array<u32, 16>& vs_ud, const std::array<u32, 16>& ps_ud,
                          const std::array<std::array<u32, 16>, 3>& aux_ud,
                          const std::array<u16, 5>& ce_redirected_mask, bool include_vertex_inputs,
                          OnRange&& on_range, OnTableCheck&& on_table_check) {
    const auto& plan = pipeline.GetReadyReadPlan();
    if (plan.always_unbounded) {
        return NoteUnbounded(s, Unbounded::Stage);
    }
    const bool ready_verify = ShaderV2::ReadyVerifyWanted();
    const std::span<const u32> ud_slots[5] = {vs_ud, ps_ud, aux_ud[0], aux_ud[1], aux_ud[2]};
    const u64 address_mask = BbContributors::OrbisVAddrMask();

    for (const auto& r : plan.roots) {
        const u16 ce_redir =
            (!ready_verify && r.sw_stage < ce_redirected_mask.size()) ? ce_redirected_mask[r.sw_stage]
                                                                      : 0;
        if ((ce_redir & (1u << r.root)) != 0) {
            continue;
        }
        const auto ud = ud_slots[r.ud_slot];
        if (u32(r.root) + 1u >= ud.size() || r.bytes == 0) {
            return NoteUnbounded(s, Unbounded::Root);
        }
        const VAddr address = u64(ud[r.root]) | (u64(ud[r.root + 1] & 0xFFFFu) << 32);
        if (address != 0 && !on_range(address, r.bytes, false)) {
            return true;
        }
    }

    for (const auto& c : plan.consts) {
        const u16 ce_redir =
            (!ready_verify && c.sw_stage < ce_redirected_mask.size()) ? ce_redirected_mask[c.sw_stage]
                                                                      : 0;
        if (c.root < 16 && (ce_redir & (1u << c.root)) != 0) {
            continue;
        }
        const auto ud = ud_slots[c.ud_slot];
        if (u32(c.root) + 1u >= ud.size()) {
            return NoteUnbounded(s, Unbounded::Constants);
        }
        const VAddr address = u64(ud[c.root]) | (u64(ud[c.root + 1] & 0xFFFFu) << 32);
        if (address != 0 && c.bytes != 0 && !on_range(address, c.bytes, false)) {
            return true;
        }
    }

    for (const auto& sb : plan.sbs) {
        const auto ud = ud_slots[sb.ud_slot];
        std::array<u32, 8> words{};
        if (mapped_cache != nullptr && sb.fast_bytes != 0) {
            const VAddr table =
                (u64(ud[sb.fast_root]) | (u64(ud[sb.fast_root + 1]) << 32)) & address_mask;
            if (table == 0) {
                return NoteUnbounded(s, Unbounded::Resolve);
            }
            const u64 lo = table + sb.fast_base_off;
            if (lo < table || !mapped_cache->IsMapped(lo, sb.fast_bytes)) {
                return NoteUnbounded(s, Unbounded::Resolve);
            }
            std::memcpy(words.data(), reinterpret_cast<const void*>(lo), 12);
            on_table_check(lo, words[0], words[1], words[2], sb.fast_bytes, true);
        } else {
            const auto& desc = pipeline.V2Descriptors(sb.sw_stage)[sb.desc_idx];
            if (desc.dwords < 3) {
                return NoteUnbounded(s, Unbounded::Resolve);
            }
            if (!V2BindTables::Resolve(desc, ud, words)) {
                return NoteUnbounded(s, Unbounded::Resolve);
            }
            on_table_check(0, 0, 0, 0, 0, false);
        }
        VAddr base = 0;
        u64 size = 0;
        ComputeVSharpByteSpan(words.data(), base, size);
        if (base == 0 || words[2] == 0 || size == 0) {
            continue;
        }
        const bool allow_large = LargeRangesEnabled() && ChunkTicksEnabled();
        const u64 sb_max_bytes = allow_large ? State::kLargeRangeLimit : MaxRangeBytes;
        if (size > sb_max_bytes) {
            const u64 clamped = allow_large ? ClampSentinelLargeRange(base, size) : 0ull;
            if (clamped == 0ull) {
                return NoteUnbounded(s, Unbounded::Large);
            }
            size = clamped;
        }
        if (!on_range(base, size, true)) {
            return true;
        }
    }

    if (plan.has_vertex_attrs && (pipeline.VertexPulled() || include_vertex_inputs)) {
        if (plan.vertex_always_unbounded) {
            return NoteUnbounded(s, Unbounded::VertexPull);
        }
        for (const auto& attr : plan.vertex_attrs) {
            const VAddr table =
                (u64(vs_ud[attr.sgpr_base]) | (u64(vs_ud[attr.sgpr_base + 1] & 0xFFFFu) << 32)) &
                address_mask;
            if (table == 0) {
                continue;
            }
            const VAddr word_addr = table + u64(attr.dword_offset) * 4;
            std::array<u32, 4> words{};
            if (mapped_cache != nullptr && mapped_cache->IsMapped(word_addr, 16)) {
                std::memcpy(words.data(), reinterpret_cast<const void*>(word_addr), 12);
                on_table_check(word_addr, words[0], words[1], words[2], 16, true);
            } else {
                V2BindTables::Snapshot(word_addr, 16, words);
                on_table_check(0, 0, 0, 0, 0, false);
            }
            const VAddr base = u64(words[0]) | (u64(words[1] & 0xFFu) << 32);
            const u64 stride = (words[1] >> 16) & 0x3FFFu;
            const u64 size = stride == 0 ? u64(words[2]) : u64(words[2]) * stride;
            if (base == 0 || words[2] == 0) {
                continue;
            }
            const u64 span = u64(attr.max_inst_offset) + size + 16;
            if (span > (256ull << 20)) {
                return NoteUnbounded(s, Unbounded::VertexPull);
            }
            if (!on_range(base, span, false)) {
                return true;
            }
        }
    }
    return true;
}

bool NoteEntryFast(State& s, const Entry& e, VAddr& probe, bool& sharp, u64& granules_added) {
    if (!EntryCacheEnabled()) {
        return NoteEntry(s, e, probe, sharp, granules_added);
    }
    Ranges& ranges = s.ranges;
    return ForEachEntryReadFast(
        &s, &s.mapped_cache, *e.pipeline, e.vs_ud, e.ps_ud, e.aux_ud, e.ce_redirected_mask,
        e.include_vertex_inputs,
        [&](VAddr address, u64 bytes, bool is_sharp) -> bool {
            granules_added += ranges.NoteCoarse(address, bytes, e.tick);
            probe = address;
            if (is_sharp) {
                sharp = true;
            }
            return true;
        },
        [](VAddr, u32, u32, u32, u8, bool) {});
}

} // namespace

bool RangesWanted() {
    // BB_PASS_POOL=stream records into segments submitted later: the tick a draw is noted with
    // is not proven to be the one that carries it, so that mode keeps Finish().
    static const bool on = !bb_env_off("BB_V2_READY_WRITE_WAIT") && !PassPool::StreamEnabled();
    return on;
}

bool PipeWaitWanted() {
    static const bool on = !bb_env_off("BB_READY_WAIT_PIPE");
    return on;
}

namespace {

/// A guest thread writing guest memory a queued Ready draw reads must not submit the draws
/// itself: the submission records into the sequencer's stream, and a Record there beside stage B's
/// is what corrupted the command chunk (Scheduler's ProducerScope reports it as "CONCURRENT
/// recording"). It asks the producer instead: stage A (bb:GpuComm, `SendLightCommand`: run between
/// packets, no drain of the draw pipe) puts one ordered task into the draw pipe after the packets
/// handed over before it; stage B runs the task, so the draws queued for the table are recorded
/// and go out in its submission, and the GPU runs them.
///
/// Requests are batched by number: one task covers every request issued before the task was
/// queued. A request issued after that snapshot (served < its number, `queued` cleared) is asked
/// for again by its waiter.
struct FlushRequests {
    std::mutex mutex;
    std::condition_variable_any cv;
    u64 issued = 0;         ///< requests handed out; `served` counts those a task covered
    u64 served = 0;
    bool queued = false;    ///< the task is asked for and has not run yet
    u64 requested_tick = 0; ///< newest tick a guest waits for (diagnostics)
    std::atomic<u64> requests{0};  ///< requests issued (the wait branch was taken)
    std::atomic<u64> tasks{0};     ///< flush tasks put into the draw pipe
    std::atomic<u64> flushes{0};   ///< tasks that ran and submitted (or finished)
    std::atomic<u64> watchdogs{0}; ///< 5 s reports of a wait that did not end
};

FlushRequests& GetFlushRequests() {
    static FlushRequests* requests = new FlushRequests;
    return *requests;
}

/// How often a guest write's wait for the producer reports what is stuck (diagnostics only: the
/// wait goes on; a timeout must never let the store through).
constexpr std::chrono::milliseconds GuestWaitWatchdog{5000};

/// Stage B, an ordered task: submit what the guests asked for after the draws queued before it.
/// The coarse rule (BB_V2_READY_WRITE_WAIT=0, the pass pool's stream mode) is Finish(), here too.
void ServeFlushTask(Rasterizer& rasterizer, const u8* data) {
    u64 target;
    std::memcpy(&target, data, sizeof(target));
    if (RangesWanted()) {
        rasterizer.Flush();
    } else {
        rasterizer.Finish();
    }
    FlushRequests& requests = GetFlushRequests();
    requests.flushes.fetch_add(1, std::memory_order_relaxed);
    {
        std::scoped_lock lk{requests.mutex};
        requests.served = std::max(requests.served, target);
        requests.queued = false;
        requests.requested_tick = 0;
    }
    requests.cv.notify_all();
}

/// Stage A (a light command): one task for every request issued so far. RunInOrder puts it after
/// the packets handed over before it (it drains the pipe and runs the task here without one).
void QueueFlushTask(Rasterizer& rasterizer) {
    FlushRequests& requests = GetFlushRequests();
    u64 target;
    {
        std::scoped_lock lk{requests.mutex};
        target = requests.issued;
    }
    requests.tasks.fetch_add(1, std::memory_order_relaxed);
    rasterizer.RunInOrder(&ServeFlushTask, &target, sizeof(target), BbToggle::PipelinedTasks,
                          false);
}

} // namespace

bool EntryOverlapsRange(const Pipeline& pipeline, const std::array<u32, 16>& vs_ud,
                        const std::array<u32, 16>& ps_ud, bool include_vertex_inputs,
                        const std::array<u16, 5>& ce_redirected_mask, VAddr address, u64 size) {
    if (size == 0) {
        return false;
    }
    std::array<std::array<u32, 16>, 3> aux_ud;
    if (pipeline.IsMultiStageReady()) {
        aux_ud = {};
        constexpr std::array<std::pair<Shader::SwStage, u32>, 3> kAuxMap{{
            {Shader::SwStage::TessellationControl, 0u},
            {Shader::SwStage::TessellationEval, 1u},
            {Shader::SwStage::Geometry, 2u},
        }};
        for (const auto& [sw, aux] : kAuxMap) {
            if (const Shader::Info* st = pipeline.GetStages()[u32(sw)]) {
                const auto src = st->UserData();
                std::copy_n(src.begin(), std::min(aux_ud[aux].size(), src.size()),
                            aux_ud[aux].begin());
            }
        }
    }
    const VAddr end = address + size;
    bool overlaps = false;
    const auto on_range = [&](VAddr r_addr, u64 r_size, bool) -> bool {
        if (r_size != 0 && r_addr < end && address < r_addr + r_size) {
            overlaps = true;
            return false;
        }
        return true;
    };
    const bool bounded =
        EntryCacheEnabled()
            ? ForEachEntryReadFast(nullptr, nullptr, pipeline, vs_ud, ps_ud, aux_ud,
                                   ce_redirected_mask, include_vertex_inputs, on_range,
                                   [](VAddr, u32, u32, u32, u8, bool) {})
            : ForEachEntryRead(nullptr, pipeline, vs_ud, ps_ud, aux_ud, ce_redirected_mask,
                               include_vertex_inputs, on_range);
    return overlaps || !bounded;
}

bool NoteBatchEnabled() noexcept {
    static const bool enabled = !bb_env_off("BB_V2_READY_NOTE_BATCH");
    return enabled;
}

namespace {

inline void PopulateRingEntryLocked(State& s, u64 slot_head, const Pipeline& pipeline,
                                    const std::array<u32, 16>& vs_ud,
                                    const std::array<u32, 16>& ps_ud, u64 tick,
                                    bool include_vertex_inputs,
                                    const std::array<u16, 5>& ce_redirected_mask,
                                    u64 cpu_epoch) {
    Entry& e = s.ring[slot_head & (RingSize - 1)];
    if (slot_head >= RingSize) {
        u64 ev = s.evicted_tick.load(std::memory_order_relaxed);
        while (ev < e.tick &&
               !s.evicted_tick.compare_exchange_weak(ev, e.tick, std::memory_order_release)) {
        }
    }
    e.tick = tick;
    e.note_cpu_epoch = cpu_epoch;
    e.pipeline = &pipeline;
    e.vs_ud = vs_ud;
    e.ps_ud = ps_ud;
    e.ce_redirected_mask = ce_redirected_mask;
    e.include_vertex_inputs = include_vertex_inputs;
    e.srt_epoch_valid = CaptureSrtRootsEpochSum(pipeline, vs_ud, ps_ud, e.srt_epoch_sum);
    if (pipeline.IsMultiStageReady()) {
        constexpr std::array<std::pair<Shader::SwStage, u32>, 3> kAuxMap{{
            {Shader::SwStage::TessellationControl, 0u},
            {Shader::SwStage::TessellationEval, 1u},
            {Shader::SwStage::Geometry, 2u},
        }};
        for (const auto& [sw, aux] : kAuxMap) {
            e.aux_ud[aux] = {};
            if (const Shader::Info* st = pipeline.GetStages()[u32(sw)]) {
                const auto src = st->UserData();
                std::copy_n(src.begin(), std::min(e.aux_ud[aux].size(), src.size()),
                            e.aux_ud[aux].begin());
            }
        }
    }
}

} // namespace

namespace {

void NoteDrawChunkTicksImpl(State& s, ChunkNoteThreadFilter& flt, const Pipeline& pipeline,
                            const std::array<u32, 16>& vs_ud, const std::array<u32, 16>& ps_ud,
                            u64 tick, bool include_vertex_inputs,
                            const std::array<u16, 5>& ce_redirected_mask,
                            u64 cpu_epoch, std::atomic<u64>* table_override = nullptr,
                            BatchNoteCounters* batch = nullptr, bool want_fine = true) {
    const bool batch_opt = NoteBatchOptEnabled();
    const bool multi_stage = pipeline.IsMultiStageReady();
    const size_t d_idx = ((reinterpret_cast<uintptr_t>(&pipeline) >> 6) ^
                          static_cast<size_t>(vs_ud[0]) ^ static_cast<size_t>(ps_ud[0])) &
                         (ChunkNoteThreadFilter::kDrawCacheSize - 1u);
    if (!multi_stage) {
        if (batch_opt) {
            const auto& ds = flt.draw_cache[d_idx];
            if (ds.pipeline == &pipeline && ds.tick == tick && ds.cpu_epoch == cpu_epoch &&
                ds.inc_vi == include_vertex_inputs && ds.ce_mask == ce_redirected_mask &&
                ds.vs_ud == vs_ud && ds.ps_ud == ps_ud) {
                return;
            }
        } else if (flt.last_pipeline == &pipeline && flt.last_tick == tick &&
                   flt.last_cpu_epoch == cpu_epoch && flt.last_inc_vi == include_vertex_inputs &&
                   flt.last_ce_mask == ce_redirected_mask && flt.last_vs_ud == vs_ud &&
                   flt.last_ps_ud == ps_ud) {
            return;
        }
    }
    static constexpr std::array<std::array<u32, 16>, 3> kEmptyAuxUd{};
    std::array<std::array<u32, 16>, 3> aux_ud_storage;
    const std::array<std::array<u32, 16>, 3>* aux_ud_ptr = &kEmptyAuxUd;
    if (multi_stage) {
        aux_ud_storage = {};
        constexpr std::array<std::pair<Shader::SwStage, u32>, 3> kAuxMap{{
            {Shader::SwStage::TessellationControl, 0u},
            {Shader::SwStage::TessellationEval, 1u},
            {Shader::SwStage::Geometry, 2u},
        }};
        for (const auto& [sw, aux] : kAuxMap) {
            if (const Shader::Info* st = pipeline.GetStages()[u32(sw)]) {
                const auto src = st->UserData();
                std::copy_n(src.begin(), std::min(aux_ud_storage[aux].size(), src.size()),
                            aux_ud_storage[aux].begin());
            }
        }
        aux_ud_ptr = &aux_ud_storage;
    }
    const auto& aux_ud = *aux_ud_ptr;
    if (batch != nullptr) {
        ++batch->resolved;
    } else {
        s.resolved.fetch_add(1, std::memory_order_relaxed);
    }
    bool sharp = false;
    bool overflow_range = false;
    const auto on_range = [&](VAddr addr, u64 bytes, bool is_sharp) -> bool {
        if (is_sharp) {
            sharp = true;
        }
        const bool ok = (!want_fine && batch != nullptr && table_override != nullptr)
                            ? NoteChunkReadRangeNoFine(s, flt, addr, bytes, tick, table_override,
                                                       batch)
                            : NoteChunkReadRange(s, flt, addr, bytes, tick, table_override, batch);
        if (!ok) {
            overflow_range = true;
            return false;
        }
        return true;
    };
    const auto on_table = [&](VAddr tbl_lo, u32, u32, u32, u8 tbl_bytes, bool used) {
        if (used && tbl_lo != 0u && tbl_bytes != 0u) {
            if (!want_fine && batch != nullptr && table_override != nullptr) {
                (void)NoteChunkReadRangeNoFine(s, flt, tbl_lo, tbl_bytes, tick, table_override,
                                               batch);
            } else {
                (void)NoteChunkReadRange(s, flt, tbl_lo, tbl_bytes, tick, table_override, batch);
            }
        }
    };
    const bool bounded =
        EntryCacheEnabled()
            ? ForEachEntryReadFast(&s, &flt.mapped_cache, pipeline, vs_ud, ps_ud, aux_ud,
                                   ce_redirected_mask, include_vertex_inputs, on_range, on_table)
            : ForEachEntryRead(&s, pipeline, vs_ud, ps_ud, aux_ud, ce_redirected_mask,
                               include_vertex_inputs, on_range);
    if (!bounded || overflow_range) {
        if (batch != nullptr) {
            ++batch->unknown;
        } else {
            s.unknown.fetch_add(1, std::memory_order_relaxed);
        }
        RaiseUnknown(s, tick);
        if (batch_opt && !multi_stage) {
            flt.draw_cache[d_idx].pipeline = nullptr;
        } else {
            flt.last_pipeline = nullptr;
        }
    } else {
        if (sharp) {
            if (batch != nullptr) {
                ++batch->vsharp;
            } else {
                s.vsharp.fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (!multi_stage) {
            if (batch_opt) {
                auto& ds = flt.draw_cache[d_idx];
                ds.pipeline = &pipeline;
                ds.tick = tick;
                ds.cpu_epoch = cpu_epoch;
                ds.inc_vi = include_vertex_inputs;
                ds.ce_mask = ce_redirected_mask;
                ds.vs_ud = vs_ud;
                ds.ps_ud = ps_ud;
            } else {
                flt.last_pipeline = &pipeline;
                flt.last_tick = tick;
                flt.last_cpu_epoch = cpu_epoch;
                flt.last_inc_vi = include_vertex_inputs;
                flt.last_ce_mask = ce_redirected_mask;
                flt.last_vs_ud = vs_ud;
                flt.last_ps_ud = ps_ud;
            }
        }
    }
    if (batch != nullptr) {
        batch->noted_any = true;
    } else {
        RaiseAtomicMaxRelease(s.max_noted, tick);
    }
}

} // namespace

void CollectDrawChunksIntoSpan(SpanChunkDedupSet& dedup, SpanDedupReadSummary& summary,
                               const Pipeline& pipeline, const std::array<u32, 16>& vs_ud,
                               const std::array<u32, 16>& ps_ud, bool include_vertex_inputs,
                               const std::array<u16, 5>& ce_redirected_mask) {
    summary.active = true;
    ++summary.total_draws;
    if (summary.has_unknown) {
        return;
    }
    const bool bounded_dedup = SpanDedupBoundedEnabled();
    u64 cpu_epoch = 0ull;
    u64 srt_sum = 0ull;
    bool srt_sum_ok = false;
    if (bounded_dedup && !pipeline.IsMultiStageReady()) {
        cpu_epoch = BbMem::LoadCpuChangeEpoch(std::memory_order_acquire);
        if (dedup.last_draw_valid && dedup.last_draw_pipeline == &pipeline &&
            dedup.last_draw_cpu_epoch == cpu_epoch &&
            dedup.last_draw_inc_vi == include_vertex_inputs &&
            dedup.last_draw_ce_mask == ce_redirected_mask &&
            dedup.last_draw_vs_ud == vs_ud && dedup.last_draw_ps_ud == ps_ud) {
            srt_sum_ok = CaptureSrtRootsEpochSum(pipeline, vs_ud, ps_ud, srt_sum);
            if (!dedup.last_draw_srt_epoch_valid ||
                (srt_sum_ok && srt_sum == dedup.last_draw_srt_epoch_sum)) {
                if (dedup.last_draw_sharp) {
                    ++summary.vsharp_draws;
                }
                ++dedup.skipped_draw_walks;
                return;
            }
        }
    }
    State& s = GetState();
    ChunkNoteThreadFilter& flt = GetChunkNoteThreadFilter();
    flt.mapped_cache.BeginBatch();
    static constexpr std::array<std::array<u32, 16>, 3> kEmptyAuxUd{};
    std::array<std::array<u32, 16>, 3> aux_ud_storage;
    const std::array<std::array<u32, 16>, 3>* aux_ud_ptr = &kEmptyAuxUd;
    if (pipeline.IsMultiStageReady()) {
        aux_ud_storage = {};
        constexpr std::array<std::pair<Shader::SwStage, u32>, 3> kAuxMap{{
            {Shader::SwStage::TessellationControl, 0u},
            {Shader::SwStage::TessellationEval, 1u},
            {Shader::SwStage::Geometry, 2u},
        }};
        for (const auto& [sw, aux] : kAuxMap) {
            if (const Shader::Info* st = pipeline.GetStages()[u32(sw)]) {
                const auto src = st->UserData();
                std::copy_n(src.begin(), std::min(aux_ud_storage[aux].size(), src.size()),
                            aux_ud_storage[aux].begin());
            }
        }
        aux_ud_ptr = &aux_ud_storage;
    }
    const auto& aux_ud = *aux_ud_ptr;
    bool sharp = false;
    const auto on_range = [&](VAddr addr, u64 bytes, bool is_sharp) -> bool {
        if (is_sharp) {
            sharp = true;
        }
        CollectRangeChunksIntoSpan(dedup, summary, addr, bytes, false);
        return !summary.has_unknown;
    };
    const auto on_table = [&](VAddr tbl_lo, u32, u32, u32, u8 tbl_bytes, bool used) {
        if (used && tbl_lo != 0u && tbl_bytes != 0u && !summary.has_unknown) {
            CollectRangeChunksIntoSpan(dedup, summary, tbl_lo, tbl_bytes, false);
        }
    };
    const bool bounded =
        EntryCacheEnabled()
            ? ForEachEntryReadFast(&s, &flt.mapped_cache, pipeline, vs_ud, ps_ud, aux_ud,
                                   ce_redirected_mask, include_vertex_inputs, on_range, on_table)
            : ForEachEntryRead(&s, pipeline, vs_ud, ps_ud, aux_ud, ce_redirected_mask,
                               include_vertex_inputs, on_range);
    if (!bounded || summary.has_unknown) {
        summary.has_unknown = true;
        dedup.last_draw_valid = false;
        dedup.last_draw_pipeline = nullptr;
    } else {
        if (sharp) {
            ++summary.vsharp_draws;
        }
        if (bounded_dedup && !pipeline.IsMultiStageReady()) {
            if (!srt_sum_ok) {
                srt_sum_ok = CaptureSrtRootsEpochSum(pipeline, vs_ud, ps_ud, srt_sum);
            }
            dedup.last_draw_valid = true;
            dedup.last_draw_pipeline = &pipeline;
            dedup.last_draw_cpu_epoch = cpu_epoch;
            dedup.last_draw_srt_epoch_valid = srt_sum_ok;
            dedup.last_draw_srt_epoch_sum = srt_sum;
            dedup.last_draw_inc_vi = include_vertex_inputs;
            dedup.last_draw_sharp = sharp;
            dedup.last_draw_ce_mask = ce_redirected_mask;
            dedup.last_draw_vs_ud = vs_ud;
            dedup.last_draw_ps_ud = ps_ud;
        }
    }
}

void NoteDraw(const Pipeline& pipeline, const std::array<u32, 16>& vs_ud,
              const std::array<u32, 16>& ps_ud, u64 tick, bool include_vertex_inputs,
              const std::array<u16, 5>& ce_redirected_mask) {
    if (V2Ready::Available()) {
        V2DirectBindless::SyncObservedEpochs(V2Ready::PublishedEpoch(),
                                             V2Ready::InvalidationEpoch(),
                                             V2DirectBindless::CurrentBindlessGen());
    }
    if (V2DirectBindless::FastEnabled()) {
        V2DirectBindless::FlushBatchHostWriteBarrier(V2Ready::GpuPrepScheduler(), tick);
    }
    if (!RangesWanted()) {
        return;
    }
    State& s = GetState();
    if (DrawPipe::InPassWorker()) {
        // A pass worker's draw is waited for whole: it must not write the ring.
        RaiseUnknown(s, tick);
        return;
    }
    if (ChunkTicksEnabled()) {
        const u64 cpu_epoch = BbMem::LoadCpuChangeEpoch(std::memory_order_acquire);
        ChunkNoteThreadFilter& flt = GetChunkNoteThreadFilter();
        flt.mapped_cache.BeginBatch();
        NoteDrawChunkTicksImpl(s, flt, pipeline, vs_ud, ps_ud, tick, include_vertex_inputs,
                               ce_redirected_mask, cpu_epoch);
        return;
    }
    const u64 cpu_epoch = BbMem::LoadCpuChangeEpoch(std::memory_order_acquire);
    std::scoped_lock note_lock{s.note_mutex};
    const u64 head = s.head.load(std::memory_order_relaxed);
    PopulateRingEntryLocked(s, head, pipeline, vs_ud, ps_ud, tick, include_vertex_inputs,
                            ce_redirected_mask, cpu_epoch);
    // Before the entry is published: a ring overflow raises `unknown` to the newest tick noted,
    // which must cover every entry it may have lost.
    u64 max = s.max_noted.load(std::memory_order_relaxed);
    while (max < tick && !s.max_noted.compare_exchange_weak(max, tick, std::memory_order_relaxed)) {
    }
    s.head.store(head + 1, std::memory_order_release);
}

void NoteDrawsBatch(std::span<const GameVkDirect::ReadyDrawReads> draws, u64 tick,
                    bool include_vertex_inputs) {
    const bool direct_fast = V2DirectBindless::FastEnabled();
    const bool batch_opt = NoteBatchOptEnabled();
    if ((!batch_opt || direct_fast) && V2Ready::Available()) {
        V2DirectBindless::SyncObservedEpochs(V2Ready::PublishedEpoch(),
                                             V2Ready::InvalidationEpoch(),
                                             V2DirectBindless::CurrentBindlessGen());
    }
    if (direct_fast) {
        V2DirectBindless::FlushBatchHostWriteBarrier(V2Ready::GpuPrepScheduler(), tick);
    }
    if (draws.empty() || !RangesWanted()) {
        return;
    }
    State& s = GetState();
    if (DrawPipe::InPassWorker()) {
        RaiseUnknown(s, tick);
        return;
    }
    if (ChunkTicksEnabled()) {
        const u64 cpu_epoch = BbMem::LoadCpuChangeEpoch(std::memory_order_acquire);
        ChunkNoteThreadFilter& flt = GetChunkNoteThreadFilter();
        flt.mapped_cache.BeginBatch();
        if (batch_opt) {
            auto* const table = s.EnsureChunkTable();
            const bool want_fine =
                !FineRingLazyEnabled() ||
                tick <= s.fine_demand_until.load(std::memory_order_relaxed) ||
                s.fine_head.load(std::memory_order_relaxed) < (State::kFineRingSize / 4u);
            if (!want_fine && tick > flt.known_evicted_fine_tick) {
                RaiseAtomicMaxRelease(s.evicted_fine_tick, tick);
                flt.known_evicted_fine_tick = tick;
            }
            BatchNoteCounters batch{};
            for (const GameVkDirect::ReadyDrawReads& d : draws) {
                if (d.pipeline == nullptr) {
                    continue;
                }
                NoteDrawChunkTicksImpl(s, flt, *d.pipeline, d.vs_ud, d.ps_ud, tick,
                                       include_vertex_inputs, d.ce_redirected_mask, cpu_epoch,
                                       table, &batch, want_fine);
            }
            if (batch.resolved != 0) {
                s.resolved.fetch_add(batch.resolved, std::memory_order_relaxed);
            }
            if (batch.vsharp != 0) {
                s.vsharp.fetch_add(batch.vsharp, std::memory_order_relaxed);
            }
            if (batch.unknown != 0) {
                s.unknown.fetch_add(batch.unknown, std::memory_order_relaxed);
            }
            if (batch.chunk_updates != 0) {
                s.chunk_atomic_updates.fetch_add(batch.chunk_updates, std::memory_order_relaxed);
            }
            if (batch.noted_any) {
                RaiseAtomicMaxRelease(s.max_noted, tick);
            }
            return;
        }
        for (const GameVkDirect::ReadyDrawReads& d : draws) {
            if (d.pipeline == nullptr) {
                continue;
            }
            NoteDrawChunkTicksImpl(s, flt, *d.pipeline, d.vs_ud, d.ps_ud, tick,
                                   include_vertex_inputs, d.ce_redirected_mask, cpu_epoch);
        }
        return;
    }
    const u64 cpu_epoch = BbMem::LoadCpuChangeEpoch(std::memory_order_acquire);
    std::scoped_lock note_lock{s.note_mutex};
    u64 head = s.head.load(std::memory_order_relaxed);
    const GameVkDirect::ReadyDrawReads* prev = nullptr;
    for (const GameVkDirect::ReadyDrawReads& d : draws) {
        if (d.pipeline == nullptr) {
            continue;
        }
        if (prev != nullptr && d.pipeline == prev->pipeline && !d.pipeline->IsMultiStageReady() &&
            d.ce_redirected_mask == prev->ce_redirected_mask && d.vs_ud == prev->vs_ud &&
            d.ps_ud == prev->ps_ud) {
            continue;
        }
        PopulateRingEntryLocked(s, head, *d.pipeline, d.vs_ud, d.ps_ud, tick, include_vertex_inputs,
                                d.ce_redirected_mask, cpu_epoch);
        ++head;
        prev = &d;
    }
    if (prev != nullptr) {
        u64 max = s.max_noted.load(std::memory_order_relaxed);
        while (max < tick &&
               !s.max_noted.compare_exchange_weak(max, tick, std::memory_order_relaxed)) {
        }
        s.head.store(head, std::memory_order_release);
    }
}

u64 NewestOver(Scheduler& scheduler, VAddr address, u64 size) {
    State& s = GetState();
    static const bool fast_skip = !bb_env_off("BB_V2_READY_WAIT_FAST_SKIP");
    static const bool unknown_scoped = bb_env_on("BB_READY_UNKNOWN_SCOPED");
    if (ChunkTicksEnabled()) {
        auto* semaphore = scheduler.GetWorkSemaphore();
        const u64 known_done = semaphore->KnownGpuTick();
        const auto refresh_cb = +[](void* ctx) noexcept -> u64 {
            auto* sem = static_cast<Semaphore*>(ctx);
            sem->Refresh();
            return sem->KnownGpuTick();
        };
        const auto backed_cb = +[](VAddr a, u64 sz) noexcept -> bool {
            return V2Ready::AnyReadyRangeBacked(a, sz);
        };
        return NewestOverChunkTicksCore(s, known_done, refresh_cb, semaphore, backed_cb,
                                        unknown_scoped, address, size);
    }
    // Compact 40-byte TLS negative cache for repeated non-overlapping CPU writes when no new
    // Ready draw or unknown tick has been published since the previous check.
    struct NegCache {
        VAddr addr = 0;
        u64 size = 0;
        u64 head = ~0ull;
        u64 unknown_tick = ~0ull;
        u64 ranges_gen = ~0ull;
    };
    static thread_local NegCache tls_neg{};

    if (fast_skip && size != 0) {
        const u64 cur_head = s.head.load(std::memory_order_acquire);
        const u64 cur_unknown = s.unknown_tick.load(std::memory_order_acquire);
        const u64 cur_gen = s.ranges.generation.load(std::memory_order_acquire);
        if (tls_neg.size != 0 && cur_head == tls_neg.head && cur_unknown == tls_neg.unknown_tick &&
            cur_gen == tls_neg.ranges_gen && address >= tls_neg.addr &&
            address + size <= tls_neg.addr + tls_neg.size) {
            s.checks.fetch_add(1, std::memory_order_relaxed);
            return 0;
        }
    }

    // Whether an unresolved draw could read this write at all: outside the page table's window
    // (or a window whose blocks are not backed) no Ready module reaches the bytes. Asked before
    // the range lock: the page-table lookup takes its own locks.
    const bool unknown_applies = !unknown_scoped || V2Ready::AnyReadyRangeBacked(address, size);
    // The driver ioctl (throttled) and the tick stay out of the lock over the range table: a
    // `done` read a moment early only makes the lookup more conservative.
    auto* semaphore = scheduler.GetWorkSemaphore();
    semaphore->Refresh();
    const u64 done = semaphore->KnownGpuTick();

    // Lock-free O(1) fast-skip when every draw ever noted (and every unknown draw) has already
    // completed on the GPU: max_noted is raised strictly before head becomes visible.
    if (fast_skip) {
        const u64 max_noted = s.max_noted.load(std::memory_order_acquire);
        const u64 unknown = s.unknown_tick.load(std::memory_order_acquire);
        if (max_noted <= done && (!unknown_applies || unknown <= done)) {
            s.checks.fetch_add(1, std::memory_order_relaxed);
            return 0;
        }
    }

    std::scoped_lock lock{s.mutex};
    s.checks.fetch_add(1, std::memory_order_relaxed);
    s.mapped_cache.BeginBatch();
    s.resolve_scratch.clear();
    u64 head = 0;
    u64 head_last_tick = 0;
    {
        std::scoped_lock note_lock{s.note_mutex};
        head = s.head.load(std::memory_order_relaxed);
        head_last_tick = head ? s.ring[(head - 1) & (RingSize - 1)].tick : 0;
        if (head - s.cursor > RingSize) {
            // Entries overwritten before a write resolved them: the oldest one kept does not bound
            // them (a second producer would break the monotonic order), the newest tick ever noted
            // does.
            s.lost.fetch_add(head - RingSize - s.cursor, std::memory_order_relaxed);
            s.cursor = head - RingSize;
            RaiseUnknown(s, s.max_noted.load(std::memory_order_relaxed));
        }
        u64 skipped_count = 0;
        for (; s.cursor < head; ++s.cursor) {
            const Entry& e = s.ring[s.cursor & (RingSize - 1)];
            if (e.tick <= done) {
                ++skipped_count;
                continue; // the GPU has run it: its reads are over
            }
            s.resolve_scratch.push_back(e);
        }
        if (skipped_count != 0) {
            s.skipped.fetch_add(skipped_count, std::memory_order_relaxed);
        }
    }
    const u64 cur_cpu_epoch = BbMem::LoadCpuChangeEpoch(std::memory_order_acquire);
    VAddr probe = 0;
    u64 probe_tick = 0;
    u64 granules_added = 0;
    const Entry* prev_entry = nullptr;
    for (const Entry& e : s.resolve_scratch) {
        s.resolved.fetch_add(1, std::memory_order_relaxed);
        if (prev_entry != nullptr && e.tick == prev_entry->tick &&
            e.pipeline == prev_entry->pipeline && !e.pipeline->IsMultiStageReady() &&
            e.include_vertex_inputs == prev_entry->include_vertex_inputs &&
            e.ce_redirected_mask == prev_entry->ce_redirected_mask &&
            e.vs_ud == prev_entry->vs_ud && e.ps_ud == prev_entry->ps_ud) {
            continue;
        }
        bool srt_stale = false;
        if (e.note_cpu_epoch != cur_cpu_epoch) {
            u64 live_srt_sum = 0;
            if (!e.srt_epoch_valid ||
                !CaptureSrtRootsEpochSum(*e.pipeline, e.vs_ud, e.ps_ud, live_srt_sum) ||
                live_srt_sum != e.srt_epoch_sum) {
                // Guest SRT/V# table may have been overwritten in-place before resolution: treat
                // only descriptor-table-bearing draws as unknown so pre-overwrite buffer reads
                // are never missed.
                const auto& plan = e.pipeline->GetReadyReadPlan();
                if (!plan.sbs.empty() ||
                    (plan.has_vertex_attrs &&
                     (e.pipeline->VertexPulled() || e.include_vertex_inputs))) {
                    srt_stale = true;
                }
            }
        }
        VAddr last = 0;
        bool sharp = false;
        if (srt_stale || !NoteEntryFast(s, e, last, sharp, granules_added)) {
            s.unknown.fetch_add(1, std::memory_order_relaxed);
            RaiseUnknown(s, e.tick);
            prev_entry = nullptr;
        } else {
            prev_entry = &e;
            if (sharp) {
                s.vsharp.fetch_add(1, std::memory_order_relaxed);
            }
            if (last != 0) {
                probe = last;
                probe_tick = e.tick;
            }
        }
    }
    s.ranges.FinishNoteBatch(granules_added);
    const bool coarse_opt = EntryCacheEnabled();
    u64 newest = coarse_opt ? s.ranges.NewestCoarse(address, size, done)
                            : s.ranges.Newest(address, size, done);
    if (coarse_opt && newest > done) {
        s.refine_scratch.clear();
        State::CleanCacheEntry* clean_slot = nullptr;
        u64 verified_upto = 0;
        bool can_refine = false;
        {
            std::scoped_lock note_lock{s.note_mutex};
            // Check evicted_tick strictly INSIDE note_mutex: if an in-flight entry was evicted
            // from the ring while waiting, keep conservative `newest` instead of downgrading to 0.
            if (s.evicted_tick.load(std::memory_order_acquire) <= done) {
                can_refine = true;
                const u64 cur_head = s.head.load(std::memory_order_relaxed);
                const u64 ring_floor = cur_head > RingSize ? cur_head - RingSize : 0;
                s.active_tail = std::max(s.active_tail, ring_floor);
                while (s.active_tail < s.cursor &&
                       s.ring[s.active_tail & (RingSize - 1)].tick <= done) {
                    ++s.active_tail;
                }
                u64 scan_start = s.active_tail;
                for (auto& ce : s.clean_cache) {
                    if (ce.addr == address && ce.size == size && ce.verified_cursor >= scan_start) {
                        scan_start = ce.verified_cursor;
                        clean_slot = &ce;
                        break;
                    }
                }
                verified_upto = s.cursor;
                for (u64 idx = scan_start; idx < verified_upto; ++idx) {
                    const Entry& re = s.ring[idx & (RingSize - 1)];
                    if (re.tick > done) {
                        s.refine_scratch.push_back(re);
                    }
                }
            }
        }
        if (can_refine) {
            u64 exact_newest = 0;
            const VAddr end = address + size;
            const u64 refine_cpu_epoch = BbMem::LoadCpuChangeEpoch(std::memory_order_acquire);
            for (const Entry& re : s.refine_scratch) {
                if (re.tick <= exact_newest) {
                    continue;
                }
                bool touched_table = false;
                bool overlaps = false;
                const bool bounded = ForEachEntryReadFast(
                    nullptr, &s.mapped_cache, *re.pipeline, re.vs_ud, re.ps_ud, re.aux_ud,
                    re.ce_redirected_mask, re.include_vertex_inputs,
                    [&](VAddr r_addr, u64 r_size, bool) -> bool {
                        if (r_size != 0 && r_addr < end && address < r_addr + r_size) {
                            overlaps = true;
                            return false;
                        }
                        return true;
                    },
                    [&](VAddr, u32, u32, u32, u8 bytes, bool) {
                        if (bytes != 0) {
                            touched_table = true;
                        }
                    });
                bool srt_modified = false;
                if (!overlaps && bounded && touched_table && re.note_cpu_epoch != refine_cpu_epoch) {
                    u64 live_srt_sum = 0;
                    if (!re.srt_epoch_valid ||
                        !CaptureSrtRootsEpochSum(*re.pipeline, re.vs_ud, re.ps_ud, live_srt_sum) ||
                        live_srt_sum != re.srt_epoch_sum) {
                        srt_modified = true;
                    }
                }
                if (overlaps || !bounded || srt_modified) {
                    exact_newest = std::max(exact_newest, re.tick);
                }
            }
            newest = exact_newest;
            if (exact_newest == 0) {
                if (clean_slot != nullptr) {
                    clean_slot->verified_cursor = verified_upto;
                } else {
                    s.clean_cache[s.clean_cache_next] = {address, size, verified_upto};
                    s.clean_cache_next = (s.clean_cache_next + 1u) & 15u;
                }
            }
        }
    }
    if (const u64 unknown = s.unknown_tick.load(std::memory_order_relaxed); unknown > done) {
        // BB_READY_UNKNOWN_SCOPED: an unresolved draw's reads are unknown, not everywhere: the
        // module still reads guest memory only through the Ready page table. A CPU fallback write
        // outside that window (flexible RAM, labels, counters) is read by no Ready draw - not even
        // an unresolved one - so waiting for it only drains the GPU (in D1 one such write a frame
        // stalled bb:GpuComm for 40-70 ms). Inside the window every write still waits.
        if (unknown_applies) {
            newest = std::max(newest, unknown);
        } else {
            s.unknown_skipped.fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (ShaderV2::ReadyLog()) {
        // Self-check of the live table: a range just noted (a root or a V# buffer) must be found
        // again at its tick. It only proves Note and Newest agree, not that every read is tabled.
        if (probe != 0) {
            const u64 probe_found = coarse_opt ? s.ranges.NewestCoarse(probe, 4, done)
                                               : s.ranges.Newest(probe, 4, done);
            (probe_found >= probe_tick ? s.probe_ok : s.probe_bad)
                .fetch_add(1, std::memory_order_relaxed);
        }
        if (s.logged < 24) {
            ++s.logged;
            std::printf("Ready CPU-write check: %#llx+%llu, done tick %llu, queued Ready draws up "
                        "to tick %llu, overlap tick %llu\n",
                        (unsigned long long)address, (unsigned long long)size,
                        (unsigned long long)done,
                        (unsigned long long)head_last_tick,
                        (unsigned long long)newest);
        }
    }
    if (newest <= done) {
        if (fast_skip && size != 0) {
            tls_neg.addr = address;
            tls_neg.size = size;
            tls_neg.head = head;
            tls_neg.unknown_tick = s.unknown_tick.load(std::memory_order_relaxed);
            tls_neg.ranges_gen = s.ranges.generation.load(std::memory_order_relaxed);
        }
        return 0;
    }
    return newest;
}

namespace {

/// BB_V2_READY_WRITE_WAIT_TEST=<addr>|<size>: a diagnostic range resolved in addition to the
/// write's own, so the wait branch runs in a scene whose command writes miss every Ready read.
/// `0|0` takes the newest queued Ready draw whatever it reads.
struct WaitTest {
    bool active = false;
    bool newest = false;
    VAddr address = 0;
    u64 size = 0;
};

const WaitTest& GetWaitTest() {
    static const WaitTest test = [] {
        WaitTest t;
        const char* env = bb_env("BB_V2_READY_WRITE_WAIT_TEST");
        if (env == nullptr || *env == '\0') {
            return t;
        }
        char* end = nullptr;
        t.address = VAddr(std::strtoull(env, &end, 16)); // guest addresses are logged in hex
        if (end == env || (*end != '|' && *end != '/')) {
            // Only <address hex>|<size>: a typo must not silently become `0|0`. The document
            // shows it as `<address hex>/<size>` (its table cannot hold a pipe), so both work.
            std::printf("BB_V2_READY_WRITE_WAIT_TEST=%s: not <address hex>|<size>, off\n", env);
            return t;
        }
        char* size_end = nullptr;
        t.size = std::strtoull(end + 1, &size_end, 0);
        if (size_end == end + 1) {
            std::printf("BB_V2_READY_WRITE_WAIT_TEST=%s: no size, off\n", env);
            return t;
        }
        t.newest = t.address == 0 && t.size == 0;
        t.active = t.newest || t.size != 0;
        return t;
    }();
    return test;
}

} // namespace

u64 TestTick(Scheduler& scheduler) {
    const WaitTest& test = GetWaitTest();
    if (!test.active) {
        return 0;
    }
    if (!test.newest) {
        return NewestOver(scheduler, test.address, test.size);
    }
    // The newest queued draw, resolved or not: the write waits for the whole tail of the ring.
    State& s = GetState();
    auto* semaphore = scheduler.GetWorkSemaphore();
    semaphore->Refresh();
    const u64 done = semaphore->KnownGpuTick();
    if (ChunkTicksEnabled()) {
        const u64 newest = std::max(s.max_noted.load(std::memory_order_acquire),
                                    s.unknown_tick.load(std::memory_order_acquire));
        return newest > done ? newest : 0;
    }
    std::scoped_lock lock{s.mutex};
    const u64 head = s.head.load(std::memory_order_acquire);
    u64 newest = s.unknown_tick.load(std::memory_order_relaxed);
    for (u64 c = std::max(s.cursor, head > RingSize ? head - RingSize : 0); c < head; ++c) {
        newest = std::max(newest, s.ring[c & (RingSize - 1)].tick);
    }
    return newest > done ? newest : 0;
}

void NoteWorkerStore(VAddr address, u64 size) {
    State& s = GetState();
    s.worker.fetch_add(1, std::memory_order_relaxed);
    static std::atomic<u32> told{0};
    if (told.fetch_add(1, std::memory_order_relaxed) < 4) {
        std::printf("Ready CPU-write: %#llx+%llu on a pass worker, not waited (the command tasks "
                    "store it after the GPU)\n",
                    (unsigned long long)address, (unsigned long long)size);
    }
}

void NotePipeBusy(bool tick_zero, bool flushed) {
    State& s = GetState();
    if (flushed) {
        s.pipe_flushed.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    (tick_zero ? s.no_tick_pipe : s.stale_tick_pipe).fetch_add(1, std::memory_order_relaxed);
    // A diagnostic line only: the counts are in the window summary. BB_V2_READY_TRAP_STATS is the
    // existing switch of the trap write's attribution; BB_READY_WAIT_PIPE is the fix that keeps
    // the write from landing under an unrecorded draw.
    static const bool tell = PipeWaitWanted() || bb_env_on("BB_V2_READY_TRAP_STATS") != 0;
    static std::atomic<u32> told{0};
    if (tell && told.fetch_add(1, std::memory_order_relaxed) < 4) {
        std::printf("Ready CPU-write: the draw pipe is busy and the newest queued read over the "
                    "write is %s; BB_READY_WAIT_PIPE=0 is set, so the trap is lifted without a "
                    "flush\n",
                    tick_zero ? "missing" : "already finished");
    }
}

void NoteWait(u64 cycles) {
    State& s = GetState();
    s.waits.fetch_add(1, std::memory_order_relaxed);
    s.wait_cycles.fetch_add(cycles, std::memory_order_relaxed);
}

void PrintSummary() {
    if (!V2Ready::Available()) {
        return;
    }
    State& s = GetState();
    const u64 checks = s.checks.exchange(0, std::memory_order_relaxed);
    const u64 waits = s.waits.exchange(0, std::memory_order_relaxed);
    const u64 cycles = s.wait_cycles.exchange(0, std::memory_order_relaxed);
    const u64 resolved = s.resolved.exchange(0, std::memory_order_relaxed);
    const u64 skipped = s.skipped.exchange(0, std::memory_order_relaxed);
    const u64 unknown = s.unknown.exchange(0, std::memory_order_relaxed);
    const u64 lost = s.lost.exchange(0, std::memory_order_relaxed);
    const u64 vsharp = s.vsharp.exchange(0, std::memory_order_relaxed);
    const u64 worker = s.worker.exchange(0, std::memory_order_relaxed);
    const u64 granules = s.ranges.granules.exchange(0, std::memory_order_relaxed);
    const u64 probe_ok = s.probe_ok.exchange(0, std::memory_order_relaxed);
    const u64 probe_bad = s.probe_bad.exchange(0, std::memory_order_relaxed);
    FlushRequests& requests = GetFlushRequests();
    std::printf("Ready CPU-write waits (%s): %llu checks, %llu waits (%.1f Mcycles, %llu on "
                "workers); draws resolved %llu, already run %llu, unbounded %llu, lost %llu, "
                "with V# %llu (%llu granules); self-check %llu ok %llu bad; guest flush requests "
                "%llu (tasks %llu, flushes %llu, watchdogs %llu)\n",
                RangesWanted() ? "ranges" : "finish", (unsigned long long)checks,
                (unsigned long long)waits, double(cycles) / 1e6, (unsigned long long)worker,
                (unsigned long long)resolved, (unsigned long long)skipped,
                (unsigned long long)unknown, (unsigned long long)lost, (unsigned long long)vsharp,
                (unsigned long long)granules, (unsigned long long)probe_ok,
                (unsigned long long)probe_bad,
                (unsigned long long)requests.requests.load(std::memory_order_relaxed),
                (unsigned long long)requests.tasks.load(std::memory_order_relaxed),
                (unsigned long long)requests.flushes.load(std::memory_order_relaxed),
                (unsigned long long)requests.watchdogs.load(std::memory_order_relaxed));
    V2ReadyCeRing::ReportStats();
    const u64 unknown_skipped = s.unknown_skipped.exchange(0, std::memory_order_relaxed);
    const auto reason = [&s](Unbounded why) {
        return s.unbounded[u32(why)].exchange(0, std::memory_order_relaxed);
    };
    const u64 reasons[] = {reason(Unbounded::Stage), reason(Unbounded::Root),
                           reason(Unbounded::Constants), reason(Unbounded::Resolve),
                           reason(Unbounded::Large), reason(Unbounded::VertexPull)};
    u64 reason_sum = 0;
    for (const u64 n : reasons) {
        reason_sum += n;
    }
    if (reason_sum != 0 || unknown_skipped != 0) {
        // The branch that made a draw unbounded (a diagnostic of the fallback draws in D1) and
        // the writes BB_READY_UNKNOWN_SCOPED spared because no Ready read can reach them.
        std::printf("Ready CPU-write unbounded draws by reason: stage %llu, root %llu, constants "
                    "%llu, resolve %llu, large %llu, vertex-pull %llu; unknown writes skipped "
                    "(not Ready-readable) %llu\n",
                    (unsigned long long)reasons[0], (unsigned long long)reasons[1],
                    (unsigned long long)reasons[2], (unsigned long long)reasons[3],
                    (unsigned long long)reasons[4], (unsigned long long)reasons[5],
                    (unsigned long long)unknown_skipped);
    }
    const u64 no_tick_pipe = s.no_tick_pipe.exchange(0, std::memory_order_relaxed);
    const u64 stale_tick_pipe = s.stale_tick_pipe.exchange(0, std::memory_order_relaxed);
    const u64 pipe_flushed = s.pipe_flushed.exchange(0, std::memory_order_relaxed);
    if (no_tick_pipe != 0 || stale_tick_pipe != 0 || pipe_flushed != 0) {
        std::printf("Ready CPU-write: draw pipe busy with no queued read %llu times, with only a "
                    "finished one %llu; flushed first %llu (BB_READY_WAIT_PIPE=%d)\n",
                    (unsigned long long)no_tick_pipe,
                    (unsigned long long)stale_tick_pipe,
                    (unsigned long long)pipe_flushed, int(PipeWaitWanted()));
    }
}

#endif // !BINE_TASK1_STANDALONE_TEST


namespace {
std::atomic<int> g_span_dedup_override{-1};
std::atomic<int> g_span_dedup_bounded_override{-1};
} // namespace

bool SpanDedupBoundedEnabled() noexcept {
    const int ov = g_span_dedup_bounded_override.load(std::memory_order_relaxed);
    if (ov >= 0) {
        return ov != 0;
    }
    static std::atomic<u64> cached_state{0};
    const u32 ep = bb_env_cache_epoch();
    const u64 cur = cached_state.load(std::memory_order_relaxed);
    if (static_cast<u32>(cur >> 32) == ep && (cur & 2ull) != 0ull) {
        return (cur & 1ull) != 0ull;
    }
    const bool on = bb_env_on("BB_V2_SPAN_DEDUP_BOUNDED") != 0;
    cached_state.store((static_cast<u64>(ep) << 32) | 2ull | (on ? 1ull : 0ull),
                       std::memory_order_relaxed);
    return on;
}

void SetSpanDedupBoundedForTest(int mode_override) noexcept {
    g_span_dedup_bounded_override.store(mode_override, std::memory_order_relaxed);
}

bool ReadTickSpanDedupEnabled() noexcept {
    const int ov = g_span_dedup_override.load(std::memory_order_acquire);
    if (ov >= 0) {
        return ov != 0;
    }
    static std::atomic<u64> cached_state{0};
    const u32 ep = bb_env_cache_epoch();
    const u64 cur = cached_state.load(std::memory_order_relaxed);
    if (static_cast<u32>(cur >> 32) == ep && (cur & 2ull) != 0ull) {
        return (cur & 1ull) != 0ull;
    }
    bool on = false;
    if (const char* env = bb_env("BB_V2_READ_TICK_SPAN_DEDUP")) {
        on = env[0] != '0' && env[0] != '\0';
    } else if (SpanDedupBoundedEnabled()) {
        on = true;
    } else {
#if !defined(BINE_TASK1_STANDALONE_TEST) || defined(BINE_DIRECT_BINDLESS_STANDALONE_TEST)
        on = V2DirectBindless::FastEnabled();
#else
        on = false;
#endif
    }
    cached_state.store((static_cast<u64>(ep) << 32) | 2ull | (on ? 1ull : 0ull),
                       std::memory_order_relaxed);
    return on;
}

void SetReadTickSpanDedupForTest(int mode_override) noexcept {
    g_span_dedup_override.store(mode_override, std::memory_order_release);
}

bool SpanDedupOverlapsRange(const SpanDedupReadSummary& summary, VAddr dst,
                            u64 num_bytes) noexcept {
    if (!summary.active || num_bytes == 0u || dst == 0u) {
        return false;
    }
    if (summary.has_unknown) {
        return true;
    }
    const u64 end = (num_bytes > ~u64{0} - dst) ? ~u64{0} : (dst + num_bytes);
    for (const SpanFineReadRange& r : summary.unique_fine_ranges) {
        const u64 r_end = (r.size > ~u64{0} - r.addr) ? ~u64{0} : (r.addr + r.size);
        if (dst < r_end && r.addr < end) {
            return true;
        }
    }
    const u64 c0 = dst >> 16;
    const u64 c1 = (end - 1ull) >> 16;
    for (const u32 ch : summary.unique_chunks) {
        if (ch >= c0 && ch <= c1) {
            return true;
        }
    }
    for (const SpanChunkRange& r : summary.unique_chunk_ranges) {
        if (r.first <= c1 && c0 <= r.last) {
            return true;
        }
    }
    return false;
}

void ResetChunkTickStatsForTest() noexcept {
    GetState().chunk_atomic_updates.store(0ull, std::memory_order_relaxed);
}

u64 GetChunkTickAtomicUpdatesForTest() noexcept {
    return GetState().chunk_atomic_updates.load(std::memory_order_relaxed);
}

void RecordLargeOrUnknownIntoSpan(SpanChunkDedupSet& dedup, SpanDedupReadSummary& summary,
                                  VAddr address, u64 bytes) noexcept {
    if (LargeRangesEnabled() && address < State::kChunkLimit) {
        const u64 clamped = ClampSentinelLargeRange(address, bytes);
        if (clamped != 0ull && clamped <= State::kLargeRangeLimit &&
            clamped <= State::kChunkLimit - address) {
            const u64 c0 = address >> State::kChunkShift;
            const u64 c1 = (address + clamped - 1ull) >> State::kChunkShift;
            if (dedup.TryInsertChunkRange(static_cast<u32>(c0), static_cast<u32>(c1))) {
                summary.unique_chunk_ranges.push_back(
                    SpanChunkRange{static_cast<u32>(c0), static_cast<u32>(c1)});
            }
            return;
        }
    }
    if (!summary.has_unknown) {
        summary.unknown_reason = u8(Unbounded::Large);
    }
    summary.has_unknown = true;
}

bool WantFineRingNow() noexcept {
    const State& st = GetState();
    return !FineRingLazyEnabled() ||
           st.fine_head.load(std::memory_order_relaxed) < (State::kFineRingSize / 4u) ||
           st.fine_demand_until.load(std::memory_order_relaxed) >=
               st.max_noted.load(std::memory_order_relaxed);
}

bool FlatRowChunksEnabled() noexcept {
    static std::atomic<u64> cached_state{0};
    const u32 ep = bb_env_cache_epoch();
    const u64 cur = cached_state.load(std::memory_order_relaxed);
    if (static_cast<u32>(cur >> 32) == ep && (cur & 2ull) != 0ull) {
        return (cur & 1ull) != 0ull;
    }
    const bool on = !bb_env_off("BB_V2_FLAT_ROW_CHUNKS");
    cached_state.store((u64(ep) << 32) | 2ull | (on ? 1ull : 0ull), std::memory_order_relaxed);
    return on;
}

void CollectRangeChunksIntoSpan(SpanChunkDedupSet& dedup, SpanDedupReadSummary& summary,
                                VAddr address, u64 bytes, bool is_sharp) noexcept {
    summary.active = true;
    if (bytes == 0u || address == 0u) {
        return;
    }
    const u64 range_limit =
        LargeRangesEnabled() ? State::kLargeRangeLimit : MaxRangeBytes;
    if (bytes > range_limit || address >= State::kChunkLimit ||
        bytes > State::kChunkLimit - address) {
        if (is_sharp) {
            ++summary.vsharp_draws;
        }
        RecordLargeOrUnknownIntoSpan(dedup, summary, address, bytes);
        return;
    }
    if (is_sharp) {
        ++summary.vsharp_draws;
    }
    if (LargeRangesEnabled() && bytes > MaxRangeBytes) {
        const u64 c0 = address >> State::kChunkShift;
        const u64 c1 = (address + bytes - 1ull) >> State::kChunkShift;
        if (dedup.TryInsertChunkRange(static_cast<u32>(c0), static_cast<u32>(c1))) {
            summary.unique_chunk_ranges.push_back(
                SpanChunkRange{static_cast<u32>(c0), static_cast<u32>(c1)});
        }
        return;
    }
    const bool bounded_mode = SpanDedupBoundedEnabled();
    const State& st = GetState();
    const bool want_fine =
        !FineRingLazyEnabled() ||
        st.fine_head.load(std::memory_order_relaxed) < (State::kFineRingSize / 4u) ||
        st.fine_demand_until.load(std::memory_order_relaxed) >=
            st.max_noted.load(std::memory_order_relaxed);
    if (want_fine && dedup.TryInsertFineRange(address, bytes, bounded_mode)) {
        summary.unique_fine_ranges.push_back(SpanFineReadRange{address, bytes});
    }
    const u64 c0 = address >> State::kChunkShift;
    const u64 c1 = (address + bytes - 1ull) >> State::kChunkShift;
    if (!bounded_mode && c1 - c0 > 2048ull) {
        summary.has_unknown = true;
        return;
    }
    for (u64 c = c0; c <= c1; ++c) {
        bool overflow = false;
        if (dedup.TryInsertChunk(static_cast<u32>(c), overflow, bounded_mode) || overflow) {
            summary.unique_chunks.push_back(static_cast<u32>(c));
        }
    }
}

void NoteSpanDedupedChunks(const SpanDedupReadSummary& summary, u64 tick,
                           bool flush_host_barrier) noexcept {
#ifndef BINE_TASK1_STANDALONE_TEST
    if (flush_host_barrier && V2Ready::Available()) {
        V2DirectBindless::SyncObservedEpochs(V2Ready::PublishedEpoch(),
                                             V2Ready::InvalidationEpoch(),
                                             V2DirectBindless::CurrentBindlessGen());
    }
    if (flush_host_barrier && V2DirectBindless::FastEnabled()) {
        V2DirectBindless::FlushBatchHostWriteBarrier(V2Ready::GpuPrepScheduler(), tick);
    }
    if (!summary.active || !RangesWanted()) {
        return;
    }
    State& s = GetState();
    if (DrawPipe::InPassWorker()) {
        RaiseUnknown(s, tick);
        return;
    }
#else
#ifdef BINE_DIRECT_BINDLESS_STANDALONE_TEST
    if (flush_host_barrier && V2DirectBindless::FastEnabled()) {
        V2DirectBindless::FlushBatchHostWriteBarrier(nullptr, tick);
    }
#else
    (void)flush_host_barrier;
#endif
    if (!summary.active) {
        return;
    }
    State& s = GetState();
#endif
#if !defined(BINE_TASK1_STANDALONE_TEST) || defined(BINE_DIRECT_BINDLESS_STANDALONE_TEST)
    if (summary.total_draws > 1u) {
        V2DirectBindless::NoteReadTickCallElided(summary.total_draws - 1u);
    }
#endif
    if (summary.total_draws != 0u) {
        s.resolved.fetch_add(summary.total_draws, std::memory_order_relaxed);
    }
    if (summary.vsharp_draws != 0u) {
        s.vsharp.fetch_add(summary.vsharp_draws, std::memory_order_relaxed);
    }
    auto* const table = s.EnsureChunkTable();
    if (table == nullptr || summary.has_unknown) {
        s.unknown.fetch_add(1ull, std::memory_order_relaxed);
        if (summary.has_unknown && summary.unknown_reason < u8(Unbounded::Count)) {
            s.unbounded[summary.unknown_reason].fetch_add(1ull, std::memory_order_relaxed);
        }
        RaiseUnknown(s, tick);
        RaiseAtomicMaxRelease(s.max_noted, tick);
        return;
    }
    const bool want_fine =
        !FineRingLazyEnabled() ||
        tick <= s.fine_demand_until.load(std::memory_order_relaxed) ||
        s.fine_head.load(std::memory_order_relaxed) < (State::kFineRingSize / 4u);
    if (want_fine) {
        for (const SpanFineReadRange& fr : summary.unique_fine_ranges) {
            if (fr.size == 0u || fr.addr == 0u) {
                continue;
            }
            const u64 fidx = s.fine_head.fetch_add(1ull, std::memory_order_relaxed);
            auto& fe = s.fine_ring[fidx & (State::kFineRingSize - 1ull)];
            if (fidx >= State::kFineRingSize) {
                const u64 old_tick = fe.tick.load(std::memory_order_relaxed);
                if (old_tick != 0ull) {
                    RaiseAtomicMaxRelease(s.evicted_fine_tick, old_tick);
                }
            }
            fe.tick.store(0ull, std::memory_order_relaxed);
            fe.addr.store(fr.addr, std::memory_order_relaxed);
            fe.size.store(fr.size, std::memory_order_relaxed);
            fe.tick.store(tick, std::memory_order_release);
        }
    } else {
        ChunkNoteThreadFilter& flt = GetChunkNoteThreadFilter();
        if (tick > flt.known_evicted_fine_tick) {
            RaiseAtomicMaxRelease(s.evicted_fine_tick, tick);
            flt.known_evicted_fine_tick = tick;
        }
    }
    u64 updates = 0;
    for (const u32 c : summary.unique_chunks) {
        if (c < State::kChunkSlots && table[c].load(std::memory_order_relaxed) < tick) {
            table[c].store(tick, std::memory_order_release);
            ++updates;
        }
    }
    const bool large_ranges_on = LargeRangesEnabled();
    constexpr u32 kMaxRangeChunks = static_cast<u32>(MaxRangeBytes >> State::kChunkShift);
    for (const SpanChunkRange& r : summary.unique_chunk_ranges) {
        const u32 last = static_cast<u32>(
            std::min<u64>(r.last, State::kChunkSlots - 1ull));
        if (large_ranges_on && last >= r.first && (last - r.first + 1u) > kMaxRangeChunks) {
            (void)NoteLargeRange(s, u64(r.first) << State::kChunkShift,
                                 u64(last - r.first + 1u) << State::kChunkShift, tick);
            continue;
        }
        for (u32 c = r.first; c <= last; ++c) {
            if (table[c].load(std::memory_order_relaxed) < tick) {
                table[c].store(tick, std::memory_order_release);
                ++updates;
            }
        }
    }
    if (updates != 0u) {
        s.chunk_atomic_updates.fetch_add(updates, std::memory_order_relaxed);
    }
    RaiseAtomicMaxRelease(s.max_noted, tick);
}

namespace TestApi {

void ResetForTest() noexcept {
    State& s = GetState();
    if (s.chunk_read_tick != nullptr) {
#ifndef _WIN32
        const size_t bytes = size_t(State::kChunkSlots) * sizeof(std::atomic<u64>);
        (void)::madvise(s.chunk_read_tick, bytes, MADV_DONTNEED);
#else
        std::memset(s.chunk_read_tick, 0, size_t(State::kChunkSlots) * sizeof(std::atomic<u64>));
#endif
    }
    s.fine_head.store(0ull, std::memory_order_relaxed);
    s.evicted_fine_tick.store(0ull, std::memory_order_relaxed);
    s.fine_demand_until.store(0ull, std::memory_order_relaxed);
    for (auto& lr : s.large_ranges) {
        lr.tick.store(0ull, std::memory_order_relaxed);
        lr.addr.store(0ull, std::memory_order_relaxed);
        lr.size.store(0ull, std::memory_order_relaxed);
    }
    s.large_max_tick.store(0ull, std::memory_order_relaxed);
    s.evicted_large_tick.store(0ull, std::memory_order_relaxed);
    s.head.store(0ull, std::memory_order_relaxed);
    s.max_noted.store(0ull, std::memory_order_relaxed);
    s.cursor = 0ull;
    s.unknown_tick.store(0ull, std::memory_order_relaxed);
    s.checks.store(0ull, std::memory_order_relaxed);
    for (auto& u : s.unbounded) {
        u.store(0ull, std::memory_order_relaxed);
    }
    std::fill(s.ranges.small.begin(), s.ranges.small.end(), 0ull);
    std::fill(s.ranges.small_summary.begin(), s.ranges.small_summary.end(), 0ull);
    std::fill(s.ranges.medium.begin(), s.ranges.medium.end(), 0ull);
    std::fill(s.ranges.medium_summary.begin(), s.ranges.medium_summary.end(), 0ull);
    std::fill(s.ranges.large.begin(), s.ranges.large.end(), 0ull);
    for (auto& dset : s.ranges.dedup) {
        dset[0] = {};
        dset[1] = {};
    }
    s.ranges.min_va = ~VAddr{0};
    s.ranges.max_va = 0;
    s.ranges.region_mask = 0;
    s.ranges.generation.store(0ull, std::memory_order_relaxed);
    GetChunkNoteThreadFilter().Clear();
}

void NoteReadRange(VAddr address, u64 size, u64 tick) noexcept {
    State& s = GetState();
    if (size == 0u || address == 0u) {
        return;
    }
    if (ChunkTicksEnabled()) {
        ChunkNoteThreadFilter& flt = GetChunkNoteThreadFilter();
        if (!NoteChunkReadRange(s, flt, address, size, tick)) {
            RaiseUnknown(s, tick);
        }
        RaiseAtomicMaxRelease(s.max_noted, tick);
        return;
    }
    std::scoped_lock lk{s.mutex};
    if (size > MaxRangeBytes) {
        (void)NoteUnbounded(&s, Unbounded::Large);
        RaiseUnknown(s, tick);
    } else {
        const u64 g = s.ranges.Note(address, size, tick);
        s.ranges.FinishNoteBatch(g);
    }
    RaiseAtomicMaxRelease(s.max_noted, tick);
}

bool NoteVSharpWords(const std::array<u32, 4>& words, u64 tick) noexcept {
    State& s = GetState();
    VAddr base = 0;
    u64 size = 0;
    ComputeVSharpByteSpan(words.data(), base, size);
    if (base == 0u || words[2] == 0u || size == 0u) {
        return true;
    }
    if (size > MaxRangeBytes) {
        (void)NoteUnbounded(&s, Unbounded::Large);
        RaiseUnknown(s, tick);
        RaiseAtomicMaxRelease(s.max_noted, tick);
        return false;
    }
    NoteReadRange(base, size, tick);
    return true;
}

u64 NewestOverMock(u64 known_done, u64 (*refresh_fn)(void*) noexcept, void* refresh_ctx,
                   VAddr address, u64 size,
                   bool (*any_ready_backed_fn)(VAddr, u64) noexcept) noexcept {
    State& s = GetState();
    const bool unknown_scoped = bb_env_on("BB_READY_UNKNOWN_SCOPED");
    if (ChunkTicksEnabled()) {
        return NewestOverChunkTicksCore(s, known_done, refresh_fn, refresh_ctx,
                                        any_ready_backed_fn, unknown_scoped, address, size);
    }
    // Legacy rollback (`BB_V2_READY_CHUNK_TICKS=0`): always refreshes semaphore before range check.
    const u64 done = refresh_fn != nullptr ? std::max(known_done, refresh_fn(refresh_ctx)) : known_done;
    std::scoped_lock lk{s.mutex};
    s.checks.fetch_add(1, std::memory_order_relaxed);
    u64 newest = s.ranges.Newest(address, size, done);
    const u64 unk = s.unknown_tick.load(std::memory_order_acquire);
    if (unk > done) {
        const bool applies =
            !unknown_scoped || any_ready_backed_fn == nullptr || any_ready_backed_fn(address, size);
        if (applies) {
            newest = std::max(newest, unk);
        }
    }
    return newest > done ? newest : 0u;
}

u64 UnboundedLargeCount() noexcept {
    return GetState().unbounded[u32(Unbounded::Large)].load(std::memory_order_relaxed);
}

u64 UnknownTickValue() noexcept {
    return GetState().unknown_tick.load(std::memory_order_acquire);
}

#if !defined(BINE_TASK1_STANDALONE_TEST) || defined(BINE_DIRECT_BINDLESS_STANDALONE_TEST)
void NoteReadRangeDirectAware(VAddr address, u64 size, u64 tick,
                              const std::array<u16, 5>& ce_redirected_mask) noexcept {
    (void)ce_redirected_mask;
    if (V2DirectBindless::FastEnabled()) {
        V2DirectBindless::FlushBatchHostWriteBarrier(nullptr, tick);
    }
    NoteReadRange(address, size, tick);
}
#endif

} // namespace TestApi

} // namespace Vulkan::V2ReadyReads

#ifndef BINE_TASK1_STANDALONE_TEST
namespace Vulkan {

void Rasterizer::WaitForReadyReadsOf(VAddr address, u64 size) {
    const GameVkDirect::DirectProfScope bine_wait_ready_prof{
        GameVkDirect::DirectProf::WaitReadyReads};
    if (!V2Ready::Available() || size == 0) {
        FlushPendingGameVkSpans();
        return;
    }
    if (DrawPipe::InPassWorker()) {
        FlushPendingGameVkSpans();
        // Waiting here would hold the worker's segment (and its own unsubmitted pass). The
        // command tasks store a CPU fallback after the GPU instead; count a store that still
        // gets here so a regression shows. The Finish() of BB_V2_READY_WRITE_WAIT=0 is skipped
        // too: on a worker it would wait for a GPU that is waiting for this pass.
        V2ReadyReads::NoteWorkerStore(address, size);
        return;
    }
    if (!V2ReadyReads::RangesWanted()) {
        FlushPendingGameVkSpans();
        // BB_V2_READY_WRITE_WAIT=0: the coarse rule (eb04e8c).
        const u64 start = __rdtsc();
        Finish();
        V2ReadyReads::NoteWait(__rdtsc() - start);
        return;
    }
    if (pending_game_vk.active) {
        bool need_flush = false;
        for (const PendingGameVkSpan& span : pending_game_vk.spans) {
            if (span.span_dedup_reads.active &&
                V2ReadyReads::SpanDedupOverlapsRange(span.span_dedup_reads, address, size)) {
                need_flush = true;
                break;
            }
            for (const GameVkDirect::ReadyDrawReads& read : span.ready_reads) {
                if (read.pipeline != nullptr &&
                    V2ReadyReads::EntryOverlapsRange(*read.pipeline, read.vs_ud, read.ps_ud, true,
                                                     read.ce_redirected_mask, address, size)) {
                    need_flush = true;
                    break;
                }
            }
            if (need_flush) {
                break;
            }
        }
        if (need_flush) {
            FlushPendingGameVkSpans();
        }
    }
    const bool on_b = DrawPipe::OnStageB();
    if (draw_pipe && !on_b) {
        // Every Ready draw before this write must be logged: stage B records them.
        DrainDrawPipe();
    }
    // The test range first: NewestOver resolves the queued draws and moves the ring cursor, so
    // `0|0` (the newest queued draw) would find its tail empty after it.
    u64 tick = V2ReadyReads::TestTick(scheduler);
    tick = std::max(tick, V2ReadyReads::NewestOver(scheduler, address, size));
    if (tick == 0 || scheduler.IsFree(tick)) {
        return;
    }
    const u64 start = __rdtsc();
    // Rasterizer::Finish published on both stages, so does this; the function no-ops elsewhere.
    PublishSignals();
    scheduler.Wait(tick); // submits the tick first when it is still being recorded
    V2ReadyReads::NoteWait(__rdtsc() - start);
}

void Rasterizer::ReadyReadAttribution(VAddr address, u64 size, u64* chunk_tick, u64* page_tick,
                                      u64* exact_tick, u64* recording, u64* done) {
    *chunk_tick = *page_tick = *exact_tick = 0;
    *recording = scheduler.CurrentTick();
    auto* semaphore = scheduler.GetWorkSemaphore();
    semaphore->Refresh();
    *done = semaphore->KnownGpuTick();
    if (!V2Ready::Available() || size == 0 || !V2ReadyReads::RangesWanted()) {
        return;
    }
    const VAddr end = address + size;
    // The same lookup the writer side does, at three granularities (the live table's granules:
    // 256 B up to 64 KiB, 64 KiB above).
    for (u64 c = address >> 16; c <= (end - 1) >> 16; ++c) {
        const VAddr lo = std::max<VAddr>(address, c << 16);
        const VAddr hi = std::min<VAddr>(end, (c + 1) << 16);
        *chunk_tick = std::max(*chunk_tick, V2ReadyReads::NewestOver(scheduler, c << 16, 64_KB));
        for (u64 p = lo >> 12; p <= (hi - 1) >> 12; ++p) {
            const VAddr plo = std::max<VAddr>(lo, p << 12);
            const VAddr phi = std::min<VAddr>(hi, (p + 1) << 12);
            *page_tick = std::max(*page_tick, V2ReadyReads::NewestOver(scheduler, plo, phi - plo));
        }
    }
    *exact_tick = V2ReadyReads::NewestOver(scheduler, address, size);
}

void Rasterizer::WaitForReadyReadsOfNoSubmit(VAddr address, u64 size) {
    const GameVkDirect::DirectProfScope bine_wait_ready_prof{
        GameVkDirect::DirectProf::WaitReadyReads};
    if (!V2Ready::Available() || size == 0) {
        return;
    }
    if (DrawPipe::InPassWorker()) {
        // Its command tasks store after the GPU (the worker's segment must stay open).
        V2ReadyReads::NoteWorkerStore(address, size);
        return;
    }
    const bool ranges = V2ReadyReads::RangesWanted();
    const u64 start = __rdtsc();
    V2ReadyReads::FlushRequests& requests = V2ReadyReads::GetFlushRequests();
    // A long wait prints what is stuck; it never lets the write through (the store follows the
    // fault handler's return, and the queued draws would then read the new bytes).
    const auto watchdog = [this](const char* what, u64 tick, u64 waited) {
        V2ReadyReads::FlushRequests& requests = V2ReadyReads::GetFlushRequests();
        requests.watchdogs.fetch_add(1, std::memory_order_relaxed);
        static std::atomic<u32> reports{0};
        if (reports.fetch_add(1, std::memory_order_relaxed) >= 16) {
            return;
        }
        char name[32] = "?";
        pthread_getname_np(pthread_self(), name, sizeof(name));
        auto* semaphore = scheduler.GetWorkSemaphore();
        semaphore->Refresh();
        u64 issued, served, requested;
        bool queued;
        {
            std::scoped_lock lk{requests.mutex};
            issued = requests.issued;
            served = requests.served;
            queued = requests.queued;
            requested = requests.requested_tick;
        }
        std::printf("Ready CPU-write: %s on thread %s waits %llu ms for the producer (tick %llu, "
                    "recording %llu, handed to the queue %llu, GPU finished %llu, draw pipe %s, "
                    "backlog %llu bytes; requests %llu served %llu queued %d, newest requested "
                    "tick %llu)\n",
                    what, name, (unsigned long long)waited, (unsigned long long)tick,
                    (unsigned long long)scheduler.CurrentTick(),
                    (unsigned long long)scheduler.SubmittedTick(),
                    (unsigned long long)semaphore->KnownGpuTick(),
                    DrawPipeIdle() ? "idle" : "busy",
                    (unsigned long long)(draw_pipe ? draw_pipe->Backlog() : 0),
                    (unsigned long long)issued, (unsigned long long)served, int(queued),
                    (unsigned long long)requested);
        std::fflush(stdout);
    };
    const auto request_flush = [this](u64 tick) -> u64 {
        V2ReadyReads::FlushRequests& requests = V2ReadyReads::GetFlushRequests();
        u64 number;
        bool send = false;
        {
            std::scoped_lock lk{requests.mutex};
            number = ++requests.issued;
            requests.requested_tick = std::max(requests.requested_tick, tick);
            if (!requests.queued) {
                requests.queued = true;
                send = true;
            }
        }
        requests.requests.fetch_add(1, std::memory_order_relaxed);
        if (send) {
            // Stage A, between packets: one ordered task after the draws queued before it. The
            // recording side submits; this thread never records nor submits (ProducerScope).
            liverpool->SendLightCommand([this] { V2ReadyReads::QueueFlushTask(*this); });
        }
        return number;
    };
    // Waits until the flush task numbered `request` ran. A task that snapshotted the requests
    // before this one is asked for again. `stop_when_submitted` keeps the old shortcut for a
    // known tick (a tick below the recording one is already in a submission on its way); the pipe
    // flush waits for the task itself, because only the task proves the queued draws were
    // recorded, and there is no tick to fall back on when the lookup found none.
    const auto wait_flush = [&](u64 request, u64 tick, bool stop_when_submitted) {
        for (;;) {
            bool covered = false;
            {
                std::unique_lock lk{requests.mutex};
                auto next_report =
                    std::chrono::steady_clock::now() + V2ReadyReads::GuestWaitWatchdog;
                while (requests.served < request && requests.queued) {
                    if (requests.cv.wait_until(lk, next_report) == std::cv_status::timeout) {
                        const auto now = std::chrono::steady_clock::now();
                        if (now >= next_report) {
                            lk.unlock();
                            watchdog("a flush request", tick, 5000);
                            lk.lock();
                            next_report = std::chrono::steady_clock::now() +
                                          V2ReadyReads::GuestWaitWatchdog;
                        }
                    }
                }
                covered = requests.served >= request;
            }
            // The flush task ran after the request, or the tick went out meanwhile.
            if (covered || (stop_when_submitted && tick != 0 && scheduler.IsSubmitted(tick))) {
                return;
            }
            // The task's snapshot of the requests was taken before this one: ask once more.
            request = request_flush(tick);
        }
    };
    u64 tick = 0;
    bool waited = false;
    if (ranges) {
        // Stage B logs a draw's reads as it records them. This thread is not stage A: no drain
        // here (DrainDrawPipe is stage A's). The draws committed but not recorded yet are still
        // covered: the flush task below goes after them in the draw pipe.
        tick = V2ReadyReads::TestTick(scheduler);
        tick = std::max(tick, V2ReadyReads::NewestOver(scheduler, address, size));
        if (!DrawPipeIdle()) {
            // A draw is still being recorded, so it is not in the read table: the lookup above
            // cannot see that it reads this range. This is true when it found nothing, and also
            // when its newest answer is an older draw the GPU already finished. The flush task
            // goes after the draws handed over before this write; wait for the task itself, then
            // look again.
            if (V2ReadyReads::PipeWaitWanted()) {
                // The request itself is identified by the submission being recorded: the lookup
                // tick may be 0 or an already finished draw, but the flush covers what this
                // recording hands over before the write.
                const u64 request_tick = scheduler.CurrentTick();
                wait_flush(request_flush(request_tick), request_tick, false);
                waited = true;
                V2ReadyReads::NotePipeBusy(tick == 0, true);
                tick = V2ReadyReads::TestTick(scheduler);
                tick = std::max(tick, V2ReadyReads::NewestOver(scheduler, address, size));
            } else {
                V2ReadyReads::NotePipeBusy(tick == 0, false);
            }
        }
        if (tick == 0 || scheduler.IsFree(tick)) {
            if (waited) {
                V2ReadyReads::NoteWait(__rdtsc() - start);
            }
            return;
        }
    }
    // Only a tick still being recorded needs a flush request: a tick below the recording one is
    // already in a submission on its way to the queue.
    if (!ranges || (!scheduler.IsSubmitted(tick) && tick >= scheduler.CurrentTick())) {
        wait_flush(request_flush(tick), tick, ranges);
        waited = true;
    }
    if (ranges) {
        // No timeout: skipping the submission wait would let the store land under the queued
        // reads. Past a watchdog interval the wait says what is stuck and goes on.
        scheduler.WaitSubmittedNoSubmit(
            tick, V2ReadyReads::GuestWaitWatchdog,
            [&watchdog, tick] { watchdog("a submission handed to the queue", tick, 5000); });
        scheduler.GetWorkSemaphore()->Wait(tick);
        waited = true;
    }
    if (waited) {
        V2ReadyReads::NoteWait(__rdtsc() - start);
    }
}


} // namespace Vulkan
#endif // !BINE_TASK1_STANDALONE_TEST
