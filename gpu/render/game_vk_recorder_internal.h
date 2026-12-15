// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include "render/game_vk_recorder.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <utility>
#include <memory>
#include <mutex>
#include <vector>

#include "buffers/buffer_cache.h"
#include "cp/command_processor.h"
#include "cp/cp_pm4.h"
#include "cp/zero_cp_records.h"
#include "gnm_lib/bbport_gnm_ready.h"
#include "layer/bblayer_gpu_memory.h"
#include "render/bindless.h"
#include "render/game_vk_caches.h"
#include "render/game_vk_directory.h"
#include "render/game_vk_execute.h"
#include "render/game_vk_hook_direct.h"
#include "render/game_vk_stream.h"
#include "render/pipeline.h"
#include "render/pipeline_motion.h"
#include "render/pipeline_rendering_formats.h"
#include "render/scheduler.h"
#include "render/shader_v2.h"
#include "render/v2_bind_tables.h"
#include "render/v2_ready.h"
#include "render/v2_ready_ce_ring.h"
#include "render/v2_ready_census.h"
#include "render/v2_ready_flat.h"
#include "render/v2_vertex_pull.h"
#include "render/v2_ready_gpu_prep.h"
#include "render/v2_ready_reads.h"
#include "render/worker_command_stream.h"
#include "resources/ready_image_values.h"
#include "resources/ready_sampler_values.h"
#include "shader/abi_v2/bindless.h"
#include "shader/abi_v2/ready.h"
#include "shader/v2/plan/sampler_edits.h"
#include "shim/bb_env.h"
#include "shim/bbport_toggles.h"
#include "shim/bine_host_bridge.h"
#include "upscale/motion_history.h"
#include "upscale/ui_composition.h"
#include "vulkan/instance.h"
#include "vulkan/timeline.h"


namespace Vulkan::GameVkDirect {
namespace Detail {

constexpr u32 kChunkSlots = SpanSlots::kChunkSlots;
constexpr u32 kSpanStripes = 128;
constexpr u32 kSpansPerStripe = 128;

struct ReturnedCmd {
    vk::CommandBuffer cmd{};
    u64 retire_tick = 0;
    WorkerCommandStream* primary_stream = nullptr;
};

/// Why an open span was closed: the breakdown Report prints tells a recording bottleneck (many
/// rejected draws) from normal pass bookkeeping.
enum class CloseReason : u8 {
    BreaksOp,
    BreaksReg,
    DrawReject,
    EnvChange,
    Submit,
    CloseHook,
    Rollover,
    ClearState,
    Other
};

inline constexpr u32 kCloseReasonCount = 9;

struct SpanBucket {
    std::mutex mutex;
    std::vector<RecordedSpan> spans;
};

/// A distinct (vs, ps) pair a no_candidate reject named, with how many rejects it caused
/// (BB_GAME_VK_DIRECT_REPORT diagnostics). The table is a small open-addressed set: the level has
/// far more pairs than the old four slots, and the report needs the *hot* ones.
constexpr u32 kMissPairSlots = 512;
struct MissPair {
    std::atomic<u64> key{0};
    std::atomic<u64> vs{0};
    std::atomic<u64> ps{0};
    std::atomic<u64> count{0};
};

struct Counters {
    std::atomic<u64> spans_published{0};
    std::atomic<u64> spans_taken{0};
    std::atomic<u64> spans_executed{0};
    std::atomic<u64> spans_rejected_env{0};
    std::atomic<u64> spans_rejected_pipeline{0};
    std::atomic<u64> spans_rejected_index{0};
    std::atomic<u64> spans_rejected_vfetch{0};
    std::atomic<u64> vfetch_twins_attached{0};
    std::atomic<u64> vfetch_twin_draws{0};
    std::atomic<u64> spans_rejected_limit{0};
    std::atomic<u64> spans_rejected_state{0};
    std::atomic<u64> spans_rejected_execute{0};
    std::atomic<u64> spans_evicted{0};
    std::atomic<u64> verify_checked{0};
    std::atomic<u64> verify_mismatch{0};
    /// Verify mode's per-draw pipeline comparison (one span carries several pipelines): checked
    /// draw selections, mismatches, and recorded draws the ordinary walk never reached.
    std::atomic<u64> verify_pipeline_checked{0};
    std::atomic<u64> verify_pipeline_mismatch{0};
    std::atomic<u64> verify_pipeline_missing{0};
    /// The three reasons behind spans_rejected_env (sums to it).
    std::atomic<u64> env_no_env{0};
    std::atomic<u64> env_jitter{0};
    std::atomic<u64> env_sets{0};
    /// BB_V2_JITTER_SHADER: the scene pass's published jitter came from another frame, so it is
    /// not the phase this frame's pass must hold (see RecordDraw).
    std::atomic<u64> env_jitter_stale{0};
    /// Pipeline reject breakdown (sums to spans_rejected_pipeline).
    std::atomic<u64> pipe_miss{0};
    std::atomic<u64> pipe_ineligible{0};
    std::atomic<u64> pipe_no_plan{0};
    std::atomic<u64> pipe_fmt_mismatch{0};
    /// The pipe_miss sub-reasons: no (vs, ps) template at all, a template whose written statics
    /// match no variant, and a matched candidate whose seeded hash disagreed.
    std::atomic<u64> pipe_miss_nocand{0};
    std::atomic<u64> pipe_miss_statics{0};
    std::atomic<u64> pipe_miss_fetch_addr{0};
    std::atomic<u64> pipe_miss_seed{0};
    std::atomic<u64> pipe_miss_witness{0};
    std::array<std::atomic<u64>, std::size_t(StaticsMismatchKind::Count)> statics_mismatch{};
    /// The draw's motion class did not agree with the entry the lookup/chosen candidate names
    /// (the template seed's registers or the V#s decide it per draw): the draw takes the old path.
    std::atomic<u64> pipe_miss_motion{0};
    /// The motion class of every draw whose registers could carry the motion attachment: the
    /// gated static class D1 records, the dynamic classes it leaves to the ordinary path, and
    /// draws the vertex V#s keep plain.
    std::atomic<u64> motion_static{0};
    std::atomic<u64> motion_dynamic{0};
    std::atomic<u64> motion_plain{0};
    std::atomic<u64> motion_unknown{0};
    /// Draws a matching entry was found for but whose T#/S# registration did not reach an
    /// admitting answer (Missing/ContextUnavailable, or a table that refused the value): the
    /// draw takes the old path instead of recording against unpublished tables.
    std::atomic<u64> pipe_miss_register{0};
    /// BB_GAME_VK_DIRECT_GATE_CHECK: D1-recorded draws whose stage roots/buffers touch CE RAM or
    /// are not backed for the page table (the per-draw gate the old path asks before its Ready
    /// pipeline; the publication path does not).
    std::atomic<u64> gate_ce{0};
    std::atomic<u64> gate_unbacked{0};
    /// BB_GAME_VK_DIRECT_GATE_CHECK: draws the GNM admission refuses (the Ready pipeline's stage
    /// resources were not admitted for this draw, so the old path takes the non-Ready twin).
    std::atomic<u64> gate_admit{0};
    std::atomic<u64> draw_cache_hits{0};
    std::atomic<u64> draw_cache_tag_refresh{0};
    std::atomic<u64> draw_cache_misses{0};
    std::atomic<u64> draw_cache_miss_wmemo{0};
    std::atomic<u64> draw_cache_miss_mat_hash{0};
    std::atomic<u64> draw_cache_miss_key{0};
    std::atomic<u64> draw_cache_miss_dir_gen{0};
    std::atomic<u64> draw_cache_miss_epoch{0};
    std::atomic<u64> draw_cache_miss_tag{0};
    std::atomic<u64> draw_cache_miss_indirect{0};
    std::atomic<u64> draw_cache_miss_self_ver{0};
    std::atomic<u64> dirty_fp_total{0};
    std::atomic<u64> dirty_fp_pipe{0};
    std::atomic<u64> dirty_fp_mat{0};
    std::atomic<u64> dirty_fp_mru{0};
    std::atomic<u64> dirty_fp_dyn{0};
    std::atomic<u64> dirty_fp_vb{0};
    std::atomic<u64> dirty_fp_ud{0};
    std::array<std::atomic<u64>, std::size_t(DirtyFastPathMiss::Count)> dirty_fp_miss{};
    std::atomic<u64> gate_unready{0};
    /// Draws with a nonzero base vertex/base instance read from the fetch shader's user-data
    /// SGPRs (the class the ordinary path's GetDrawOffsets passes as firstVertex/firstInstance).
    std::atomic<u64> draw_base_vertex{0};
    std::atomic<u64> draw_base_instance{0};
    /// no_candidate subtypes: one of the two program addresses is zero in the sliced shadow.
    std::atomic<u64> pipe_miss_ps_zero{0};
    std::atomic<u64> pipe_miss_vs_zero{0};
    std::atomic<u64> pipe_miss_pair_unknown{0};
    /// no_candidate pairs by what the template table knows about them (indexed by TemplatePair):
    /// Unknown means the pair was never published, so only the inline path can teach it; the
    /// other kinds have variants and need their statics matched instead. Counted at reject time,
    /// independent of whether the bounded pair table below still had room for the pair.
    std::array<std::atomic<u64>, 4> pipe_miss_pair_kind{};
    /// no_candidate pairs (diagnostics): a bounded set of distinct pairs with their reject counts.
    std::array<MissPair, kMissPairSlots> pipe_miss_pair{};
    /// BB_GAME_VK_DIRECT_REPORT periodic samples: total printed beyond the boot budget.
    std::atomic<u32> reject_samples{0};
    /// Execute reject breakdown (sums to spans_rejected_execute).
    std::atomic<u64> exec_hash_static{0};
    std::atomic<u64> exec_hash_dynamic{0};
    std::atomic<u64> exec_mem{0};
    std::atomic<u64> exec_epoch{0};
    std::atomic<u64> exec_ready_seq{0};
    std::atomic<u64> exec_formats{0};
    std::atomic<u64> exec_other{0};
    /// BB_GAME_VK_DIRECT: a flushed batch whose Ready registration sequence was still not
    /// published after its PreparePass (a fatal table failure): its draws read NoIndex. Counted
    /// instead of silently misrendering; the guest packets were already skipped.
    std::atomic<u64> flush_ready_uncovered{0};
    std::array<std::atomic<u64>, kCloseReasonCount> close_reasons{};
    /// The CloseReason::Other breakdown: a span that ended because the walk lost continuity, a
    /// packet word did not classify, or the thread switched DCB/imported stream.
    std::atomic<u64> other_non_contig{0};
    std::atomic<u64> other_invalid{0};
    std::atomic<u64> other_dcb_switch{0};
    std::atomic<u64> multidraw_batches{0};
    std::atomic<u64> multidraw_draws{0};
    std::atomic<u64> multidraw_saved_cmds{0};
    std::atomic<u64> other_imported_switch{0};
    /// OnSubmitGfx found another thread's context with an open span inside the submitted range.
    std::atomic<u64> other_ctx_open_at_submit{0};
    /// OnSubmitGfx closed such a span itself (BB_GAME_VK_DIRECT_SUBMIT_CLOSE).
    std::atomic<u64> other_ctx_closed_at_submit{0};
    /// Why a pre-dispatch-ready span did not execute inside the open secondary pass.
    std::array<std::atomic<u64>, u32(InPassMiss::Count)> in_pass_miss{};
    /// A continuing span was closed by a packet a secondary cannot carry, by opcode: the report
    /// names the packets that split spans instead of leaving the cost unexplained.
    std::array<std::atomic<u64>, 256> breaks_op_opcode{};
    /// The same breaks for SetContextReg, by kPassRanges sub-group (BreaksSpanPassRangeBucket).
    std::array<std::atomic<u64>, 7> breaks_pass_bucket{};
    /// BB_PASS_DB_CTL_FILTER + BB_PASS_BREAK_TRACE: span breaks the filter prevented, split by the
    /// word the ordinary rule would have split on (DB_RENDER_CONTROL / CB_SHADER_MASK).
    std::atomic<u64> breaks_prevented_db_ctl{0};
    std::atomic<u64> breaks_prevented_cb_smask{0};
    /// Batching (BB_GAME_VK_DIRECT_BATCH): pass instances executed and the spans/chunks they held.
    std::atomic<u64> batch_flushes{0};
    std::atomic<u64> batched_spans{0};
    std::atomic<u64> batched_chunks{0};
    std::atomic<u64> batched_dispatches{0};
    /// BB_GAME_VK_DIRECT_PREDISPATCH: compute waves dispatched ahead of a pass, the chunks they
    /// covered, and spans executed inside an already open secondary-contents pass.
    std::atomic<u64> predispatch_waves{0};
    std::atomic<u64> predispatch_chunks{0};
    std::atomic<u64> predispatch_dispatches{0};
    std::atomic<u64> hp_fail_multi{0};
    std::atomic<u64> hp_fail_storage{0};
    std::atomic<u64> hp_fail_pending{0};
    std::atomic<u64> hp_fail_ord8{0};
    std::atomic<u64> hp_fail_snap{0};
    std::atomic<u64> in_pass_spans{0};
    /// BB_GAME_VK_DIRECT_PROFILE: per-site CPU nanoseconds and call counts (never TLS: the
    /// buckets are read and written by every game and GPU thread through the atomics).
    std::array<std::atomic<u64>, u32(DirectProf::Count)> prof_ns{};
    std::array<std::atomic<u64>, u32(DirectProf::Count)> prof_calls{};
    /// Zero-AB telemetry (BB_GAME_VK_DIRECT_REPORT=1): relaxed atomics, zero cost when off.
    std::atomic<u64> zero_ab_frames{0};
    std::atomic<u64> zero_ab_span_draws{0};
    std::atomic<u64> zero_ab_inline_draws{0};
    std::atomic<u64> zero_ab_special_filter{0};
    std::array<std::atomic<u64>, std::size_t(ZeroAbInlineReason::Count)> zero_ab_reasons{};
    std::atomic<u64> zero_ab_exec_mem_src_vb{0};
    std::atomic<u64> zero_ab_exec_mem_src_ib{0};
    std::atomic<u64> zero_ab_exec_mem_false_col{0};
    std::atomic<u64> zero_ab_exec_mem_true_vb{0};
    std::atomic<u64> zero_ab_exec_mem_true_ib{0};
    std::atomic<u64> zero_ab_gpu_vb_twin_draws{0};
    std::atomic<u64> zero_ab_gpu_vb_hw_draws{0};
    std::atomic<u64> read_vb_mirror_draws{0};
    std::atomic<u64> zero_ab_gpu_ib_mirror_draws{0};
    std::atomic<u64> zero_ab_no_a_draws{0};
    std::atomic<u64> dcb_dwords_skipped{0};
    std::atomic<u64> dcb_dwords_fast_packets{0};
    std::atomic<u64> dcb_dwords_non_draw{0};
    std::atomic<u64> shadow_skipped_submits{0};
    std::atomic<u64> shadow_run_submits{0};

    void Reset();
};

extern Counters g_count;
extern std::atomic<bool> g_initialized;
extern std::atomic<bool> g_recorder_shutting_down;
extern std::mutex g_registry_mutex;
extern std::vector<std::shared_ptr<GameThreadCtx>> g_registry;
extern std::atomic<u32> g_open_spans_count;
extern const Instance* g_instance;
extern Scheduler* g_scheduler;
extern BbLayer::GpuMemory* g_gpu_memory;
extern VideoCore::BufferCache* g_buffer_cache;
extern DynamicDeviceCaps g_caps;

/// Lock-free 2-way set-associative table of 4 KiB pages (va >> 12) that had a GPU write hit
/// in TryExecuteSpan, so RecordDraw switches only draws reading those VAs (not the whole
/// pipeline) to pulled twin or mirror IB.
struct GpuWrittenPageTable {
    static constexpr u32 kSets = 1024;
    static constexpr u32 kWays = 8;
    static constexpr u32 kPageShift = 12;
    static constexpr u32 kChunkPageShift = 4; ///< 16 pages = 64 KiB chunk bloom granularity
    static constexpr u32 kChunkBloomWords = 512; ///< 32768 bits = 4 KiB L1-resident filter
    static constexpr u32 kChunkBloomBits = kChunkBloomWords * 64;
    static constexpr u32 kSuperRegionShift = 26; ///< 64 MiB super-regions
    static constexpr u64 kMaxPagesPerRange = 256;
    static constexpr u32 kMaxLargeRanges = 32;

    /// 32-byte L1 bitfilter over 256 x 64 MiB super-regions (16 GiB active window modulo-folded
    /// across the full 40-bit guest VA space so 0 false negatives occur at any guest address).
    alignas(64) std::array<std::atomic<u64>, 4> super_mask{};
    /// 4 KiB L1 bitfilter over 32768 x 64 KiB chunks (2 GiB modulo-folded, 0 false negatives).
    alignas(64) std::array<std::atomic<u64>, kChunkBloomWords> chunk_bloom{};
    std::array<std::atomic<u64>, kSets * kWays> pages{};
    struct LargePageRange {
        std::atomic<u64> first_page{0};
        std::atomic<u64> last_page{0};
    };
    std::array<LargePageRange, kMaxLargeRanges> large_ranges{};
    std::atomic<u32> large_range_count{0};
    std::atomic<u32> evict_toggle{0};
    std::atomic<u64> version{0};

    [[nodiscard]] u64 Version() const noexcept {
        return version.load(std::memory_order_acquire);
    }

    static constexpr u32 SetIndex(u64 page_key) noexcept {
        u64 h = page_key * 0x9E3779B97F4A7C15ull;
        h ^= h >> 30;
        return u32(h) & (kSets - 1);
    }

    void NoteSuperRegion(u64 super_idx) noexcept {
        const u32 idx = u32(super_idx) & 255u;
        super_mask[idx >> 6].fetch_or(1ull << (idx & 63u), std::memory_order_release);
    }

    void NoteChunkBloom(u64 page) noexcept {
        const u32 cidx = u32(page >> kChunkPageShift) & (kChunkBloomBits - 1u);
        chunk_bloom[cidx >> 6].fetch_or(1ull << (cidx & 63u), std::memory_order_release);
    }

    [[nodiscard]] bool ChunkBloomHas(u64 chunk_idx) const noexcept {
        const u32 cidx = u32(chunk_idx) & (kChunkBloomBits - 1u);
        return (chunk_bloom[cidx >> 6].load(std::memory_order_acquire) &
                (1ull << (cidx & 63u))) != 0;
    }

    void BumpVersion() noexcept {
        u64 v = version.load(std::memory_order_relaxed);
        while (!version.compare_exchange_weak(v, (v + 2) | 1ull, std::memory_order_release,
                                              std::memory_order_relaxed)) {}
    }

    void InsertPage(u64 page) noexcept {
        NoteSuperRegion(page >> (kSuperRegionShift - kPageShift));
        NoteChunkBloom(page);
        const u64 key = page + 1; // 0 means empty
        const u32 base = SetIndex(key) * kWays;
        u32 free_way = kWays;
        for (u32 w = 0; w < kWays; ++w) {
            const u64 cur = pages[base + w].load(std::memory_order_relaxed);
            if (cur == key) {
                return;
            }
            if (cur == 0 && free_way == kWays) {
                free_way = w;
            }
        }
        if (free_way < kWays) {
            pages[base + free_way].store(key, std::memory_order_release);
        } else {
            const u32 way = evict_toggle.fetch_add(1, std::memory_order_relaxed) & (kWays - 1u);
            pages[base + way].store(key, std::memory_order_release);
        }
        BumpVersion();
    }

    [[nodiscard]] bool ContainsPageOnly(u64 page) const noexcept {
        const u64 key = page + 1;
        const u32 base = SetIndex(key) * kWays;
        for (u32 w = 0; w < kWays; ++w) {
            if (pages[base + w].load(std::memory_order_acquire) == key) {
                return true;
            }
        }
        return false;
    }

    [[nodiscard]] bool ContainsPage(u64 page) const noexcept {
        if (ContainsPageOnly(page)) {
            return true;
        }
        const u32 n_large =
            std::min<u32>(large_range_count.load(std::memory_order_acquire), kMaxLargeRanges);
        for (u32 i = 0; i < n_large; ++i) {
            const u64 fp = large_ranges[i].first_page.load(std::memory_order_acquire);
            const u64 lp = large_ranges[i].last_page.load(std::memory_order_acquire);
            if (lp != 0 && page + 1 >= fp && page + 1 <= lp) {
                return true;
            }
        }
        return false;
    }

    void NoteRange(u64 begin, u64 end) noexcept {
        if (end <= begin) {
            return;
        }
        const u64 first_super = begin >> kSuperRegionShift;
        const u64 last_super = (end - 1) >> kSuperRegionShift;
        const u64 max_super = std::min<u64>(last_super, first_super + u64{255});
        for (u64 s = first_super; s <= max_super; ++s) {
            NoteSuperRegion(s);
        }
        const u64 first_page = begin >> kPageShift;
        const u64 last_page = (end - 1) >> kPageShift;
        if (last_page - first_page >= kMaxPagesPerRange) {
            const u32 slot =
                large_range_count.fetch_add(1, std::memory_order_relaxed) & (kMaxLargeRanges - 1u);
            large_ranges[slot].first_page.store(first_page + 1, std::memory_order_release);
            large_ranges[slot].last_page.store(last_page + 1, std::memory_order_release);
            InsertPage(first_page);
            InsertPage(last_page);
            BumpVersion();
            return;
        }
        for (u64 p = first_page; p <= last_page; ++p) {
            InsertPage(p);
        }
    }

    [[nodiscard]] bool ContainsRange(u64 va, u64 size) const noexcept {
        if (va == 0 || size == 0) {
            return false;
        }
        static const bool use_bloom = !bb_env_off("BB_GPU_WRITTEN_CHUNK_BLOOM");
        if (use_bloom && (version.load(std::memory_order_acquire) & 1ull) == 0) {
            return false;
        }
        const u64 last_byte = (size - 1 > ~u64{0} - va) ? ~u64{0} : (va + size - 1);
        const u64 first_super = va >> kSuperRegionShift;
        const u64 last_super = last_byte >> kSuperRegionShift;
        if (first_super == last_super) {
            const u32 idx = u32(first_super) & 255u;
            if ((super_mask[idx >> 6].load(std::memory_order_acquire) &
                 (1ull << (idx & 63u))) == 0) {
                return false;
            }
        } else {
            bool any_super = false;
            const u64 max_super = std::min<u64>(last_super, first_super + u64{255});
            for (u64 s = first_super; s <= max_super; ++s) {
                const u32 idx = u32(s) & 255u;
                if ((super_mask[idx >> 6].load(std::memory_order_acquire) &
                     (1ull << (idx & 63u))) != 0) {
                    any_super = true;
                    break;
                }
            }
            if (!any_super) {
                return false;
            }
        }
        const u64 first_page = va >> kPageShift;
        const u64 last_page = last_byte >> kPageShift;
        const u32 n_large =
            std::min<u32>(large_range_count.load(std::memory_order_acquire), kMaxLargeRanges);
        for (u32 i = 0; i < n_large; ++i) {
            const u64 fp = large_ranges[i].first_page.load(std::memory_order_acquire);
            const u64 lp = large_ranges[i].last_page.load(std::memory_order_acquire);
            if (lp != 0 && first_page + 1 <= lp && last_page + 1 >= fp) {
                return true;
            }
        }
        if (last_page - first_page >= kMaxPagesPerRange) {
            if (use_bloom) {
                return (ChunkBloomHas(first_page >> kChunkPageShift) &&
                        ContainsPageOnly(first_page)) ||
                       (ChunkBloomHas(last_page >> kChunkPageShift) &&
                        ContainsPageOnly(last_page));
            }
            return ContainsPage(first_page) || ContainsPage(last_page);
        }
        if (use_bloom) {
            for (u64 p = first_page; p <= last_page;) {
                const u64 chunk = p >> kChunkPageShift;
                const u64 chunk_end = std::min<u64>(last_page, ((chunk + 1) << kChunkPageShift) - 1);
                if (!ChunkBloomHas(chunk)) {
                    p = chunk_end + 1;
                    continue;
                }
                for (; p <= chunk_end; ++p) {
                    if (ContainsPageOnly(p)) {
                        return true;
                    }
                }
            }
            return false;
        }
        for (u64 p = first_page; p <= last_page; ++p) {
            if (ContainsPage(p)) {
                return true;
            }
        }
        return false;
    }

    void Reset() noexcept {
        for (std::atomic<u64>& m : super_mask) {
            m.store(0, std::memory_order_relaxed);
        }
        for (std::atomic<u64>& m : chunk_bloom) {
            m.store(0, std::memory_order_relaxed);
        }
        for (std::atomic<u64>& slot : pages) {
            slot.store(0, std::memory_order_relaxed);
        }
        for (LargePageRange& lr : large_ranges) {
            lr.first_page.store(0, std::memory_order_relaxed);
            lr.last_page.store(0, std::memory_order_relaxed);
        }
        large_range_count.store(0, std::memory_order_relaxed);
        u64 v = version.load(std::memory_order_relaxed);
        while (!version.compare_exchange_weak(v, (v + 2) & ~1ull, std::memory_order_release,
                                              std::memory_order_relaxed)) {}
    }
};

extern GpuWrittenPageTable g_gpu_vb_table;
extern GpuWrittenPageTable g_gpu_ib_table;
extern std::unique_ptr<std::array<SpanBucket, kSpanStripes>> g_spans;

constexpr u32 kUnboundPageStripes = 256;
struct UnboundEntry {
    u64 start_addr = 0;
    u32 dwords = 0;
    u64 publish_seq = 0;
};
struct UnboundStripe {
    std::mutex mutex;
    std::vector<UnboundEntry> entries;
    std::atomic<u32> approx_count{0};
};
extern std::unique_ptr<std::array<UnboundStripe, kUnboundPageStripes>> g_unbound_pages;

inline UnboundStripe& UnboundStripeOf(u64 page) noexcept {
    return (*g_unbound_pages)[u32(page) & (kUnboundPageStripes - 1)];
}

extern std::atomic<u64> g_frame_index;
extern std::atomic<u64> g_session;
extern std::atomic<u64> g_active_session;
extern thread_local std::shared_ptr<GameThreadCtx> t_ctx_owner;
extern thread_local GameThreadCtx* t_ctx_fast;
extern thread_local u64 t_ctx_session;
extern std::atomic<int> g_witness_ext_override;
extern std::atomic<bool> g_multi_draw_enabled;
extern std::atomic<u32> g_max_multi_draw_batch;

/// BB_GAME_VK_DIRECT_PROFILE: time spent on the game threads' recording path. Per-context plain
/// u64 counters (written under ctx_mutex, read by Report) instead of one atomic shared by every
/// GX thread: an enabled profile must not add false sharing to the path it measures.
enum class RecordProf : u8 {
    Hook,
    WalkTo,
    RecordDraw,
    ReadPassEnv,
    StateDecode,
    PathALookup,
    PathBLookup,
    WitnessCheck,
    SeedApply,
    HashStatic,
    RegisterRes,
    ResolveVb,
    ResolveIndex,
    SpanBegin,
    PrepRow,
    HashDynamic,
    VkRecord,
    VkCalls,
    VkBeginEnd,
    Publish,
    DeltaCommit,
    ObserveRange,
    DrawCacheLookup,
    SecondaryBegin,
    Count
};
inline constexpr u32 kRecordProfCount = u32(RecordProf::Count);

} // namespace Detail

enum class MotionClass : u8 { Plain, Static, Dynamic, Unknown };

struct GameThreadCtx {
    /// The registry's reference, so a deferred retirement can lock the owner only if the session
    /// still owns it (see DeferSpanRetire). Weak: it must not keep the context alive by itself.
    std::weak_ptr<GameThreadCtx> self;
    /// Guards the context's mutable state (pool, owned, free_cmds, streams, build,
    /// last_range_*, effective_regs, packet_words). OnSubmitGfx may close another thread's open
    /// span; the strict order is: g_registry_mutex before ctx_mutex, never held together, and
    /// only one ctx_mutex at a time. Report takes ctx_mutex then return_mutex.
    std::mutex ctx_mutex;
    /// Lightweight exclusive gate between the owner thread's lock-free non-breaking setter fast
    /// path and cross-thread `CloseSpan` / `RecorderShutdown` holding `ctx_mutex`.
    std::atomic_flag fast_lock = ATOMIC_FLAG_INIT;
    std::atomic<bool> live{true};
    /// The open span's guest address, published so OnSubmitGfx can name another thread's span
    /// still open inside the submitted range without walking that context's build.
    std::atomic<bool> has_open_span{false};
    std::atomic<u64> open_span_addr{0};
    vk::UniqueCommandPool pool{};
    std::vector<vk::CommandBuffer> owned{};
    /// Heap-allocated primary WorkerCommandStream pool (0 bytes in TLS).
    std::unique_ptr<WorkerPrimaryPool> primary_pool{};

    /// Both lists live behind `return_mutex`: the GPU thread (and, on bucket eviction, another
    /// game thread) only pushes into `returned`; the owner drains it once per span close and
    /// moves an entry into `free_cmds` only after the scheduler says its tick is free.
    std::mutex return_mutex;
    std::vector<Detail::ReturnedCmd> returned{};
    /// Idle buffers with the tick their last use was retired at: under BB_GAME_VK_DIRECT_TICK_CHECK
    /// reuse asserts the GPU passed it (a zero tick is a buffer never submitted).
    std::vector<Detail::ReturnedCmd> free_cmds{};

    /// The DCBs this thread walks; each keeps its own shadow and cursor (heap-allocated).
    DcbStreamTable streams{};

    /// The last DCB range this thread registered through a hooked `dcb.*` call: the fast path of
    /// ObserveDcbRange (no lookup, no walk when the same call repeats).
    u64 last_range_dcb = 0;
    u64 last_range_begin = 0;
    u64 last_range_end = 0;

    /// Per-thread UI-phase prediction for `EffectivePassScale` ahead of `bb:GpuComm`.
    bool predicted_ui_phase = false;
    bool ui_phase_overridden_by_scene = false;
    u32 last_env_ui_phase = 0;
    u64 last_ui_env_frame = 0;

    /// Per-thread seqlock cache for `ScenePassEnvSnapshot` (avoids per-draw fence + copy).
    struct ScenePassEnvCache {
        u64 seq = 0;
        bool valid = false;
        u32 scene_guest_width = 0;
        u32 scene_guest_height = 0;
        u32 configured_scene_size = 0;
        std::array<float, 2> configured_scene_scale{1.0f, 1.0f};
        std::array<u64, Gcn::NUM_COLOR_BUFFERS> color_addrs{};
        u64 depth_addr = 0;
    } scene_env_cache{};

    /// 1-entry memo for `EffectivePassScale` across consecutive draws in the same pass.
    struct PassScaleMemo {
        bool valid = false;
        bool clear_state_seen = false;
        bool is_shadow_regs = false;
        bool has_ps = false;
        bool could_be_ui_trigger = false;
        bool predicted_ui_phase = false;
        bool ui_phase_overridden_by_scene = false;
        u64 pass_env_seq = 0;
        u64 scene_env_seq = 0;
        u64 stream_serial = 0;
        u64 seed_version = 0;
        u64 dynamic_version = 0;
        u64 pass_scale_version = 0;
        const PublishedPipeline* seeded_pub = nullptr;
        u64 seeded_static_version = 0;
        u64 seeded_dynamic_version = 0;
        u64 vs_hash = 0;
        std::array<float, 2> scale{1.0f, 1.0f};
        u32 scene_size = 0;
    } pass_scale_memo{};

    struct Build {
        bool open = false;
        RecordedSpan span{};
        SpanSlots slots{};
        vk::CommandBuffer cmdbuf{};
        WorkerCommandStream* primary_stream = nullptr;
        PrimaryPassSignature primary_sig{};
        bool has_primary_sig = false;
        vk::CommandBufferInheritanceInfo inheritance{};
        vk::CommandBufferInheritanceRenderingInfo rendering{};
        vk::Pipeline last_pipeline{};
        u64 last_dynamic_hash = 0;
        /// The pass push constants last emitted into this secondary: a new span starts from its
        /// recorded block, and a draw whose viewport/scale moved pushes an update.
        Shader::AbiV2::ReadyCompactPassPush last_cpass{};
        u64 last_cpass_bda = 0;
        struct HwVbTableStamp {
            u64 va = 0;
            u32 bytes = 0;
            u64 stamp = 0;
        };
        bool chunk_inputs_omitted = false;
        bool prologue_host_barrier_emitted = false;
        u64 span_seq = 0;
        bool flat_chunk_dedup_ok = false;
        V2ReadyReads::SpanChunkDedupSet read_chunk_dedup{};
        bool has_last_resolved_hw_vb = false;
        const PublishedPipeline* last_resolved_hw_vb_pub = nullptr;
        u64 last_resolved_hw_vb_src_ver = 0;
        u64 last_resolved_hw_vb_gpu_vb_ver = 0;
        u32 last_resolved_hw_vb_step0 = 0;
        u32 last_resolved_hw_vb_step1 = 0;
        u16 last_resolved_hw_vb_sgpr_mask = 0;
        u8 last_resolved_hw_vb_table_count = 0;
        std::array<HwVbTableStamp, 4> last_resolved_hw_vb_tables{};
        bool last_resolved_hw_vb_has_mirror = false;
        bool last_resolved_hw_vb_has_barrier = false;
        u64 last_resolved_hw_vb_mirror_ver = 0;
        /// The colour write masks the dynamic state most recently carried (has_last_write_masks:
        /// dynamic state was emitted at all).
        std::array<vk::ColorComponentFlags, Gcn::NUM_COLOR_BUFFERS> last_write_masks{};
        bool has_last_write_masks = false;
        EmittedDynamicState dyn_state{};
        bool any_draw = false;
        /// The last vkCmdBindIndexBuffer this secondary emitted: the same binding is not re-sent.
        vk::Buffer last_index_buffer{};
        u64 last_index_offset = 0;
        vk::IndexType last_index_type = vk::IndexType::eUint16;
        bool has_last_index = false;
        /// The last vkCmdSetVertexInputEXT / vkCmdBindVertexBuffers2 this secondary emitted.
        bool has_last_vertex_input = false;
        u64 last_vertex_input_hash = 0;
        std::array<vk::Buffer, kMaxHwVertexAttributes> last_vb_buffers{};
        std::array<vk::DeviceSize, kMaxHwVertexAttributes> last_vb_offsets{};
        std::array<vk::DeviceSize, kMaxHwVertexAttributes> last_vb_sizes{};
        u32 last_vb_count = 0;
        /// The register writes up to the last accepted draw; PublishBuild finalizes it.
        SpanDeltaTracker delta{};
        /// Intra-secondary ZPASS_DONE / PIXEL_PIPE_STAT_DUMP occlusion segment state.
        SpanOcclusionCoalescer occ{};
        std::vector<u32> occ_allocated_slots{};
        std::vector<SpanOcclusionEventRecord> occ_recorded_events{};
        /// FNV-1a of the packets walked since `span.start_addr`: `pending_*` covers every word
        /// seen so far, `committed_*` only the words up to the last accepted draw (what the
        /// published span covers). The digest is folded in while the guest still owns the
        /// packets, never re-read at publication: a ring-buffer rollover may have overwritten
        /// them by then.
        u64 pending_hash = 0;
        u32 pending_dwords = 0;
        u64 committed_hash = 0;
        u32 committed_dwords = 0;
        u32 committed_first_word = 0;
        u32 committed_last_word = 0;
        u64 last_noted_ib_va = 0;
        u64 last_noted_ib_size = 0;
        u64 last_noted_vb_begin = 0;
        u64 last_noted_vb_end = 0;
        const PublishedPipeline* last_hw_vb_pub = nullptr;
        u64 last_hw_vb_first_block = 0;
        u64 last_hw_vb_end_block = 0;
        u32 last_emitted_draw_id = ~0u;
        bool multi_draw_dedup_draw_id = false;
        MultiDrawCoalescer multi_draw{};

        /// BB_GAME_VK_HOTPATH_V3: O(1) generation-stamped exact dedup for `span.mirror_refs`
        /// (replaces O(N^2) linear scan on every VB/IB/indirect draw; 0 B in PT_TLS).
        struct MirrorRefDedup {
            static constexpr u32 kSlots = 256u;
            struct Entry {
                u32 gen = 0;
                u64 va = 0;
                u64 size = 0;
                u64 buf = 0;
            };
            u32 cur_gen = 1u;
            std::array<Entry, kSlots> slots{};

            void Reset() noexcept {
                if (++cur_gen == 0u) [[unlikely]] {
                    cur_gen = 1u;
                    for (auto& e : slots) {
                        e.gen = 0u;
                    }
                }
            }

            [[nodiscard]] bool TryMark(u64 va, u64 size, vk::Buffer buffer) noexcept {
                const u64 b = reinterpret_cast<u64>(static_cast<VkBuffer>(buffer));
                const u64 h = (va >> 4) ^ (size * 0x9E3779B97F4A7C15ull) ^
                              (b * 0xBF58476D1CE4E5B9ull);
                Entry& e = slots[static_cast<u32>((h ^ (h >> 16)) & (kSlots - 1u))];
                if (e.gen == cur_gen && e.va == va && e.size == size && e.buf == b) {
                    return false;
                }
                e.gen = cur_gen;
                e.va = va;
                e.size = size;
                e.buf = b;
                return true;
            }
        } mirror_ref_dedup{};

        void AddMirrorRef(u64 va, u64 size, vk::Buffer buffer, vk::DeviceSize offset,
                          bool allow_unsettled) noexcept {
            if (va == 0 || size == 0 || !buffer) {
                return;
            }
            if (GameVkHotpathV3Enabled()) [[likely]] {
                if (!mirror_ref_dedup.TryMark(va, size, buffer)) {
                    return;
                }
                if (span.mirror_refs.capacity() < 32u) [[unlikely]] {
                    span.mirror_refs.reserve(32u);
                }
                span.mirror_refs.push_back({va, size, buffer, offset, allow_unsettled});
                return;
            }
            for (const auto& r : span.mirror_refs) {
                if (r.va == va && r.size == size && r.buffer == buffer) {
                    return;
                }
            }
            if (GameVkHotpathV2Enabled() && span.mirror_refs.capacity() < 16u) [[unlikely]] {
                span.mirror_refs.reserve(16u);
            }
            span.mirror_refs.push_back({va, size, buffer, offset, allow_unsettled});
        }

        /// BB_GAME_VK_DIRTY_FASTPATH=1: VKD3D-style per-span last-draw cache (heap-allocated inside
        /// GameThreadCtx, 0 bytes in PT_TLS). Reset on span open/close, gap fallback, or reject.
        struct DirtyFastPath {
            DirtyFastPathKey key{};
            u32 entry_generation = 0;
            u64 scene_env_seq = 0;
            ResCache::Epoch res_epoch{};
            const PublishedPipeline* pub = nullptr;
            DrawCache::Entry* draw_cache_slot = nullptr;
            PipelineRenderingFormats masked_formats{};
            u64 formats_hash = 0;
            u8 effective_motion_class = 0;
            u64 draw_ready_req_seq = 0;
            std::array<float, 2> effective_scale{1.0f, 1.0f};
            u32 effective_scene_size = 0;
            u64 dynamic_hash = 0;
            std::array<vk::ColorComponentFlags, Gcn::NUM_COLOR_BUFFERS> live_write_masks{};
            bool use_pulled_twin = false;
            bool use_hw_vi = false;
            u64 vb_source_version = 0;
            bool draw_has_mirror_vb = false;
            bool draw_has_read_vb_mirror = false;
            bool draw_has_vb_barrier = false;
            u64 draw_mirror_valid_version = 0;
            u64 gpu_vb_table_ver = 0;
            u64 material_hash = 0;
            const FetchWitness* fetch_witness = nullptr;
            const ProgramWitness* vs_witness = nullptr;
            const ProgramWitness* ps_witness = nullptr;
            bool srt_valid = false;
            u8 srt_root_count = 0;
            std::array<u64, 8> srt_roots{};
            std::array<u32, 8> srt_sizes{};
            std::array<u64, 8> srt_epochs{};
            bool has_last_direct_row = false;
            u32 last_direct_slot = 0;
            u64 last_direct_inv_epoch = 0;
            u64 last_direct_resolve_snapshot = 0;
            u64 last_direct_bindless_gen = 0;
            u64 last_direct_cpu_epoch = 0;
            u64 last_direct_gpu_ver = 0;
            u32 last_direct_table_epoch = 0;
            bool last_direct_typed_hw = false;
            bool last_direct_nested_srt = false;
            DrawResTags res_tags{};
            HostRowIndices host_indices{};
            bool has_material_snapshot = false;
            bool material_from_draw_cache = false;
            bool motion_possible_in_pass = false;
            PipeMruCache pipe_mru{};

            void Reset() noexcept {
                key.valid = false;
                key.material_independent = false;
                pub = nullptr;
                draw_cache_slot = nullptr;
                vs_witness = nullptr;
                srt_valid = false;
                srt_root_count = 0;
                has_last_direct_row = false;
                last_direct_slot = 0;
                has_material_snapshot = false;
                material_from_draw_cache = false;
                motion_possible_in_pass = false;
                if (!DirtyFastPathV2Enabled()) {
                    pipe_mru.Reset();
                }
            }
        } dirty_fastpath{};
    } build{};
    /// Template-seeded register state for a sliced DCB (heap: never a thread_local, the port's
    /// TLS is size-checked). Initialized once with the CLEAR_STATE defaults.
    std::unique_ptr<Gcn::Regs> effective_regs{};
    /// Scratch: the words of one walked packet, before it is known whether the packet is in
    /// the open span (a rejected draw closes it).
    std::vector<u32> packet_words{};

    /// BB_GAME_VK_DIRECT_PROFILE: per-thread recording cost. The counters are per context (only
    /// its GX thread writes them; Report clears them), so there is no cross-thread contention on
    /// a shared cache line. Atomic only because the lock-free ObserveDcbRange fast path records
    /// without ctx_mutex while Report may read under it.
    std::array<std::atomic<u64>, Detail::kRecordProfCount> prof_ns{};
    std::array<std::atomic<u64>, Detail::kRecordProfCount> prof_calls{};
    std::array<std::atomic<u64>, Detail::kRecordProfCount> prof_draw_self_ns{};
    /// Draws this context walked and recorded. Per-context (no atomics on a shared line);
    /// Report sums them across the registry.
    u64 observed_draws = 0;
    u64 recorded_draws = 0;
    /// Per-thread HookDirect counters (owner-thread only, flushed in batches to avoid shared
    /// atomic contention on hot state setters).
    u64 hd_covered_bytes = 0;
    u64 hd_gap_bytes = 0;
    u64 hd_gap_packets = 0;
    u64 hd_direct_draws = 0;
    u64 hd_fallback_draws = 0;

    /// BB_GAME_VK_DIRECT_SEED_CACHE: the last template-seeded register file Path B built.
    /// `version` is the stream's seed_version at the time: while it is unchanged the seed, the
    /// chosen pipeline variant and the dynamic-state hash are still exactly what this draw needs.
    struct SeedCache {
        bool valid = false;
        /// The stream's unique id (DcbStream::serial): an evicted entry can be replaced by a new
        /// stream at the same address whose version happens to match. Never reused, so a stale
        /// id cannot name another stream (the pointer itself is not kept: it may dangle).
        u64 serial = 0;
        u64 version = 0;
        /// DirectoryGeneration() at the time the variant was chosen: a publication may replace
        /// the chosen pointer in the exact slot and in the template table (upgrade, adaptive
        /// refresh, a new candidate), and FindCandidates would then answer another variant.
        u64 directory_generation = 0;
        const PublishedPipeline* pub = nullptr;
        u64 dynamic_hash = 0;
        /// The fetch address the draw named: user-data words are outside the snapshot ranges, so
        /// a rewired fetch pointer does not bump seed_version and must be compared here.
        u64 fetch_addr = 0;
        /// The motion bit the variant was chosen for: the V# sizes in the draw's user data decide
        /// it and are outside the snapshot ranges too (the format witness hashes only word 3).
        bool motion = false;
    } seed_cache;
    LookupProfile seed_lookup;

    /// BB_GAME_VK_DIRECT_PREP_REUSE: the last resolved index binding, valid while neither the
    /// GPU memory source list nor the mirror valid set moved.
    struct IndexCache {
        u64 va = 0;
        u64 size = 0;
        u64 cover_va = 0;
        u64 cover_end = 0;
        u64 cover_offset = 0;
        u64 source_version = 0;
        u64 valid_version = 0;
        u64 offset = 0;
        vk::Buffer buffer{};
        vk::IndexType type = vk::IndexType::eUint16;
        bool is_mirror = false;
    } index_cache;

    HwVbCache vb_cache{};
    std::unique_ptr<ResCache> res_cache{};
    PipeMemo pipe_memo{};
    std::unique_ptr<DrawCache> draw_cache{};
    const PublishedPipeline* last_seeded_pub = nullptr;
    u64 last_seeded_serial = 0;
    u64 last_seeded_static_version = 0;
    u64 last_seeded_dynamic_version = 0;
    u64 last_dynamic_hash = 0;

    /// BB_GAME_VK_DIRECT_LAST_TOKEN: O(1) last-entry token for DrawCache hits when only
    /// non-material user-data slots (e.g. flat/BDA CBV addresses) changed.
    struct LastDrawToken {
        DrawCache::Entry* entry = nullptr;
        u32 entry_generation = 0;
        u64 stream_serial = 0;
        u64 static_regs_version = 0;
        u64 directory_generation = 0;
        ResCache::Epoch res_epoch{};
        u64 vs = 0;
        u64 ps = 0;
        u64 fetch_addr = 0;
        bool self_contained = false;
        bool scene_mip_bias_active = false;
        bool instanced = false;
        const FetchWitness* fetch_witness = nullptr;
        const ProgramWitness* vs_witness = nullptr;
        const ProgramWitness* ps_witness = nullptr;
        u64 material_hash = 0;
        bool srt_valid = false;
        u8 srt_root_count = 0;
        std::array<u64, 8> srt_roots{};
        std::array<u32, 8> srt_sizes{};
        std::array<u64, 8> srt_epochs{};
    } last_draw_token{};

    /// BB_SRT_MATERIAL_CACHE: 256-slot direct-mapped cache inside heap-allocated GameThreadCtx
    /// (0 bytes in TLS) mapping (vs, ps, fetch_addr, aux_hash, srt_roots, srt_epochs) -> material_hash.
    struct SrtMaterialCacheEntry {
        bool valid = false;
        u8 root_count = 0;
        u64 vs = 0;
        u64 ps = 0;
        u64 fetch_addr = 0;
        u64 aux_hash = 0;
        std::array<u64, 8> roots{};
        std::array<u32, 8> sizes{};
        std::array<u64, 8> epochs{};
        u64 material_hash = 0;
    };
    std::array<SrtMaterialCacheEntry, 256> srt_material_cache{};

    /// Block 3.3.4: per-DrawCache-slot memo of (stream.serial, stream.static_regs_version) so
    /// SnapshotMatchesWrittenStatics is skipped in 2 integer comparisons on unchanged streams.
    struct StaticOkMemo {
        u32 entry_generation = 0;
        u64 stream_serial = 0;
        u64 static_regs_version = 0;
    };
    std::vector<StaticOkMemo> draw_cache_static_ok{};

    /// Block 3.3.6 / Wave 7B-2: hot session flags packed into one u64 inside GameThreadCtx,
    /// refreshed once per span begin / frame / invalidation epoch instead of cross-TU calls per draw.
    enum SessionFlagBits : u64 {
        kSessModeVerify        = 1ull << 0,
        kSessReport            = 1ull << 1,
        kSessDbCtlFilter       = 1ull << 2,
        kSessTmaskInPass       = 1ull << 3,
        kSessSmaskInPass       = 1ull << 4,
        kSessShadow1Pass       = 1ull << 5,
        kSessIndirectSpan      = 1ull << 6,
        kSessHostPrep          = 1ull << 7,
        kSessHostPrepV2        = 1ull << 8,
        kSessHostPrepMulti     = 1ull << 9,
        kSessVbIbFast          = 1ull << 10,
        kSessDynDiff           = 1ull << 11,
        kSessScaleKey          = 1ull << 12,
        kSessMotionKey         = 1ull << 13,
        kSessMotionDynamic     = 1ull << 14,
        kSessSpanOcclusion     = 1ull << 15,
        kSessPassParamsBda     = 1ull << 16,
        kSessSkipUnusedInput   = 1ull << 17,
        kSessRecordDrawDelta   = 1ull << 18,
        kSessSrtMaterialCache  = 1ull << 19,
        kSessPrimaryStreams    = 1ull << 20,
        kSessPrimaryCompute    = 1ull << 21,
        kSessZeroIndex         = 1ull << 22,
        kSessEarlyReject       = 1ull << 23,
        kSessResCache          = 1ull << 24,
        kSessStateMemo         = 1ull << 25,
        kSessWitness           = 1ull << 26,
        kSessWitnessKey        = 1ull << 27,
        kSessDrawCache         = 1ull << 28,
        kSessDrawCacheOpt      = 1ull << 29,
        kSessGateFilter        = 1ull << 30,
        kSessLastToken         = 1ull << 31,
        kSessPrepRowCache      = 1ull << 32,
        kSessPrepTemplate      = 1ull << 33,
        kSessPrepReuse         = 1ull << 34,
        kSessSeedCache         = 1ull << 35,
        kSessGpuVbIb           = 1ull << 36,
        kSessHwVfetchTwin      = 1ull << 37,
        kSessShadowSkip        = 1ull << 38,
        kSessDirectBindless    = 1ull << 39,
        kSessPipeMemo          = 1ull << 40,
        kSessClipSpaceDual     = 1ull << 41,
        kSessStaticsMask       = 1ull << 42,
        kSessGpuVbHw           = 1ull << 43,
        kSessOcclusionBatch    = 1ull << 44,
        kSessSpanOccFlag       = 1ull << 45,
        kSessRangeSkip         = 1ull << 46,
        kSessSpanOccEdgeFix    = 1ull << 47,
        kSessPreDispatch       = 1ull << 48,
        kSessPrepNoZero        = 1ull << 49,
        kSessTemplateExt       = 1ull << 50,
        kSessSessionPack       = 1ull << 51,
        kSessSeedDirtyPages    = 1ull << 52,
        kSessReadVbMirrors     = 1ull << 53,
        kSessDirtyFastPath     = 1ull << 54,
        kSessMultiDraw         = 1ull << 55,
        kSessInitialized       = 1ull << 63,
    };
    u64 session_flags = 0;
    u64 session_flags_frame = ~u64{0};
    u64 session_flags_inv_epoch = ~u64{0};
    u64 cached_pass_env_seq = 0;
    PassEnv cached_pass_env{};

    /// BB_GAME_VK_DIRECT_STATE_MEMO: caches StateDecode results across consecutive draws on the
    /// same stream while program/static/motion-UD inputs are clean.
    struct StateDecodeMemo {
        bool valid = false;
        u64 stream_serial = 0;
        u64 vs = 0;
        u32 num_instances = 1;
        s32 fetch_base = -1;
        bool motion_possible = false;
        bool motion_has_external_table = false;
        u16 motion_vs_ud_mask = 0;
        MotionClass motion_class = MotionClass::Plain;
        bool motion_draw = false;
        bool self_contained = false;
        bool indexed = false;
    } state_decode_memo{};

    /// BB_GAME_VK_DIRECT_PREP_TEMPLATE / BB_GAME_VK_DIRECT_TEMPLATE_EXT: cached template of the
    /// last host-prepared single-stage Ready draw row (including pull & nested-SRT ext blocks).
    struct PrepRowTemplate {
        bool valid = false;
        bool has_typed_hw = false;
        bool has_ext = false;
        bool saw_vsharp = false;
        u16 used_vs_mask = 0;
        u16 used_ps_mask = 0;
        const Pipeline* pipeline = nullptr;
        u64 stream_serial = 0;
        u64 chunk_span_seq = 0;
        u64 resolve_snapshot = 0;
        u64 inv_epoch = 0;
        u64 cpu_change_epoch = 0;
        u64 gpu_written_ver = 0;
        u32 table_epoch = 0;
        std::array<u32, 16> vs_ud{};
        std::array<u32, 16> ps_ud{};
        const V2Ready::FlatRowDepMap* dep_map = nullptr;
        Shader::AbiV2::ReadyGpuDrawRow row{};
        Shader::AbiV2::ReadyFlatExtArgs ext{};
    } prep_row_template{};

    /// BB_CPU_DECK_OPT=1: per-context non-atomic counters flushed in batches to g_count to
    /// eliminate cross-core cache-line bouncing on hot per-draw and per-span paths.
    struct LocalCounters {
        u32 pending = 0;
        u64 spans_published = 0;
        std::array<u64, Detail::kCloseReasonCount> close_reasons{};
        u64 other_non_contig = 0;
        u64 other_invalid = 0;
        u64 other_dcb_switch = 0;
        u64 other_imported_switch = 0;
        u64 motion_static = 0;
        u64 motion_dynamic = 0;
        u64 motion_plain = 0;
        u64 motion_unknown = 0;
        u64 draw_base_vertex = 0;
        u64 draw_base_instance = 0;
        u64 draw_cache_hits = 0;
        u64 draw_cache_tag_refresh = 0;
        u64 draw_cache_misses = 0;
        u64 draw_cache_miss_wmemo = 0;
        u64 draw_cache_miss_mat_hash = 0;
        u64 draw_cache_miss_key = 0;
        u64 draw_cache_miss_dir_gen = 0;
        u64 draw_cache_miss_epoch = 0;
        u64 draw_cache_miss_tag = 0;
        u64 draw_cache_miss_indirect = 0;
        u64 draw_cache_miss_self_ver = 0;
        u64 dirty_fp_total = 0;
        u64 dirty_fp_pipe = 0;
        u64 dirty_fp_mat = 0;
        u64 dirty_fp_mru = 0;
        u64 dirty_fp_dyn = 0;
        u64 dirty_fp_vb = 0;
        u64 dirty_fp_ud = 0;
        std::array<u64, std::size_t(DirtyFastPathMiss::Count)> dirty_fp_miss{};
    } local_count{};

    void FlushLocalCounters() noexcept;
};

namespace Detail {

#define BB_GVK_INC(ctx, field)                                                                     \
    do {                                                                                           \
        if (bb_cpu_deck_opt()) {                                                                   \
            ++(ctx).local_count.field;                                                             \
            ++(ctx).local_count.pending;                                                           \
        } else {                                                                                   \
            Vulkan::GameVkDirect::Detail::g_count.field.fetch_add(1, std::memory_order_relaxed);   \
        }                                                                                          \
    } while (0)

struct StagePrograms {
    u64 vertex_pgm = 0;
    u64 ps_pgm = 0;
    u64 hs_pgm = 0;
    u64 ds_pgm = 0;
    u64 gs_pgm = 0;
    const Gcn::ShaderProgram* vertex_prog = nullptr;
    const Gcn::ShaderProgram* ps_prog = nullptr;
    const Gcn::ShaderProgram* hs_prog = nullptr;
    const Gcn::ShaderProgram* ds_prog = nullptr;
    const Gcn::ShaderProgram* gs_prog = nullptr;
    bool valid_mode = true;
};

struct RecordProfNode {
    RecordProfNode* parent;
    u64 children_ns;
    bool in_draw;
};

inline RecordProfNode*& CurrentRecordProfNode() noexcept {
    static thread_local RecordProfNode* top = nullptr;
    return top;
}

inline u64 RecordThreadCpuNs() noexcept {
#if defined(__linux__)
    timespec ts{};
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return u64(ts.tv_sec) * 1'000'000'000 + u64(ts.tv_nsec);
#else
    return 0;
#endif
}

/// Attribute a lexical scope to the executing thread, even when publishing a span
/// on behalf of another GameThreadCtx.
template <bool CpuOnly = false>
class RecordProfScope {
public:
    RecordProfScope(GameThreadCtx& ctx, RecordProf bucket) noexcept : ctx{ctx}, bucket{bucket} {
        if (!ProfileEnabled()) {
            return;
        }
        cpu = RecordCpuProfileEnabled();
        if constexpr (CpuOnly) {
            if (!cpu) {
                return;
            }
        }
        active = true;
        if (cpu) {
            RecordProfNode*& top = CurrentRecordProfNode();
            node = {top, 0, bucket == RecordProf::RecordDraw || (top && top->in_draw)};
            top = &node;
            start_cpu = RecordThreadCpuNs();
        } else {
            start_wall = std::chrono::steady_clock::now();
        }
    }
    ~RecordProfScope() noexcept {
        if (!active) {
            return;
        }
        u64 ns;
        if (cpu) {
            ns = RecordThreadCpuNs() - start_cpu;
            CurrentRecordProfNode() = node.parent;
            if (node.parent) {
                node.parent->children_ns += ns;
            }
            if (node.in_draw) {
                ctx.prof_draw_self_ns[u32(bucket)].fetch_add(ns - node.children_ns,
                                                           std::memory_order_relaxed);
            }
        } else {
            ns = u64(std::chrono::duration_cast<std::chrono::nanoseconds>(
                         std::chrono::steady_clock::now() - start_wall).count());
        }
        ctx.prof_ns[u32(bucket)].fetch_add(ns, std::memory_order_relaxed);
        ctx.prof_calls[u32(bucket)].fetch_add(1, std::memory_order_relaxed);
    }
    RecordProfScope(const RecordProfScope&) = delete;
    RecordProfScope& operator=(const RecordProfScope&) = delete;

private:
    GameThreadCtx& ctx;
    RecordProf bucket;
    RecordProfNode node;
    std::chrono::steady_clock::time_point start_wall{};
    u64 start_cpu;
    bool active = false;
    bool cpu;
};

/// Index source of one draw, resolved read-only from the guest's memory.
struct IndexSource {
    vk::Buffer buffer{};
    u64 offset = 0;
    vk::IndexType type = vk::IndexType::eUint16;
    u32 count = 0;
    u32 first_index = 0;
    /// The guest bytes the binding names, for the span's index-range tracking.
    u64 va = 0;
    u64 byte_size = 0;
    bool is_mirror = false;
    bool needs_barrier = false;
    u64 valid_version = 0;
};

/// The guest range one indexed draw reads, derived from the register file alone.
struct IndexRange {
    bool index16 = true;
    u32 size = 2;
    u64 base = 0;
    u32 count = 0;
    u64 byte_size = 0;
};


/// PipelineCache::MotionWanted over the draw's own V#s (the same stride-16 palette rule), then
/// the classes D1 records. Every plan StorageBuffer is resolved from the draw's user data, like
/// the format witness resolves its formatted ones.

enum class WitnessCheck : u8 {
    Match,
    Mismatch,
    Unresolved, ///< a plan is not published yet or a V# cannot be read
};

/// Resolves one plan T#/S# from the draw's own user data (the binder's read).

enum class OtherClose : u8 { NonContig, Invalid, DcbSwitch, ImportedSwitch };

// Inline toggle helpers
inline bool InheritedQueriesEnabled() noexcept {
    static const bool on = !bb_env_off("BB_GAME_VK_DIRECT_INHERITED_QUERIES");
    return on;
}
inline bool SubmitCloseOthersEnabled() noexcept {
    static const bool enabled = !bb_env_off("BB_GAME_VK_DIRECT_SUBMIT_CLOSE");
    return enabled;
}
inline bool ResolveSubmitTickEnabled(const char* env_val) noexcept {
    if (env_val != nullptr && env_val[0] != '\0') {
        return env_val[0] != '0';
    }
    return true;
}
inline bool SubmitTickEnabled() noexcept {
    static const bool enabled =
        ResolveSubmitTickEnabled(bb_env("BB_GAME_VK_DIRECT_SUBMIT_TICK"));
    return enabled;
}
inline bool TickCheckEnabled() noexcept {
    static const bool enabled = bb_env_on("BB_GAME_VK_DIRECT_TICK_CHECK");
    return enabled;
}
inline bool SubmitIntersectEnabled() noexcept {
    static const bool enabled = bb_env_on("BB_GAME_VK_DIRECT_SUBMIT_INTERSECT");
    return enabled;
}
inline bool ResCacheEnabled() noexcept {
    static const bool on = !bb_env_off("BB_GAME_VK_DIRECT_RES_CACHE");
    return on;
}
inline bool PipeMemoEnabled() noexcept {
    static const bool on = !bb_env_off("BB_GAME_VK_DIRECT_PIPE_MEMO");
    return on;
}
inline bool VbIbFastEnabled() noexcept {
    static const bool on = Enabled() && !bb_env_off("BB_GAME_VK_DIRECT_VBIB_FAST");
    return on;
}
inline bool EarlyRejectEnabled() noexcept {
    static const bool on = !bb_env_off("BB_GAME_VK_DIRECT_EARLY_REJECT");
    return on;
}
inline bool SeedCacheEnabled() noexcept {
    static const bool on = Enabled() && !bb_env_off("BB_GAME_VK_DIRECT_SEED_CACHE");
    return on;
}
inline bool DrawCacheEnabled() noexcept {
    static const bool on = Enabled() && !bb_env_off("BB_GAME_VK_DIRECT_DRAW_CACHE");
    return on;
}
inline bool DrawCacheOptEnabled() noexcept {
    static const bool on = DrawCacheEnabled() && !bb_env_off("BB_GAME_VK_DIRECT_DRAW_CACHE_OPT");
    return on;
}
inline bool LastTokenEnabled() noexcept {
    static const bool on = DrawCacheEnabled() && !bb_env_off("BB_GAME_VK_DIRECT_LAST_TOKEN");
    return on;
}
inline bool StateMemoEnabled() noexcept {
    static const bool on = !bb_env_off("BB_GAME_VK_DIRECT_STATE_MEMO");
    return on;
}
inline bool VbDescCacheEnabled() noexcept {
    static const bool on = !bb_env_off("BB_GAME_VK_DIRECT_VB_DESC_CACHE");
    return on;
}
inline bool PrepReuseEnabled() noexcept {
    static const bool on = Enabled() && !bb_env_off("BB_GAME_VK_DIRECT_PREP_REUSE");
    return on;
}
inline bool IbCoverCacheEnabled() noexcept {
    static const bool on = PrepReuseEnabled() && !bb_env_off("BB_GAME_VK_DIRECT_IB_COVER_CACHE");
    return on;
}
inline bool PrepTemplateEnabled() noexcept {
    static const bool on = !bb_env_off("BB_GAME_VK_DIRECT_PREP_TEMPLATE");
    return on;
}
inline bool DynDiffEnabled() noexcept {
    static const bool on = Enabled() && !bb_env_off("BB_GAME_VK_DIRECT_DYN_DIFF");
    return on;
}
inline bool RangeFastEnabled() noexcept {
    static const bool on = Enabled() && !bb_env_off("BB_GAME_VK_DIRECT_RANGE_FAST");
    return on;
}
inline bool PrepNoZeroEnabled() noexcept {
    static const bool on = Enabled() && !bb_env_off("BB_GAME_VK_DIRECT_PREP_NO_ZERO");
    return on;
}
inline bool WitnessEnabled() noexcept {
    static const bool on = Enabled() && !bb_env_off("BB_GAME_VK_DIRECT_WITNESS");
    return on;
}
inline bool MipBiasKeyEnabled() noexcept {
    static const bool on = WitnessEnabled() && !bb_env_off("BB_GAME_VK_DIRECT_MIP_BIAS_KEY");
    return on;
}
inline constexpr u64 kSceneMipBiasWitnessSalt = 0x53434E4D49504231ull;
[[nodiscard]] inline u64 SaltWitnessForSceneMipBias(u64 witness,
                                                    bool uses_scene_mip_bias) noexcept {
    return (uses_scene_mip_bias && MipBiasKeyEnabled()) ? (witness ^ kSceneMipBiasWitnessSalt)
                                                        : witness;
}
inline bool WitnessExtEnabledImpl() noexcept {
    const int ov = g_witness_ext_override.load(std::memory_order_relaxed);
    if (ov >= 0) {
        return ov != 0;
    }
    static const bool on = WitnessEnabled() && !bb_env_off("BB_GAME_VK_DIRECT_WITNESS_EXT");
    return on;
}
inline bool GateCheckEnabled() noexcept {
    static const bool on = ReportEnabled() && bb_env_on("BB_GAME_VK_DIRECT_GATE_CHECK");
    return on;
}
inline bool GateFilterEnabled() noexcept {
    static const bool on = bb_env_on("BB_GAME_VK_DIRECT_GATE_FILTER");
    return on;
}
inline const char* ModeName() noexcept {
    switch (GetMode()) {
    case Mode::Verify: return "verify";
    case Mode::On: return "on";
    case Mode::Off: break;
    }
    return "off";
}
inline SpanBucket& BucketOf(u64 start_addr) noexcept {
    if (SpanNoUnboundEvictEnabled()) {
        u64 h = (start_addr >> 2) * 0x9E3779B97F4A7C15ull;
        h ^= h >> 32;
        return (*g_spans)[u32(h) & (kSpanStripes - 1)];
    }
    return (*g_spans)[u32(start_addr >> 2) & (kSpanStripes - 1)];
}

// caches.cpp
void NoteUnboundSpan(u64 start_addr, u32 dwords, u64 publish_seq = 0) noexcept;
void RemoveUnboundSpan(u64 start_addr) noexcept;
StagePrograms ResolveStagePrograms(const Gcn::Regs& regs) noexcept;
void FlushHookDirectThreadCounters(GameThreadCtx& ctx) noexcept;
void BindSpansForSubmit(u64 guest_dcb_addr, u32 dwords, u64 submit_stamp) noexcept;
void TakeSpansForSubmitList(u64 guest_dcb_addr, u32 dwords,
                            std::vector<SubmitSpanEntry>& out) noexcept;
void PeekSpansForZeroCp(u64 guest_dcb_addr, u32 dwords, const u32* dcb_words, u64 submit_stamp,
                        std::vector<BbCp::ZeroCp::ZeroCpSpanSlice>& out,
                        std::vector<BbCp::ZeroCp::SpanZeroCpSummary>& out_summaries,
                        std::vector<u64>* out_draw_addrs = nullptr) noexcept;
void PushReturned(GameThreadCtx& ctx, ReturnedCmd entry) noexcept;
void DrainReturned(GameThreadCtx& ctx) noexcept;
vk::CommandBuffer AcquireSecondary(GameThreadCtx& ctx) noexcept;
void ReleaseBuildChunks(GameThreadCtx::Build& build) noexcept;
[[nodiscard]] bool ReserveSpanOcclusionSlot(u32& out_slot) noexcept;
void DiscardSpanOcclusionSlots(std::span<const u32> slots) noexcept;
void TrackSubmittedOcclusionSlots(std::span<const u32> slots, u64 retire_tick) noexcept;
void RetireCompletedOcclusionSlots(Scheduler& scheduler, bool force_all = false) noexcept;
void NoteOpenSpan(GameThreadCtx& ctx, bool open, u64 addr) noexcept;
void ResetBuildState(GameThreadCtx::Build& build) noexcept;
void ResetBuild(GameThreadCtx& ctx) noexcept;
void NoteRecordedDraw(u64 addr) noexcept;
bool HasRecordedDraw(u64 addr) noexcept;
bool ConsumeRecordedDraw(u64 addr) noexcept;
void PublishBuild(GameThreadCtx& ctx) noexcept;
void CloseSpan(GameThreadCtx& ctx, CloseReason reason) noexcept;
void CloseSpanOther(GameThreadCtx& ctx, OtherClose what) noexcept;
void FinalizePrimaryBuildBeforeClose(GameThreadCtx& ctx) noexcept;
bool TryRecordPrimaryBuildCompute(GameThreadCtx& ctx, DcbStream& stream, u64 cs_pgm_addr,
                                  const std::array<u32, 16>& cs_ud, u32 dim_x, u32 dim_y,
                                  u32 dim_z) noexcept;
inline void CloseSpanPrimaryAware(GameThreadCtx& ctx, CloseReason reason) noexcept {
    if (ctx.build.primary_stream != nullptr) [[unlikely]] {
        FinalizePrimaryBuildBeforeClose(ctx);
    }
    CloseSpan(ctx, reason);
}
inline void CloseSpanOtherPrimaryAware(GameThreadCtx& ctx, OtherClose what) noexcept {
    if (ctx.build.primary_stream != nullptr) [[unlikely]] {
        FinalizePrimaryBuildBeforeClose(ctx);
    }
    CloseSpanOther(ctx, what);
}
void ApplyToShadow(DcbStream& stream, const u32* packet, u32 body_words, BbCp::Op op,
                   std::vector<u32>* written = nullptr) noexcept;
void ApplyToShadow1Pass(DcbStream& stream, const u32* packet, u32 body_words, BbCp::Op op,
                        SpanDeltaTracker* open_delta = nullptr,
                        DcbStream::Preamble* preamble = nullptr) noexcept;
void AcquirePooledSpan(RecordedSpan& dst) noexcept;
void RecyclePooledSpan(RecordedSpan&& src) noexcept;
void ClearSpanPools() noexcept;
[[nodiscard]] SubmitSpanList* AcquireSubmitSpanList() noexcept;
void RecycleSubmitSpanList(SubmitSpanList* list) noexcept;
[[nodiscard]] u64 ComputeSpanNegCacheSig(const PublishedPipeline& pub, u64 formats_hash,
                                         const std::array<float, 2>& scale, u32 scene_size,
                                         const Gcn::Regs& regs) noexcept;
[[nodiscard]] bool ShouldSkipNegCachedSpan(u64 sig) noexcept;
void BumpScaleSceneEpoch() noexcept;
void ResetLastSceneScale() noexcept;
[[nodiscard]] u64 ScenePassEnvSeq() noexcept;
bool PassStateKnown(const DcbStream& stream) noexcept;
bool TargetFormatsKnown(const DcbStream& stream) noexcept;
bool IsIndexedDraw(BbCp::Op op) noexcept;
void EffectivePassScale(GameThreadCtx& ctx, const Gcn::Regs& regs, const PassEnv& env,
                        u64 vs_hash, std::array<float, 2>& out_scale,
                        u32& out_scene_size) noexcept;
void FillPassTransform(const Gcn::Regs& regs, const float target_scale[2],
                       Shader::AbiV2::ReadyCompactPassPush& push) noexcept;

// resolve.cpp
bool ResolveIndexRange(const Gcn::Regs& regs, u32 index_offset, IndexRange& out,
                       u32 override_count = 0u) noexcept;
bool TryResolveMirrorBufferFrom(const BbLayer::GpuMemory* memory, u64 va, u64 size,
                                vk::Buffer& out_buffer, vk::DeviceSize& out_offset,
                                u64& out_valid_version, bool allow_unsettled = true) noexcept;
bool TryResolveMirrorBuffer(u64 va, u64 size, vk::Buffer& out_buffer, vk::DeviceSize& out_offset,
                            u64& out_valid_version, bool allow_unsettled = true) noexcept;
bool ResolveIndex(const Gcn::Regs& regs, BbCp::Op op, u32 index_offset, IndexSource& out,
                  u32 override_count = 0u) noexcept;
bool ResolveIndexCached(GameThreadCtx& ctx, const Gcn::Regs& regs, BbCp::Op op, u32 index_offset,
                        IndexSource& out, u32 override_count = 0u) noexcept;
u64 WitnessMix(u64 hash, u64 value) noexcept;
bool WitnessFetchSharp(const WitnessAttribute& attr, std::span<const u32> ud,
                       std::array<u32, 4>& out_words) noexcept;
bool WitnessFetchWord3(const WitnessAttribute& attr, std::span<const u32> ud,
                       u32& out_word3) noexcept;
bool ResolveHwVertexBuffers(
    HwVbCache& vb_cache, const PublishedPipeline& pub, const Gcn::Regs& effective,
    const DynamicDeviceCaps& caps, HwVertexInputDesc& out_vi,
    std::array<vk::Buffer, kMaxHwVertexAttributes>& out_buffers,
    std::array<vk::DeviceSize, kMaxHwVertexAttributes>& out_offsets,
    std::array<vk::DeviceSize, kMaxHwVertexAttributes>& out_sizes, u64& out_source_version,
    bool vbib_fast = false, std::span<const u32> pre_vs_ud = {},
    std::array<VbMergedRange, kMaxHwVertexAttributes>* out_merged_ranges = nullptr,
    u32* out_merged_count = nullptr) noexcept;
u64 HashHwVertexInput(const HwVertexInputDesc& desc) noexcept;
bool WitnessBufferWord3(const WitnessBuffer& buffer, std::span<const u32> ud,
                        u32& out_word3) noexcept;
MotionClass ClassifyMotion(const ProgramWitness& witness, std::span<const u32> ud,
                           u32 instances) noexcept;
bool WitnessResourceWords(const WitnessResource& resource, std::span<const u32> ud,
                          std::array<u32, 8>& dwords) noexcept;
ResCache::Epoch CaptureResEpoch() noexcept;
bool ComputeStageResourceWitness(const ProgramWitness& witness, std::span<const u32> ud,
                                 ResCache* res_cache, bool use_expected_spec, u64& hash) noexcept;
bool ComputeDrawWitness(u64 fetch_spec_hash, std::span<const WitnessAttribute> fetch_attrs,
                        const ProgramWitness& vs_witness, const ProgramWitness* ps_witness,
                        const ProgramWitness* hs_witness, const ProgramWitness* ds_witness,
                        const ProgramWitness* gs_witness, std::span<const u32> vs_ud,
                        std::span<const u32> ps_ud, std::span<const u32> hs_ud,
                        std::span<const u32> ds_ud, std::span<const u32> gs_ud,
                        ResCache* res_cache, u64& out, bool use_expected_spec = false) noexcept;
bool DrawWitness(const PublishedPipeline& entry, const ProgramWitness& vs_witness,
                 const ProgramWitness* ps_witness, const ProgramWitness* hs_witness,
                 const ProgramWitness* ds_witness, const ProgramWitness* gs_witness,
                 std::span<const u32> vs_ud, std::span<const u32> ps_ud,
                 std::span<const u32> hs_ud, std::span<const u32> ds_ud,
                 std::span<const u32> gs_ud, u64& out) noexcept;
WitnessCheck CheckOneStageResources(const ProgramWitness& witness,
                                    std::span<const u32> expected_spec_keys,
                                    std::span<const u32> ud,
                                    ResCache* res_cache = nullptr) noexcept;
bool CheckSceneMipBias(const PublishedPipeline& entry, bool scene_mip_bias_active) noexcept;
WitnessCheck CheckReadyResources(const PublishedPipeline& entry, const ProgramWitness& vs_witness,
                                 const ProgramWitness* ps_witness, const ProgramWitness* hs_witness,
                                 const ProgramWitness* ds_witness, const ProgramWitness* gs_witness,
                                 std::span<const u32> vs_ud, std::span<const u32> ps_ud,
                                 std::span<const u32> hs_ud, std::span<const u32> ds_ud,
                                 std::span<const u32> gs_ud, bool scene_mip_bias_active,
                                 ResCache* res_cache = nullptr) noexcept;
WitnessCheck RegisterOneStageResources(const ProgramWitness& witness,
                                       std::span<const u32> expected_spec_keys,
                                       std::span<const u32> ud, u64& required_seq, u32& images,
                                       u32& samplers, u64& res_key_hash,
                                       ResCache* res_cache = nullptr,
                                       DrawResTags* out_tags = nullptr,
                                       HostRowIndices* host_indices = nullptr, u32 image_base = 0,
                                       u32 aux_slot = ~0u) noexcept;
WitnessCheck RegisterDrawReadyResources(
    const PublishedPipeline& entry, std::span<const u32> vs_ud, std::span<const u32> ps_ud,
    std::span<const u32> hs_ud, std::span<const u32> ds_ud, std::span<const u32> gs_ud,
    u64& required_seq, VerifyDraw* detail, ResCache* res_cache = nullptr,
    DrawResTags* out_tags = nullptr, HostRowIndices* host_indices = nullptr) noexcept;
UdDependencyMasks ComputeUdDependencyMasks(
    const FetchWitness* fetch_witness, const ProgramWitness* vs_witness,
    const ProgramWitness* ps_witness, const ProgramWitness* hs_witness,
    const ProgramWitness* ds_witness, const ProgramWitness* gs_witness,
    s32 fetch_sgpr_base, bool motion_possible) noexcept;

void ComputeMotionUdMask(const ProgramWitness* vs_witness, u16& out_vs_mask,
                         bool& out_has_external_table) noexcept;

bool ComputeMaterialDescriptorHash(
    const FetchWitness* fetch_witness, const ProgramWitness* vs_witness,
    const ProgramWitness* ps_witness, const ProgramWitness* hs_witness,
    const ProgramWitness* ds_witness, const ProgramWitness* gs_witness, std::span<const u32> vs_ud,
    std::span<const u32> ps_ud, std::span<const u32> hs_ud, std::span<const u32> ds_ud,
    std::span<const u32> gs_ud, u64& out_hash) noexcept;
WitnessCheck CheckDrawWitness(const PublishedPipeline& entry, std::span<const u32> vs_ud,
                              std::span<const u32> ps_ud, std::span<const u32> hs_ud,
                              std::span<const u32> ds_ud, std::span<const u32> gs_ud,
                              bool scene_mip_bias_active, ResCache* res_cache = nullptr) noexcept;
WitnessCheck TryComputeDrawWitness(u64 vs_pgm_addr, u64 ps_pgm_addr, u64 hs_pgm_addr,
                                   u64 ds_pgm_addr, u64 gs_pgm_addr, u64 fetch_addr,
                                   std::span<const u32> vs_ud, std::span<const u32> ps_ud,
                                   std::span<const u32> hs_ud, std::span<const u32> ds_ud,
                                   std::span<const u32> gs_ud, ResCache* res_cache,
                                   u64& out_witness) noexcept;
bool DrawGatesAllow(const PublishedPipeline& entry, std::span<const u32> vs_ud,
                    std::span<const u32> ps_ud, std::span<const u32> hs_ud,
                    std::span<const u32> ds_ud, std::span<const u32> gs_ud,
                    bool* out_ce = nullptr) noexcept;

// emit.cpp
bool BeginSpan(GameThreadCtx& ctx, const PublishedPipeline& pub,
               const PipelineRenderingFormats& formats, const PassEnv& env,
               u64 start_addr, const Gcn::Regs& regs,
               const std::array<float, 2>& effective_scale, u32 effective_scene_size,
               u32 initial_motion_param) noexcept;
bool ReserveSlot(GameThreadCtx& ctx, u32& out_slot) noexcept;
bool SplitHostPrepChunk(GameThreadCtx& ctx, u32& out_slot) noexcept;
bool BeginSecondary(GameThreadCtx& ctx) noexcept;
struct IndirectDrawSpec {
    bool active = false;
    u64 args_va = 0;
    u64 count_va = 0;
    u32 stride = 0;
    u32 max_count = 0;
    u16 vertex_sgpr_offset = 0;
    u16 instance_sgpr_offset = 0;
};

bool RecordDrawCore(GameThreadCtx& ctx, BbCp::Op op, u32 body_words, u64 packet_addr,
                    u32 index_offset, const IndirectDrawSpec* indirect_spec = nullptr) noexcept;

// report.cpp
void NoteMissPair(u64 vs, u64 ps) noexcept;
void ReportDrawReject(const char* reason, const char* detail, const DcbStream& stream,
                      const PublishedPipeline* pub, u32 candidates = 0) noexcept;
void NoteDrawFate(u64 addr, ZeroAbInlineReason reason) noexcept;

// game_vk_recorder.cpp
bool RecordDraw(GameThreadCtx& ctx, const u32* packet, u32 body_words, u64 packet_addr) noexcept;
GameThreadCtx* CtxForThreadSlow() noexcept;
inline GameThreadCtx* CtxForThread() noexcept {
    const u64 active = g_active_session.load(std::memory_order_acquire);
    if (active != 0ull && t_ctx_session == active) [[likely]] {
        GameThreadCtx* const ctx = t_ctx_fast;
        if (ctx != nullptr && ctx->live.load(std::memory_order_relaxed)) [[likely]] {
            return ctx;
        }
    }
    return CtxForThreadSlow();
}
void WalkTo(GameThreadCtx& ctx, u64 cmdptr) noexcept;
void WalkToStream(GameThreadCtx& ctx, DcbStream& stream, u64 cmdptr) noexcept;
bool ReadDcb(u64 dcb_ptr, u64& beginptr, u64& endptr, u64& cmdptr) noexcept;

} // namespace Detail

bool ShadowSkipEnabled() noexcept;
bool OnDemandAdmitEnabled() noexcept;
u64 FetchWitnessSpec(const Shader::Gcn::FetchShaderData* fetch) noexcept;

/// Wave 6 O(1) lock-free primary stream retirement helpers (bypass FindStreamByMainCb /
/// TryRecycleByMainCb and slots_mutex_ while preserving std::weak_ptr<GameThreadCtx> safety).
inline void RecyclePrimaryStreamDirect(GameThreadCtx* owner, WorkerCommandStream* primary_stream,
                                       vk::CommandBuffer fallback_cmd, u64 retire_tick) noexcept {
    if (primary_stream != nullptr) {
        if (owner != nullptr && owner->primary_pool) {
            owner->primary_pool->RecycleStream(primary_stream, retire_tick);
            return;
        }
        if (primary_stream->owner_pool != nullptr) {
            primary_stream->owner_pool->RecycleStream(primary_stream, retire_tick);
            return;
        }
    }
    RecycleSecondary(owner, fallback_cmd, retire_tick);
}

inline void DeferPrimarySpanRetire(Scheduler& scheduler, GameThreadCtx* owner,
                                   WorkerCommandStream* primary_stream,
                                   vk::CommandBuffer fallback_cmd,
                                   std::span<const SlotChunk> chunks, bool at_submission,
                                   std::span<const u32> occlusion_slots = {}) noexcept {
    if (primary_stream == nullptr) {
        DeferSpanRetire(scheduler, owner, fallback_cmd, chunks, at_submission, occlusion_slots);
        return;
    }
    if (!at_submission && !Detail::SubmitTickEnabled()) {
        const u64 tick = scheduler.CurrentTick();
        for (const SlotChunk& chunk : chunks) {
            TrackSubmittedRange(chunk.first_slot, chunk.count, tick);
        }
        Detail::TrackSubmittedOcclusionSlots(occlusion_slots, tick);
        RecyclePrimaryStreamDirect(owner, primary_stream, fallback_cmd, tick);
        return;
    }
    std::weak_ptr<GameThreadCtx> weak;
    if (owner != nullptr) {
        weak = owner->self;
    }
    if (SpanPoolOptEnabled() && chunks.size() <= 2 && occlusion_slots.empty()) {
        struct InlinePrimaryRetire {
            std::weak_ptr<GameThreadCtx> weak;
            WorkerCommandStream* primary_stream = nullptr;
            std::array<SlotChunk, 2> chunks{};
            u32 count = 0;
            void operator()(u64 tick) const noexcept {
                for (u32 i = 0; i < count; ++i) {
                    TrackSubmittedRange(chunks[i].first_slot, chunks[i].count, tick);
                }
                if (const std::shared_ptr<GameThreadCtx> alive = weak.lock()) {
                    RecyclePrimaryStreamDirect(alive.get(), primary_stream, vk::CommandBuffer{}, tick);
                }
            }
        };
        static_assert(sizeof(InlinePrimaryRetire) <= 48 &&
                      std::is_nothrow_move_constructible_v<InlinePrimaryRetire>);
        InlinePrimaryRetire inline_cb{
            .weak = std::move(weak),
            .primary_stream = primary_stream,
            .count = u32(chunks.size()),
        };
        for (std::size_t i = 0; i < chunks.size(); ++i) {
            inline_cb.chunks[i] = chunks[i];
        }
        scheduler.DeferToSubmission(std::move(inline_cb));
        return;
    }
    std::vector<SlotChunk> slots(chunks.begin(), chunks.end());
    std::vector<u32> occ_slots(occlusion_slots.begin(), occlusion_slots.end());
    scheduler.DeferToSubmission(
        [weak = std::move(weak), primary_stream, fallback_cmd, slots = std::move(slots),
         occ_slots = std::move(occ_slots)](u64 tick) {
            for (const SlotChunk& chunk : slots) {
                TrackSubmittedRange(chunk.first_slot, chunk.count, tick);
            }
            Detail::TrackSubmittedOcclusionSlots(occ_slots, tick);
            if (const std::shared_ptr<GameThreadCtx> alive = weak.lock()) {
                RecyclePrimaryStreamDirect(alive.get(), primary_stream, fallback_cmd, tick);
            }
        });
}


namespace Detail {

extern Counters g_count;

struct VkCmdMultiDrawSink {
    vk::CommandBuffer cmd{};

    void PushDrawId(vk::PipelineLayout layout, u32 offset, u32 row_id) const noexcept {
        cmd.pushConstants(layout, AllGraphicsStageBits, offset, sizeof(u32), &row_id);
    }
    void DrawIndexed(u32 index_count, u32 instance_count, u32 first_index, s32 vertex_offset,
                     u32 first_instance) const noexcept {
        cmd.drawIndexed(index_count, instance_count, first_index, vertex_offset, first_instance);
    }
    void Draw(u32 vertex_count, u32 instance_count, u32 first_vertex,
              u32 first_instance) const noexcept {
        cmd.draw(vertex_count, instance_count, first_vertex, first_instance);
    }
    void DrawMultiIndexed(u32 draw_count, const vk::MultiDrawIndexedInfoEXT* infos,
                          u32 instance_count, u32 first_instance) const noexcept {
        cmd.drawMultiIndexedEXT(draw_count, infos, instance_count, first_instance,
                                static_cast<u32>(sizeof(vk::MultiDrawIndexedInfoEXT)), nullptr);
    }
    void DrawMulti(u32 draw_count, const vk::MultiDrawInfoEXT* infos, u32 instance_count,
                   u32 first_instance) const noexcept {
        cmd.drawMultiEXT(draw_count, infos, instance_count, first_instance,
                         static_cast<u32>(sizeof(vk::MultiDrawInfoEXT)));
    }
};

inline void FlushPendingMultiDraw(GameThreadCtx::Build& build) noexcept {
    if (!build.multi_draw.HasPending()) {
        return;
    }
    if (!build.cmdbuf) {
        build.multi_draw.Reset();
        return;
    }
    MultiDrawCoalescer::Stats stats{};
    build.multi_draw.Flush(VkCmdMultiDrawSink{build.cmdbuf}, build.last_emitted_draw_id,
                           build.multi_draw_dedup_draw_id, &stats);
    if (stats.batches != 0u) {
        g_count.multidraw_batches.fetch_add(stats.batches, std::memory_order_relaxed);
        g_count.multidraw_draws.fetch_add(stats.draws, std::memory_order_relaxed);
        g_count.multidraw_saved_cmds.fetch_add(stats.saved_cmds, std::memory_order_relaxed);
    }
}

} // namespace Detail

} // namespace Vulkan::GameVkDirect
