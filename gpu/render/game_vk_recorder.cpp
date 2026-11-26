// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/game_vk_recorder.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

#include "buffers/buffer_cache.h"
#include "cp/command_processor.h"
#include "cp/cp_pm4.h"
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
#include "resources/ready_image_values.h"
#include "resources/ready_sampler_values.h"
#include "shader/abi_v2/bindless.h"
#include "shader/abi_v2/ready.h"
#include "shader/v2/plan/sampler_edits.h"
#include "shim/bb_env.h"
#include "shim/bbport_toggles.h"
#include "upscale/motion_history.h"
#include "upscale/ui_composition.h"
#include "vulkan/instance.h"
#include "vulkan/timeline.h"

namespace Vulkan::GameVkDirect {
namespace {

constexpr u32 kChunkSlots = SpanSlots::kChunkSlots;
constexpr u32 kSpanStripes = 128;
constexpr u32 kSpansPerStripe = 128;

struct ReturnedCmd {
    vk::CommandBuffer cmd{};
    u64 retire_tick = 0;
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
    std::atomic<u64> zero_ab_gpu_ib_mirror_draws{0};
    std::atomic<u64> zero_ab_no_a_draws{0};
    std::atomic<u64> dcb_dwords_skipped{0};
    std::atomic<u64> dcb_dwords_fast_packets{0};
    std::atomic<u64> dcb_dwords_non_draw{0};
    std::atomic<u64> shadow_skipped_submits{0};
    std::atomic<u64> shadow_run_submits{0};

    void Reset() {
        spans_published.store(0, std::memory_order_relaxed);
        spans_taken.store(0, std::memory_order_relaxed);
        spans_executed.store(0, std::memory_order_relaxed);
        spans_rejected_env.store(0, std::memory_order_relaxed);
        spans_rejected_pipeline.store(0, std::memory_order_relaxed);
        spans_rejected_index.store(0, std::memory_order_relaxed);
        spans_rejected_vfetch.store(0, std::memory_order_relaxed);
        vfetch_twins_attached.store(0, std::memory_order_relaxed);
        vfetch_twin_draws.store(0, std::memory_order_relaxed);
        spans_rejected_limit.store(0, std::memory_order_relaxed);
        spans_rejected_state.store(0, std::memory_order_relaxed);
        spans_rejected_execute.store(0, std::memory_order_relaxed);
        spans_evicted.store(0, std::memory_order_relaxed);
        verify_checked.store(0, std::memory_order_relaxed);
        verify_mismatch.store(0, std::memory_order_relaxed);
        verify_pipeline_checked.store(0, std::memory_order_relaxed);
        verify_pipeline_mismatch.store(0, std::memory_order_relaxed);
        verify_pipeline_missing.store(0, std::memory_order_relaxed);
        env_no_env.store(0, std::memory_order_relaxed);
        env_jitter.store(0, std::memory_order_relaxed);
        env_sets.store(0, std::memory_order_relaxed);
        env_jitter_stale.store(0, std::memory_order_relaxed);
        pipe_miss.store(0, std::memory_order_relaxed);
        pipe_ineligible.store(0, std::memory_order_relaxed);
        pipe_no_plan.store(0, std::memory_order_relaxed);
        pipe_fmt_mismatch.store(0, std::memory_order_relaxed);
        pipe_miss_nocand.store(0, std::memory_order_relaxed);
        pipe_miss_statics.store(0, std::memory_order_relaxed);
        pipe_miss_fetch_addr.store(0, std::memory_order_relaxed);
        pipe_miss_seed.store(0, std::memory_order_relaxed);
        pipe_miss_witness.store(0, std::memory_order_relaxed);
        for (auto& c : statics_mismatch) {
            c.store(0, std::memory_order_relaxed);
        }
        pipe_miss_motion.store(0, std::memory_order_relaxed);
        motion_static.store(0, std::memory_order_relaxed);
        motion_dynamic.store(0, std::memory_order_relaxed);
        motion_plain.store(0, std::memory_order_relaxed);
        motion_unknown.store(0, std::memory_order_relaxed);
        pipe_miss_register.store(0, std::memory_order_relaxed);
        gate_ce.store(0, std::memory_order_relaxed);
        gate_unbacked.store(0, std::memory_order_relaxed);
        gate_admit.store(0, std::memory_order_relaxed);
        draw_cache_hits.store(0, std::memory_order_relaxed);
        draw_cache_tag_refresh.store(0, std::memory_order_relaxed);
        draw_cache_misses.store(0, std::memory_order_relaxed);
        draw_cache_miss_wmemo.store(0, std::memory_order_relaxed);
        draw_cache_miss_mat_hash.store(0, std::memory_order_relaxed);
        draw_cache_miss_key.store(0, std::memory_order_relaxed);
        draw_cache_miss_dir_gen.store(0, std::memory_order_relaxed);
        draw_cache_miss_epoch.store(0, std::memory_order_relaxed);
        draw_cache_miss_tag.store(0, std::memory_order_relaxed);
        draw_cache_miss_indirect.store(0, std::memory_order_relaxed);
        draw_cache_miss_self_ver.store(0, std::memory_order_relaxed);
        gate_unready.store(0, std::memory_order_relaxed);
        draw_base_vertex.store(0, std::memory_order_relaxed);
        draw_base_instance.store(0, std::memory_order_relaxed);
        pipe_miss_ps_zero.store(0, std::memory_order_relaxed);
        pipe_miss_vs_zero.store(0, std::memory_order_relaxed);
        pipe_miss_pair_unknown.store(0, std::memory_order_relaxed);
        for (std::atomic<u64>& kind : pipe_miss_pair_kind) {
            kind.store(0, std::memory_order_relaxed);
        }
        for (MissPair& pair : pipe_miss_pair) {
            pair.key.store(0, std::memory_order_relaxed);
            pair.vs.store(0, std::memory_order_relaxed);
            pair.ps.store(0, std::memory_order_relaxed);
            pair.count.store(0, std::memory_order_relaxed);
        }
        reject_samples.store(0, std::memory_order_relaxed);
        exec_hash_static.store(0, std::memory_order_relaxed);
        exec_hash_dynamic.store(0, std::memory_order_relaxed);
        exec_mem.store(0, std::memory_order_relaxed);
        exec_epoch.store(0, std::memory_order_relaxed);
        exec_ready_seq.store(0, std::memory_order_relaxed);
        exec_formats.store(0, std::memory_order_relaxed);
        exec_other.store(0, std::memory_order_relaxed);
        flush_ready_uncovered.store(0, std::memory_order_relaxed);
        for (std::atomic<u64>& reason : close_reasons) {
            reason.store(0, std::memory_order_relaxed);
        }
        other_non_contig.store(0, std::memory_order_relaxed);
        other_invalid.store(0, std::memory_order_relaxed);
        other_dcb_switch.store(0, std::memory_order_relaxed);
        other_imported_switch.store(0, std::memory_order_relaxed);
        other_ctx_open_at_submit.store(0, std::memory_order_relaxed);
        other_ctx_closed_at_submit.store(0, std::memory_order_relaxed);
        for (std::atomic<u64>& count : in_pass_miss) {
            count.store(0, std::memory_order_relaxed);
        }
        for (std::atomic<u64>& count : breaks_op_opcode) {
            count.store(0, std::memory_order_relaxed);
        }
        for (std::atomic<u64>& count : breaks_pass_bucket) {
            count.store(0, std::memory_order_relaxed);
        }
        breaks_prevented_db_ctl.store(0, std::memory_order_relaxed);
        breaks_prevented_cb_smask.store(0, std::memory_order_relaxed);
        batch_flushes.store(0, std::memory_order_relaxed);
        batched_spans.store(0, std::memory_order_relaxed);
        batched_chunks.store(0, std::memory_order_relaxed);
        batched_dispatches.store(0, std::memory_order_relaxed);
        predispatch_waves.store(0, std::memory_order_relaxed);
        predispatch_chunks.store(0, std::memory_order_relaxed);
        predispatch_dispatches.store(0, std::memory_order_relaxed);
        in_pass_spans.store(0, std::memory_order_relaxed);
        zero_ab_frames.store(0, std::memory_order_relaxed);
        zero_ab_span_draws.store(0, std::memory_order_relaxed);
        zero_ab_inline_draws.store(0, std::memory_order_relaxed);
        zero_ab_special_filter.store(0, std::memory_order_relaxed);
        zero_ab_no_a_draws.store(0, std::memory_order_relaxed);
        dcb_dwords_skipped.store(0, std::memory_order_relaxed);
        dcb_dwords_fast_packets.store(0, std::memory_order_relaxed);
        dcb_dwords_non_draw.store(0, std::memory_order_relaxed);
        shadow_skipped_submits.store(0, std::memory_order_relaxed);
        shadow_run_submits.store(0, std::memory_order_relaxed);
        for (std::atomic<u64>& r : zero_ab_reasons) {
            r.store(0, std::memory_order_relaxed);
        }
        for (std::atomic<u64>& ns : prof_ns) {
            ns.store(0, std::memory_order_relaxed);
        }
        for (std::atomic<u64>& calls : prof_calls) {
            calls.store(0, std::memory_order_relaxed);
        }
    }
};

Counters g_count;
std::atomic<bool> g_initialized{false};
/// Set before WaitIdle in RecorderShutdown: no thread may create or touch a context afterwards.
std::atomic<bool> g_recorder_shutting_down{false};
std::mutex g_registry_mutex;
const Instance* g_instance = nullptr;
Scheduler* g_scheduler = nullptr;
BbLayer::GpuMemory* g_gpu_memory = nullptr;
VideoCore::BufferCache* g_buffer_cache = nullptr;
DynamicDeviceCaps g_caps{};
/// BB_GAME_VK_DIRECT_INHERITED_QUERIES=0 turns off recording secondaries with inherited queries.
bool InheritedQueriesEnabled() noexcept {
    static const bool on = !bb_env_off("BB_GAME_VK_DIRECT_INHERITED_QUERIES");
    return on;
}
/// BB_GAME_VK_DIRECT_SUBMIT_CLOSE (on unless set to 0): a submission closes another GX thread's
/// span still open inside its command buffer range instead of leaving it for that thread.
bool SubmitCloseOthersEnabled() noexcept {
    static const bool enabled = !bb_env_off("BB_GAME_VK_DIRECT_SUBMIT_CLOSE");
    return enabled;
}
bool SubmitTickEnabled() noexcept {
    static const bool enabled = bb_env_on("BB_GAME_VK_DIRECT_SUBMIT_TICK");
    return enabled;
}
bool TickCheckEnabled() noexcept {
    static const bool enabled = bb_env_on("BB_GAME_VK_DIRECT_TICK_CHECK");
    return enabled;
}
bool SubmitIntersectEnabled() noexcept {
    static const bool enabled = bb_env_on("BB_GAME_VK_DIRECT_SUBMIT_INTERSECT");
    return enabled;
}

/// Lock-free 2-way set-associative table of 4 KiB pages (va >> 12) that had a GPU write hit
/// in TryExecuteSpan, so RecordDraw switches only draws reading those VAs (not the whole
/// pipeline) to pulled twin or mirror IB.
struct GpuWrittenPageTable {
    static constexpr u32 kSets = 1024;
    static constexpr u32 kWays = 2;
    static constexpr u32 kPageShift = 12;
    static constexpr u64 kMaxPagesPerRange = 256;

    std::array<std::atomic<u64>, kSets * kWays> pages{};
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

    void InsertPage(u64 page) noexcept {
        const u64 key = page + 1; // 0 means empty
        const u32 base = SetIndex(key) * kWays;
        const u64 w0 = pages[base].load(std::memory_order_relaxed);
        const u64 w1 = pages[base + 1].load(std::memory_order_relaxed);
        if (w0 == key || w1 == key) {
            return;
        }
        if (w0 == 0) {
            pages[base].store(key, std::memory_order_release);
        } else if (w1 == 0) {
            pages[base + 1].store(key, std::memory_order_release);
        } else {
            const u32 way = evict_toggle.fetch_add(1, std::memory_order_relaxed) & 1u;
            pages[base + way].store(key, std::memory_order_release);
        }
        u64 v = version.load(std::memory_order_relaxed);
        while (!version.compare_exchange_weak(v, (v + 2) | 1ull, std::memory_order_release,
                                              std::memory_order_relaxed)) {}
    }

    [[nodiscard]] bool ContainsPage(u64 page) const noexcept {
        const u64 key = page + 1;
        const u32 base = SetIndex(key) * kWays;
        return pages[base].load(std::memory_order_relaxed) == key ||
               pages[base + 1].load(std::memory_order_relaxed) == key;
    }

    void NoteRange(u64 begin, u64 end) noexcept {
        if (end <= begin) {
            return;
        }
        const u64 first_page = begin >> kPageShift;
        const u64 last_page = (end - 1) >> kPageShift;
        if (last_page - first_page >= kMaxPagesPerRange) {
            InsertPage(first_page);
            InsertPage(last_page);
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
        const u64 last_byte = (size - 1 > ~u64{0} - va) ? ~u64{0} : (va + size - 1);
        const u64 first_page = va >> kPageShift;
        const u64 last_page = last_byte >> kPageShift;
        if (last_page - first_page >= kMaxPagesPerRange) {
            return ContainsPage(first_page) || ContainsPage(last_page);
        }
        for (u64 p = first_page; p <= last_page; ++p) {
            if (ContainsPage(p)) {
                return true;
            }
        }
        return false;
    }

    void Reset() noexcept {
        for (std::atomic<u64>& slot : pages) {
            slot.store(0, std::memory_order_relaxed);
        }
        u64 v = version.load(std::memory_order_relaxed);
        while (!version.compare_exchange_weak(v, (v + 2) & ~1ull, std::memory_order_release,
                                              std::memory_order_relaxed)) {}
    }
};

GpuWrittenPageTable g_gpu_vb_table;
GpuWrittenPageTable g_gpu_ib_table;
std::unique_ptr<std::array<SpanBucket, kSpanStripes>> g_spans;

constexpr u32 kUnboundPageStripes = 256;
struct UnboundEntry {
    u64 start_addr = 0;
    u32 dwords = 0;
};
struct UnboundStripe {
    std::mutex mutex;
    std::vector<UnboundEntry> entries;
};
std::unique_ptr<std::array<UnboundStripe, kUnboundPageStripes>> g_unbound_pages;

inline UnboundStripe& UnboundStripeOf(u64 page) noexcept {
    return (*g_unbound_pages)[u32(page) & (kUnboundPageStripes - 1)];
}

void NoteUnboundSpan(u64 start_addr, u32 dwords) noexcept {
    if (g_unbound_pages == nullptr || start_addr == 0 || dwords == 0) {
        return;
    }
    UnboundStripe& stripe = UnboundStripeOf(start_addr >> 16);
    std::scoped_lock lock{stripe.mutex};
    for (UnboundEntry& e : stripe.entries) {
        if (e.start_addr == start_addr) {
            e.dwords = dwords;
            return;
        }
    }
    stripe.entries.push_back(UnboundEntry{start_addr, dwords});
}

void RemoveUnboundSpan(u64 start_addr) noexcept {
    if (g_unbound_pages == nullptr || start_addr == 0) {
        return;
    }
    UnboundStripe& stripe = UnboundStripeOf(start_addr >> 16);
    std::scoped_lock lock{stripe.mutex};
    for (auto it = stripe.entries.begin(); it != stripe.entries.end(); ++it) {
        if (it->start_addr == start_addr) {
            stripe.entries.erase(it);
            return;
        }
    }
}
/// Counts display-pass boundaries; a published span names the frame it was recorded in so a span
/// nobody takes can be evicted instead of pinning its secondary and prep chunks forever.
std::atomic<u64> g_frame_index{0};
/// Bumped on every initialize/shutdown: a context cached in another thread's `t_ctx_owner` from
/// an older session is never dereferenced after that session's contexts were destroyed.
std::atomic<u64> g_session{0};
/// The calling thread's context. A `shared_ptr`, not a raw pointer: RecorderShutdown may destroy
/// the registry entry between CtxForThread's session check and the hook's ctx_mutex, and a raw
/// pointer would then lock a freed mutex. The hook holding this reference keeps the context alive
/// while RecorderShutdown's per-context ctx_mutex serializes the pool's destruction with it.
thread_local std::shared_ptr<GameThreadCtx> t_ctx_owner;
thread_local u64 t_ctx_session = 0;

} // namespace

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
    Count
};
inline constexpr u32 kRecordProfCount = u32(RecordProf::Count);

struct GameThreadCtx {
    /// The registry's reference, so a deferred retirement can lock the owner only if the session
    /// still owns it (see DeferSpanRetire). Weak: it must not keep the context alive by itself.
    std::weak_ptr<GameThreadCtx> self;
    /// Guards the context's mutable state (pool, owned, free_cmds, streams, build,
    /// last_range_*, effective_regs, packet_words). OnSubmitGfx may close another thread's open
    /// span; the strict order is: g_registry_mutex before ctx_mutex, never held together, and
    /// only one ctx_mutex at a time. Report takes ctx_mutex then return_mutex.
    std::mutex ctx_mutex;
    std::atomic<bool> live{true};
    /// The open span's guest address, published so OnSubmitGfx can name another thread's span
    /// still open inside the submitted range without walking that context's build.
    std::atomic<bool> has_open_span{false};
    std::atomic<u64> open_span_addr{0};
    vk::UniqueCommandPool pool{};
    std::vector<vk::CommandBuffer> owned{};

    /// Both lists live behind `return_mutex`: the GPU thread (and, on bucket eviction, another
    /// game thread) only pushes into `returned`; the owner drains it once per span close and
    /// moves an entry into `free_cmds` only after the scheduler says its tick is free.
    std::mutex return_mutex;
    std::vector<ReturnedCmd> returned{};
    /// Idle buffers with the tick their last use was retired at: under BB_GAME_VK_DIRECT_TICK_CHECK
    /// reuse asserts the GPU passed it (a zero tick is a buffer never submitted).
    std::vector<ReturnedCmd> free_cmds{};

    /// The DCBs this thread walks; each keeps its own shadow and cursor (heap-allocated).
    DcbStreamTable streams{};

    /// The last DCB range this thread registered through a hooked `dcb.*` call: the fast path of
    /// ObserveDcbRange (no lookup, no walk when the same call repeats).
    u64 last_range_dcb = 0;
    u64 last_range_begin = 0;
    u64 last_range_end = 0;

    struct Build {
        bool open = false;
        RecordedSpan span{};
        SpanSlots slots{};
        vk::CommandBuffer cmdbuf{};
        vk::CommandBufferInheritanceInfo inheritance{};
        vk::CommandBufferInheritanceRenderingInfo rendering{};
        vk::Pipeline last_pipeline{};
        u64 last_dynamic_hash = 0;
        /// The pass push constants last emitted into this secondary: a new span starts from its
        /// recorded block, and a draw whose viewport/scale moved pushes an update.
        Shader::AbiV2::ReadyCompactPassPush last_cpass{};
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
    std::array<std::atomic<u64>, kRecordProfCount> prof_ns{};
    std::array<std::atomic<u64>, kRecordProfCount> prof_calls{};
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

    /// BB_GAME_VK_DIRECT_PREP_REUSE: the last resolved index binding, valid while neither the
    /// GPU memory source list nor the mirror valid set moved.
    struct IndexCache {
        u64 va = 0;
        u64 size = 0;
        u64 source_version = 0;
        u64 valid_version = 0;
        u64 offset = 0;
        vk::Buffer buffer{};
        vk::IndexType type = vk::IndexType::eUint16;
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

    /// BB_CPU_DECK_OPT=1: per-context non-atomic counters flushed in batches to g_count to
    /// eliminate cross-core cache-line bouncing on hot per-draw and per-span paths.
    struct LocalCounters {
        u32 pending = 0;
        u64 spans_published = 0;
        std::array<u64, kCloseReasonCount> close_reasons{};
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
    } local_count{};

    void FlushLocalCounters() noexcept {
        if (local_count.pending == 0) {
            return;
        }
        const auto flush_one = [](u64& src, std::atomic<u64>& dst) {
            if (src != 0) {
                dst.fetch_add(src, std::memory_order_relaxed);
                src = 0;
            }
        };
        flush_one(local_count.spans_published, g_count.spans_published);
        for (u32 i = 0; i < kCloseReasonCount; ++i) {
            flush_one(local_count.close_reasons[i], g_count.close_reasons[i]);
        }
        flush_one(local_count.other_non_contig, g_count.other_non_contig);
        flush_one(local_count.other_invalid, g_count.other_invalid);
        flush_one(local_count.other_dcb_switch, g_count.other_dcb_switch);
        flush_one(local_count.other_imported_switch, g_count.other_imported_switch);
        flush_one(local_count.motion_static, g_count.motion_static);
        flush_one(local_count.motion_dynamic, g_count.motion_dynamic);
        flush_one(local_count.motion_plain, g_count.motion_plain);
        flush_one(local_count.motion_unknown, g_count.motion_unknown);
        flush_one(local_count.draw_base_vertex, g_count.draw_base_vertex);
        flush_one(local_count.draw_base_instance, g_count.draw_base_instance);
        flush_one(local_count.draw_cache_hits, g_count.draw_cache_hits);
        flush_one(local_count.draw_cache_tag_refresh, g_count.draw_cache_tag_refresh);
        flush_one(local_count.draw_cache_misses, g_count.draw_cache_misses);
        flush_one(local_count.draw_cache_miss_wmemo, g_count.draw_cache_miss_wmemo);
        flush_one(local_count.draw_cache_miss_mat_hash, g_count.draw_cache_miss_mat_hash);
        flush_one(local_count.draw_cache_miss_key, g_count.draw_cache_miss_key);
        flush_one(local_count.draw_cache_miss_dir_gen, g_count.draw_cache_miss_dir_gen);
        flush_one(local_count.draw_cache_miss_epoch, g_count.draw_cache_miss_epoch);
        flush_one(local_count.draw_cache_miss_tag, g_count.draw_cache_miss_tag);
        flush_one(local_count.draw_cache_miss_indirect, g_count.draw_cache_miss_indirect);
        flush_one(local_count.draw_cache_miss_self_ver, g_count.draw_cache_miss_self_ver);
        local_count.pending = 0;
    }
};

#define BB_GVK_INC(ctx, field)                                                                     \
    do {                                                                                           \
        if (bb_cpu_deck_opt()) {                                                                   \
            ++(ctx).local_count.field;                                                             \
            ++(ctx).local_count.pending;                                                           \
        } else {                                                                                   \
            g_count.field.fetch_add(1, std::memory_order_relaxed);                                 \
        }                                                                                          \
    } while (0)

u64 FetchWitnessSpec(const Shader::Gcn::FetchShaderData* fetch) noexcept;

namespace {

/// BB_GAME_VK_DIRECT_RES_CACHE (default 1): cache per-thread T#/S# Ready registration results.
bool ResCacheEnabled() noexcept {
    static const bool on = !bb_env_off("BB_GAME_VK_DIRECT_RES_CACHE");
    return on;
}
/// BB_GAME_VK_DIRECT_PIPE_MEMO (default 1): memoize per-thread pipeline directory lookups.
bool PipeMemoEnabled() noexcept {
    static const bool on = !bb_env_off("BB_GAME_VK_DIRECT_PIPE_MEMO");
    return on;
}
/// BB_GAME_VK_DIRECT_VBIB_FAST (default 1 with BB_GAME_VK_DIRECT): accelerate resolve_vb,
/// resolve_index, and non-Vulkan vk_record bookkeeping.
bool VbIbFastEnabled() noexcept {
    static const bool on = Enabled() && !bb_env_off("BB_GAME_VK_DIRECT_VBIB_FAST");
    return on;
}
/// BB_GAME_VK_DIRECT_EARLY_REJECT (default 1): reject motion_dynamic, zero-index, and known
/// empty pairs before expensive fetch/format/pipeline lookups.
bool EarlyRejectEnabled() noexcept {
    static const bool on = !bb_env_off("BB_GAME_VK_DIRECT_EARLY_REJECT");
    return on;
}

/// BB_GAME_VK_DIRECT_SEED_CACHE (off): skip the Path B template lookup, ApplyRegSnapshot and
/// both state hashes while the stream's seed inputs did not change.
bool SeedCacheEnabled() noexcept {
    static const bool on = bb_env_on("BB_GAME_VK_DIRECT_SEED_CACHE");
    return on;
}
/// BB_GAME_VK_DIRECT_DRAW_CACHE (off): granular seed_version and per-thread draw/material cache
/// reusing Path A/B lookup, witness check, Ready resource registration, and dynamic state hash.
bool DrawCacheEnabled() noexcept {
    static const bool on = Enabled() && !bb_env_off("BB_GAME_VK_DIRECT_DRAW_CACHE");
    return on;
}
/// BB_GAME_VK_DIRECT_DRAW_CACHE_OPT (default 1 with DrawCache): optimize DrawCache/ResCache hit
/// rate and HostPrep row zeroing (ordinal_overflow caching, multi-pass lookup, self_contained
/// validation across stream.serial, tag_refresh fast-path, larger heap caches, partial row zeroing).
bool DrawCacheOptEnabled() noexcept {
    static const bool on = DrawCacheEnabled() && !bb_env_off("BB_GAME_VK_DIRECT_DRAW_CACHE_OPT");
    return on;
}
/// BB_GAME_VK_DIRECT_DYN_DIFF (default 1 with BB_GAME_VK_DIRECT): emit only changed dynamic-state
/// groups inside each secondary.
bool DynDiffEnabled() noexcept {
    static const bool on = Enabled() && !bb_env_off("BB_GAME_VK_DIRECT_DYN_DIFF");
    return on;
}
/// BB_GAME_VK_DIRECT_RANGE_FAST (off): ObserveDcbRange's repeated-call fast path runs without
/// ctx_mutex. Streams are owner-thread state; a submission only closes the build.
bool RangeFastEnabled() noexcept {
    static const bool on = bb_env_on("BB_GAME_VK_DIRECT_RANGE_FAST");
    return on;
}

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

StagePrograms ResolveStagePrograms(const Gcn::Regs& regs) noexcept {
    StagePrograms out{};
    using Vgt = Gcn::ShaderStageEnable::VgtStages;
    switch (regs.stage_enable.raw) {
    case Vgt::Vs:
        out.vertex_prog = &regs.vs_program;
        break;
    case Vgt::EsGs:
        out.vertex_prog = &regs.es_program;
        out.gs_prog = &regs.gs_program;
        break;
    case Vgt::LsHs:
        out.vertex_prog = &regs.ls_program;
        out.hs_prog = &regs.hs_program;
        out.ds_prog = &regs.vs_program;
        break;
    case Vgt::LsHsEsGs:
        out.vertex_prog = &regs.ls_program;
        out.hs_prog = &regs.hs_program;
        out.ds_prog = &regs.es_program;
        out.gs_prog = &regs.gs_program;
        break;
    default:
        out.valid_mode = false;
        return out;
    }
    out.ps_prog = &regs.ps_program;
    out.vertex_pgm = out.vertex_prog->Address<u64>();
    out.ps_pgm = out.ps_prog->Address<u64>();
    out.hs_pgm = out.hs_prog != nullptr ? out.hs_prog->Address<u64>() : 0;
    out.ds_pgm = out.ds_prog != nullptr ? out.ds_prog->Address<u64>() : 0;
    out.gs_pgm = out.gs_prog != nullptr ? out.gs_prog->Address<u64>() : 0;
    return out;
}
/// BB_GAME_VK_DIRECT_PREP_REUSE (off): skip a repeated index-buffer bind and reuse a resolved
/// index binding while the GPU memory source/valid versions are unchanged.
bool PrepReuseEnabled() noexcept {
    static const bool on = bb_env_on("BB_GAME_VK_DIRECT_PREP_REUSE");
    return on;
}
/// BB_GAME_VK_DIRECT_PREP_NO_ZERO (off): the prep arena is zeroed once at allocation and only
/// this recorder writes an input record, so the per-draw 384-byte memset is redundant.
bool PrepNoZeroEnabled() noexcept {
    static const bool on = bb_env_on("BB_GAME_VK_DIRECT_PREP_NO_ZERO");
    return on;
}

/// Times one game-thread recording scope into the context (BB_GAME_VK_DIRECT_PROFILE=1).
class RecordProfScope {
public:
    RecordProfScope(GameThreadCtx& ctx, RecordProf bucket) noexcept : ctx{ctx}, bucket{bucket} {
        if (ProfileEnabled()) {
            start = std::chrono::steady_clock::now();
            active = true;
        }
    }
    ~RecordProfScope() noexcept {
        if (active) {
            const u64 ns = u64(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   std::chrono::steady_clock::now() - start)
                                   .count());
            ctx.prof_ns[u32(bucket)].fetch_add(ns, std::memory_order_relaxed);
            ctx.prof_calls[u32(bucket)].fetch_add(1, std::memory_order_relaxed);
        }
    }
    RecordProfScope(const RecordProfScope&) = delete;
    RecordProfScope& operator=(const RecordProfScope&) = delete;

private:
    GameThreadCtx& ctx;
    RecordProf bucket;
    std::chrono::steady_clock::time_point start{};
    bool active = false;
};

std::vector<std::shared_ptr<GameThreadCtx>> g_registry;

SpanBucket& BucketOf(u64 start_addr) noexcept {
    return (*g_spans)[u32(start_addr >> 2) & (kSpanStripes - 1)];
}

void FlushHookDirectThreadCounters(GameThreadCtx& ctx) noexcept {
    if (ctx.hd_covered_bytes == 0 && ctx.hd_gap_bytes == 0 && ctx.hd_gap_packets == 0 &&
        ctx.hd_direct_draws == 0 && ctx.hd_fallback_draws == 0) {
        return;
    }
    AddHookDirectBatchStats(ctx.hd_covered_bytes, ctx.hd_gap_bytes, ctx.hd_gap_packets,
                            ctx.hd_direct_draws, ctx.hd_fallback_draws);
    ctx.hd_covered_bytes = 0;
    ctx.hd_gap_bytes = 0;
    ctx.hd_gap_packets = 0;
    ctx.hd_direct_draws = 0;
    ctx.hd_fallback_draws = 0;
}

void BindSpansForSubmit(u64 guest_dcb_addr, u32 dwords, u64 submit_stamp) noexcept {
    if (submit_stamp == 0 || guest_dcb_addr == 0 || dwords == 0 || g_spans == nullptr ||
        g_unbound_pages == nullptr) {
        return;
    }
    const u64 end_addr = guest_dcb_addr + u64(dwords) * 4;
    const u64 first_page = guest_dcb_addr >> 16;
    const u64 last_page = (end_addr - 1) >> 16;
    if (last_page - first_page > 64) {
        for (SpanBucket& bucket : *g_spans) {
            std::scoped_lock lock{bucket.mutex};
            for (RecordedSpan& s : bucket.spans) {
                if (s.bound_stamp == 0 && s.packets_hash == 0 && s.start_addr >= guest_dcb_addr &&
                    s.start_addr + u64(s.dwords) * 4 <= end_addr) {
                    s.bound_stamp = submit_stamp;
                    RemoveUnboundSpan(s.start_addr);
                }
            }
        }
        return;
    }
    static thread_local std::vector<UnboundEntry> matched;
    matched.clear();
    for (u64 page = first_page; page <= last_page; ++page) {
        UnboundStripe& stripe = UnboundStripeOf(page);
        std::scoped_lock lock{stripe.mutex};
        for (auto it = stripe.entries.begin(); it != stripe.entries.end();) {
            if (it->start_addr >= guest_dcb_addr &&
                it->start_addr + u64(it->dwords) * 4 <= end_addr) {
                matched.push_back(*it);
                it = stripe.entries.erase(it);
            } else {
                ++it;
            }
        }
    }
    for (const UnboundEntry& e : matched) {
        SpanBucket& bucket = BucketOf(e.start_addr);
        std::scoped_lock lock{bucket.mutex};
        for (RecordedSpan& s : bucket.spans) {
            if (s.bound_stamp == 0 && s.packets_hash == 0 && s.start_addr == e.start_addr &&
                s.dwords == e.dwords) {
                s.bound_stamp = submit_stamp;
                break;
            }
        }
    }
}

/// GPU thread (or a game thread evicting an old span): gives a secondary back to its owner.
/// Never touches the owner's pool; an entry whose tick is still in flight stays in `returned`.
void PushReturned(GameThreadCtx& ctx, ReturnedCmd entry) noexcept {
    std::scoped_lock lock{ctx.return_mutex};
    ctx.returned.push_back(entry);
}

/// Owning game thread: recycles the secondaries the GPU is done with into the free list. The
/// sweep reads the known timeline tick (no driver call); only when that leaves the free list
/// empty does it ask the driver once for the GPU's progress. `IsFree`/`erase` per entry would be
/// an ioctl and a quadratic shift on every returned buffer.
void DrainReturned(GameThreadCtx& ctx) noexcept {
    std::scoped_lock lock{ctx.return_mutex};
    if (ctx.returned.empty()) {
        return;
    }
    Semaphore* const sem = g_scheduler != nullptr ? g_scheduler->GetWorkSemaphore() : nullptr;
    const auto drain_up_to = [&](u64 done) {
        std::size_t keep = 0;
        for (std::size_t i = 0; i < ctx.returned.size(); ++i) {
            const ReturnedCmd& entry = ctx.returned[i];
            if (entry.retire_tick == 0 || (sem != nullptr && entry.retire_tick <= done)) {
                ctx.free_cmds.push_back(entry);
            } else {
                ctx.returned[keep++] = entry;
            }
        }
        ctx.returned.resize(keep);
    };
    drain_up_to(sem != nullptr ? sem->KnownGpuTick() : 0);
    if (ctx.free_cmds.empty() && !ctx.returned.empty() && sem != nullptr) {
        sem->Refresh();
        drain_up_to(sem->KnownGpuTick());
    }
}

vk::CommandBuffer AcquireSecondary(GameThreadCtx& ctx) noexcept {
    const auto take_free = [&ctx]() -> vk::CommandBuffer {
        const ReturnedCmd entry = ctx.free_cmds.back();
        ctx.free_cmds.pop_back();
        if (TickCheckEnabled() && entry.retire_tick != 0 && g_scheduler != nullptr) {
            // The buffer may only re-enter a recording once the GPU finished the submission that
            // last executed it: reuse before that rewrites commands inside the GPU's IB2. Ask the
            // driver first (debug flag only): the known tick may lag behind the completion.
            Semaphore* const sem = g_scheduler->GetWorkSemaphore();
            if (sem != nullptr) {
                sem->Refresh();
            }
            const u64 done = sem != nullptr ? sem->KnownGpuTick() : 0;
            ASSERT_MSG(entry.retire_tick <= done,
                       "Game VK direct: a secondary is reused at GPU tick {} before its retirement "
                       "tick {} finished (submitted tick {})",
                       done, entry.retire_tick, g_scheduler->SubmittedTick());
        }
        return entry.cmd;
    };
    // The common case: a recycled buffer is already waiting. Draining here would lock and read
    // the timeline on every span even though nothing is needed.
    if (!ctx.free_cmds.empty()) {
        return take_free();
    }
    DrainReturned(ctx);
    if (!ctx.free_cmds.empty()) {
        return take_free();
    }
    if (g_instance == nullptr || !ctx.pool) {
        return {};
    }
    constexpr u32 kBatch = 4;
    const vk::CommandBufferAllocateInfo info{
        .commandPool = ctx.pool.get(),
        .level = vk::CommandBufferLevel::eSecondary,
        .commandBufferCount = kBatch,
    };
    vk::Device device = g_instance->GetDevice();
    vk::ResultValue<std::vector<vk::CommandBuffer>> allocated =
        device.allocateCommandBuffers(info);
    if (allocated.result != vk::Result::eSuccess || allocated.value.empty()) {
        return {};
    }
    for (std::size_t i = 0; i < allocated.value.size(); ++i) {
        ctx.owned.push_back(allocated.value[i]);
        if (i + 1 < allocated.value.size()) {
            ctx.free_cmds.push_back(ReturnedCmd{allocated.value[i], 0});
        }
    }
    return allocated.value.back();
}

/// Gives every prep-arena chunk of an abandoned build back: the completed ones and the current
/// (part-filled) one. The publication path seals the current chunk itself.
void ReleaseBuildChunks(GameThreadCtx::Build& build) noexcept {
    for (const SlotChunk& chunk : build.span.slot_chunks) {
        DiscardChunk(chunk.first_slot, chunk.count);
    }
    build.span.slot_chunks.clear();
    if (build.slots.held) {
        DiscardChunk(build.slots.first, kChunkSlots);
        build.slots.Release();
    }
}

void NoteOpenSpan(GameThreadCtx& ctx, bool open, u64 addr) noexcept {
    if (open) {
        ctx.open_span_addr.store(addr, std::memory_order_relaxed);
        ctx.has_open_span.store(true, std::memory_order_release);
    } else {
        ctx.has_open_span.store(false, std::memory_order_release);
    }
}

/// Clears one build for reuse. Unlike `build = {}` this keeps the span-delta vectors' capacity:
/// a span close must not free and re-allocate them on every span.
void ResetBuildState(GameThreadCtx::Build& build) noexcept {
    build.open = false;
    build.span = RecordedSpan{};
    build.slots = SpanSlots{};
    build.cmdbuf = vk::CommandBuffer{};
    build.inheritance = vk::CommandBufferInheritanceInfo{};
    build.rendering = vk::CommandBufferInheritanceRenderingInfo{};
    build.last_pipeline = nullptr;
    build.last_dynamic_hash = 0;
    build.last_index_buffer = vk::Buffer{};
    build.last_index_offset = 0;
    build.last_index_type = vk::IndexType::eUint16;
    build.has_last_index = false;
    build.has_last_vertex_input = false;
    build.last_vertex_input_hash = 0;
    build.last_vb_buffers = {};
    build.last_vb_offsets = {};
    build.last_vb_sizes = {};
    build.last_vb_count = 0;
    build.last_cpass = {};
    build.last_write_masks = {};
    build.has_last_write_masks = false;
    build.dyn_state.Reset();
    build.any_draw = false;
    build.delta.Clear();
    build.pending_hash = 0;
    build.pending_dwords = 0;
    build.committed_hash = 0;
    build.committed_dwords = 0;
    build.committed_first_word = 0;
    build.committed_last_word = 0;
    build.last_noted_ib_va = 0;
    build.last_noted_ib_size = 0;
    build.last_noted_vb_begin = 0;
    build.last_noted_vb_end = 0;
    build.last_hw_vb_pub = nullptr;
    build.last_hw_vb_first_block = 0;
    build.last_hw_vb_end_block = 0;
}

void ResetBuild(GameThreadCtx& ctx) noexcept {
    ReleaseBuildChunks(ctx.build);
    ResetBuildState(ctx.build);
    NoteOpenSpan(ctx, false, 0);
}

/// Closes the open span: flushes the inputs, ends the secondary and publishes it.
constexpr std::size_t kRecordedDrawSlots = 131072; // 1 MiB, allocated only under SHADOW_SKIP=1
std::once_flag g_recorded_draw_once;
std::unique_ptr<std::atomic<u64>[]> g_recorded_draws;

std::atomic<u64>* RecordedDrawTable() noexcept {
    std::call_once(g_recorded_draw_once, [] {
        g_recorded_draws = std::make_unique<std::atomic<u64>[]>(kRecordedDrawSlots);
    });
    return g_recorded_draws.get();
}

std::size_t RecordedDrawSlot(u64 addr) noexcept {
    const u64 h = (addr >> 2) ^ (addr >> 19);
    return std::size_t(h) & (kRecordedDrawSlots - 1);
}

void NoteRecordedDraw(u64 addr) noexcept {
    if (addr == 0) {
        return;
    }
    RecordedDrawTable()[RecordedDrawSlot(addr)].store(addr, std::memory_order_release);
}

bool HasRecordedDraw(u64 addr) noexcept {
    if (addr == 0) {
        return false;
    }
    return RecordedDrawTable()[RecordedDrawSlot(addr)].load(std::memory_order_acquire) == addr;
}

bool ConsumeRecordedDraw(u64 addr) noexcept {
    if (addr == 0) {
        return false;
    }
    std::atomic<u64>& slot = RecordedDrawTable()[RecordedDrawSlot(addr)];
    u64 expected = addr;
    return slot.compare_exchange_strong(expected, 0, std::memory_order_acq_rel,
                                        std::memory_order_relaxed);
}

void PublishBuild(GameThreadCtx& ctx) noexcept {
    const RecordProfScope bine_prof{ctx, RecordProf::Publish};
    GameThreadCtx::Build& build = ctx.build;
    if (!build.open) {
        return;
    }
    RecordedSpan& span = build.span;
    // The digest committed at the last accepted draw is the span's content: re-reading the guest
    // words here would hash whatever a ring-buffer rollover already wrote over them.
    const bool publish = span.draws != 0 && build.cmdbuf && span.dwords != 0 &&
                         build.committed_dwords == span.dwords;
    if (publish) {
        vk::Result result{};
        {
            const RecordProfScope bine_vk_end{ctx, RecordProf::VkBeginEnd};
            result = build.cmdbuf.end();
        }
        if (result != vk::Result::eSuccess) {
            if (ReportEnabled()) {
                NoteZeroAbSpanFate(span.draw_addrs, ZeroAbInlineReason::ExecEvicted);
            }
            (void)build.cmdbuf.reset();
            PushReturned(ctx, {build.cmdbuf, 0});
            ResetBuild(ctx);
            g_count.spans_evicted.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        // Seal the last chunk. The earlier full ones are already in `span.slot_chunks`; only the
        // unused tail of this one goes back to the arena.
        if (build.slots.held) {
            if (build.slots.used > 0) {
                FlushInputs(build.slots.first, build.slots.used);
                if (HostPrepEnabled()) {
                    if (ShaderV2::ReadyGpuFlatPrepVerify()) {
                        FlushVerifyRows(build.slots.first, build.slots.used);
                        if (HostPrepMultiEnabled()) {
                            FlushMultiVerifyRows(build.slots.first, build.slots.used);
                        }
                    } else if (build.slots.host_ok) {
                        FlushRows(build.slots.first, build.slots.used);
                        if (HostPrepMultiEnabled()) {
                            FlushMultiRows(build.slots.first, build.slots.used);
                        }
                        MarkChunkHostPrepped(build.slots.first, build.slots.host_table_epoch,
                                             build.slots.host_inv_epoch, build.slots.host_ready_set,
                                             build.slots.host_resolve_snapshot);
                    } else {
                        span.any_gpu_prep_needed = true;
                    }
                }
                span.slot_chunks.push_back(
                    SlotChunk{build.slots.first, build.slots.used});
            }
            if (const u32 tail = build.slots.Tail(); tail != 0) {
                DiscardChunk(build.slots.first + build.slots.used, tail);
            }
            build.slots.Release();
        }
        // The register state after the span, for a command processor that skips its packets.
        // Only the writes committed at accepted draws count: the shadow itself may have moved
        // past them (a rejected draw, packets outside the span) and must not be read here.
        build.delta.Finalize(span.final_regs_delta, span.has_index_base, span.final_index_base,
                             span.has_index_type, span.final_index_type,
                             span.has_num_instances, span.final_num_instances,
                             span.has_target_hint_reg, DeltaFastEnabled() || HookDirectOn());
        span.secondary_cmdbuf = build.cmdbuf;
        span.owner = &ctx;
        span.publish_frame = g_frame_index.load(std::memory_order_acquire);
        // The digest was folded while the packets were walked; under HOOK_DIRECT=1, spans are
        // bound to work->stamp in OnSubmitGfx without touching guest words or hashing packets.
        const bool stamp_bound_mode = HookDirectOn() && build.committed_hash == 0;
        if (stamp_bound_mode) {
            span.first_word = 0;
            span.last_word = 0;
            span.packets_hash = 0;
            span.bound_stamp = 0;
        } else {
            span.first_word = build.committed_first_word;
            span.last_word = build.committed_last_word;
            span.packets_hash = build.committed_hash;
            span.bound_stamp = 0;
        }
        // Queue the prep chunks now that every slot of them is flushed: the GPU thread may
        // dispatch them ahead of the next pass instead of inside the batch flush.
        if (PreDispatchEnabled() && (!HostPrepEnabled() || span.any_gpu_prep_needed) &&
            span.dynamic_motion.empty() && span.ce_draws.empty()) {
            // The live invalidation epoch, not the span's recording one: a bump between
            // recording and publication stales the rows, and dispatching them now against the
            // current tables makes them ready for the pass that is about to open.
            EnqueuePreDispatch(span.slot_chunks, span.table_epoch,
                               V2Ready::Available() ? V2Ready::InvalidationEpoch()
                                                    : span.invalidation_epoch,
                               span.set2);
        }

        const u64 span_start_addr = span.start_addr;
        const u32 span_dwords = span.dwords;
        {
            SpanBucket& bucket = BucketOf(span_start_addr);
            std::scoped_lock lock{bucket.mutex};
            for (auto it = bucket.spans.begin(); it != bucket.spans.end();) {
                const bool same_unbound =
                    stamp_bound_mode && it->bound_stamp == 0 && it->start_addr == span_start_addr;
                const bool same_hashed =
                    !stamp_bound_mode && it->start_addr == span_start_addr &&
                    it->dwords == span_dwords && it->packets_hash == span.packets_hash;
                if (!same_unbound && !same_hashed) {
                    ++it;
                    continue;
                }
                if (ReportEnabled()) {
                    NoteZeroAbSpanFate(it->draw_addrs, ZeroAbInlineReason::ExecEvicted);
                }
                RecycleSecondary(it->owner, it->secondary_cmdbuf, 0);
                for (const SlotChunk& chunk : it->slot_chunks) {
                    DiscardChunk(chunk.first_slot, chunk.count);
                }
                it = bucket.spans.erase(it);
                g_count.spans_evicted.fetch_add(1, std::memory_order_relaxed);
            }
            if (bucket.spans.size() >= kSpansPerStripe) {
                RecordedSpan& old = bucket.spans.front();
                if (ReportEnabled()) {
                    NoteZeroAbSpanFate(old.draw_addrs, ZeroAbInlineReason::ExecEvicted);
                }
                if (old.bound_stamp == 0 && old.packets_hash == 0) {
                    RemoveUnboundSpan(old.start_addr);
                }
                RecycleSecondary(old.owner, old.secondary_cmdbuf, 0);
                for (const SlotChunk& chunk : old.slot_chunks) {
                    DiscardChunk(chunk.first_slot, chunk.count);
                }
                bucket.spans.erase(bucket.spans.begin());
                g_count.spans_evicted.fetch_add(1, std::memory_order_relaxed);
            }
            if (ShadowSkipEnabled() && !VerifyMode()) {
                for (const u64 addr : span.draw_addrs) {
                    NoteRecordedDraw(addr);
                }
            }
            bucket.spans.push_back(std::move(span));
            BB_GVK_INC(ctx, spans_published);
            if (stamp_bound_mode) {
                NoteUnboundSpan(span_start_addr, span_dwords);
            }
        }
    } else {
        // Nothing drawable: give every chunk (the full ones and the part-filled last one) back.
        ReleaseBuildChunks(build);
        if (build.cmdbuf) {
            (void)build.cmdbuf.reset();
            PushReturned(ctx, {build.cmdbuf, 0});
        }
    }
    if (ctx.local_count.pending >= 64) {
        ctx.FlushLocalCounters();
    }
    ResetBuildState(ctx.build);
    NoteOpenSpan(ctx, false, 0);
}

void CloseSpan(GameThreadCtx& ctx, CloseReason reason) noexcept {
    if (ctx.build.open && ctx.build.span.draws != 0) {
        BB_GVK_INC(ctx, close_reasons[u32(reason)]);
    }
    PublishBuild(ctx);
}

/// The CloseReason::Other breakdown: the report names why a span that was not ended by a packet
/// or a draw reject still closed early.
enum class OtherClose : u8 { NonContig, Invalid, DcbSwitch, ImportedSwitch };
void CloseSpanOther(GameThreadCtx& ctx, OtherClose what) noexcept {
    if (ctx.build.open && ctx.build.span.draws != 0) {
        switch (what) {
        case OtherClose::NonContig:
            BB_GVK_INC(ctx, other_non_contig);
            break;
        case OtherClose::Invalid:
            BB_GVK_INC(ctx, other_invalid);
            break;
        case OtherClose::DcbSwitch:
            BB_GVK_INC(ctx, other_dcb_switch);
            break;
        case OtherClose::ImportedSwitch:
            BB_GVK_INC(ctx, other_imported_switch);
            break;
        }
    }
    CloseSpan(ctx, CloseReason::Other);
}

/// Applies one register-writing packet to the shadow and marks the words known. `written`, when
/// given, also receives every word the packet wrote, in packet order.
void ApplyToShadow(DcbStream& stream, const u32* packet, u32 body_words, BbCp::Op op,
                   std::vector<u32>* written = nullptr) noexcept {
    u64 checksum = 0;
    const u64 old_vs = stream.shadow.vs_program.Address<u64>();
    const u64 old_ps = stream.shadow.ps_program.Address<u64>();
    const u64 old_hs = stream.shadow.hs_program.Address<u64>();
    const u64 old_gs = stream.shadow.gs_program.Address<u64>();
    const u64 old_es = stream.shadow.es_program.Address<u64>();
    const u64 old_ls = stream.shadow.ls_program.Address<u64>();
    const u32 old_stage_en = stream.shadow.stage_enable.raw;
    // BB_GAME_VK_DIRECT_SEED_CACHE: a template seed and its hashes depend on the snapshot-range
    // words and the program addresses; bump the stream's version only when one of them really
    // takes another value (a rewritten viewport/format word must not invalidate the seed).
    bool seed_changed = op == BbCp::Op::ClearState;
    bool static_reg_changed = op == BbCp::Op::ClearState;
    bool dynamic_reg_changed = op == BbCp::Op::ClearState;
    const bool mask_statics = StaticsMaskEnabled();
    const auto note_seed_words = [&](u32 first, u32 count, const u32* values) {
        if (first >= Gcn::Regs::NumRegs) {
            return;
        }
        count = std::min(count, Gcn::Regs::NumRegs - first);
        for (u32 i = 0; i < count; ++i) {
            const u32 word = first + i;
            if (InSnapshotRanges(word) && stream.shadow.reg_array[word] != values[i]) {
                seed_changed = true;
                const u32 smask = StaticSeedWordMask(
                    word, mask_statics, StaticsExtEnabled(),
                    g_caps.dynamic_depth_clip_negative_one_to_one,
                    g_caps.dynamic_depth_clip_enable, g_caps.dynamic_depth_clamp_enable);
                if (smask != 0 &&
                    ((stream.shadow.reg_array[word] & smask) != (values[i] & smask))) {
                    static_reg_changed = true;
                } else {
                    dynamic_reg_changed = true;
                }
            }
        }
    };
    switch (op) {
    case BbCp::Op::SetConfigReg:
        if (body_words >= 1) {
            note_seed_words(BbCp::Bank::Config + (packet[1] & 0xFFFF), body_words - 1,
                            packet + 2);
        }
        break;
    case BbCp::Op::SetContextReg:
        if (body_words >= 1) {
            note_seed_words(BbCp::Bank::Context + (packet[1] & 0xFFFF), body_words - 1,
                            packet + 2);
        }
        break;
    case BbCp::Op::SetUconfigReg:
        if (body_words >= 1) {
            note_seed_words(BbCp::Bank::Uconfig + (packet[1] & 0xFFFF), body_words - 1,
                            packet + 2);
        }
        break;
    default:
        break;
    }
    BbCp::CommandProcessor::ApplyGraphicsRegisterPacket(stream.shadow, packet, checksum, nullptr,
                                                        nullptr, false, 0);
    if (old_stage_en != stream.shadow.stage_enable.raw) {
        seed_changed = true;
        static_reg_changed = true;
    }
    if (old_vs != stream.shadow.vs_program.Address<u64>() ||
        old_ps != stream.shadow.ps_program.Address<u64>() ||
        old_hs != stream.shadow.hs_program.Address<u64>() ||
        old_gs != stream.shadow.gs_program.Address<u64>() ||
        old_es != stream.shadow.es_program.Address<u64>() ||
        old_ls != stream.shadow.ls_program.Address<u64>()) {
        seed_changed = true;
    }
    if (seed_changed) {
        ++stream.seed_version;
    }
    if (static_reg_changed) {
        ++stream.static_regs_version;
    }
    if (dynamic_reg_changed) {
        ++stream.dynamic_version;
    }
    const u32* body = packet + 1;
    switch (op) {
    case BbCp::Op::ClearState:
        stream.clear_state_seen = true;
        stream.MarkAllKnown();
        break;
    case BbCp::Op::SetConfigReg:
        stream.MarkKnown(BbCp::Bank::Config + (body[0] & 0xFFFF), body_words - 1, written);
        break;
    case BbCp::Op::SetContextReg:
        stream.MarkKnown(BbCp::Bank::Context + (body[0] & 0xFFFF), body_words - 1, written);
        break;
    case BbCp::Op::SetShReg:
        // Only the graphics SH words below 0x200 are stream state: a write reaching into the
        // compute bank (ComputeShOffset) marks just its graphics prefix.
        if (body_words > 1 && (body[0] & 0xFFFF) < 0x200) {
            const u32 count = std::min(body_words - 1, 0x200u - (body[0] & 0xFFFF));
            stream.MarkKnown(BbCp::Bank::Sh + (body[0] & 0xFFFF), count, written);
        }
        break;
    case BbCp::Op::SetUconfigReg:
        stream.MarkKnown(BbCp::Bank::Uconfig + (body[0] & 0xFFFF), body_words - 1, written);
        break;
    case BbCp::Op::IndexType:
        stream.MarkKnown(BbCp::Reg::VgtDmaIndexType, 1, written);
        break;
    case BbCp::Op::NumInstances:
        stream.MarkKnown(BbCp::Reg::VgtNumInstances, 1, written);
        break;
    case BbCp::Op::IndexBase:
        // The 40-bit base is carried by NoteIndexBase/VerifyCheck: the raw 0xA1F9/0xA1FA words
        // are not needed in the delta, and VGT_DMA_BASE_HI's upper 24 bits are not address bits.
        stream.MarkKnown(BbCp::Reg::VgtDmaBaseHi, 2);
        break;
    case BbCp::Op::IndexBufferSize:
        stream.MarkKnown(BbCp::Reg::VgtNumIndices, 1, written);
        break;
    case BbCp::Op::DrawIndex2:
        stream.MarkKnown(BbCp::Reg::VgtDmaMaxSize, 1, written);
        stream.MarkKnown(BbCp::Reg::VgtDmaBase, 1);
        stream.MarkKnown(BbCp::Reg::VgtDmaBaseHi, 1);
        stream.MarkKnown(BbCp::Reg::VgtNumIndices, 1, written);
        stream.MarkKnown(BbCp::Reg::VgtDrawInitiator, 1, written);
        break;
    case BbCp::Op::DrawIndexOffset2:
        stream.MarkKnown(BbCp::Reg::VgtDmaMaxSize, 1, written);
        stream.MarkKnown(BbCp::Reg::VgtNumIndices, 1, written);
        stream.MarkKnown(BbCp::Reg::VgtDrawInitiator, 1, written);
        break;
    case BbCp::Op::DrawIndexAuto:
        stream.MarkKnown(BbCp::Reg::VgtNumIndices, 1, written);
        stream.MarkKnown(BbCp::Reg::VgtDrawInitiator, 1, written);
        break;
    default:
        break;
    }
}

bool PassStateKnown(const DcbStream& stream) noexcept {
    return stream.RangeKnown(0xA010, 8) && // DB_Z_INFO..DB_DEPTH_SLICE
           stream.RangeKnown(0xA08E, 2) && // target masks
           stream.RangeKnown(0xA202, 1) && // CB_COLOR_CONTROL
           stream.RangeKnown(0xA318, 0x78) && // eight colour targets
           stream.RangeKnown(0xA2D5, 1);      // VGT_SHADER_STAGES_EN
}

bool TargetFormatsKnown(const DcbStream& stream) noexcept {
    return PassStateKnown(stream);
}

bool IsIndexedDraw(BbCp::Op op) noexcept {
    return op == BbCp::Op::DrawIndex2 || op == BbCp::Op::DrawIndexOffset2;
}

/// Resolves the `target_scale` and `scene_size` a draw will have at execute time so spans
/// recorded ahead of `bb:GpuComm` across a scene<->UI pass boundary do not bake a stale scale.
void EffectivePassScale(const Gcn::Regs& regs, const PassEnv& env,
                        std::array<float, 2>& out_scale, u32& out_scene_size) noexcept {
    if (!ScaleKeyEnabled()) {
        out_scale = {env.target_scale[0], env.target_scale[1]};
        out_scene_size = env.scene_size;
        return;
    }
    const bool color_disabled =
        regs.color_control.mode == Gcn::ColorControl::OperationMode::Disable;
    const u64 raw_cb0_addr = regs.color_buffers[0] ? regs.color_buffers[0].Address() : 0;
    const u64 cb0_addr =
        (!color_disabled && regs.color_target_mask.GetMask(0) != 0) ? raw_cb0_addr : 0;
    const u64 db_addr =
        regs.depth_buffer.DepthValid()
            ? regs.depth_buffer.DepthAddress()
            : (regs.depth_buffer.StencilValid() ? regs.depth_buffer.StencilAddress() : 0);
    const bool is_ui_target =
        env.ui_output_width != 0 &&
        ((cb0_addr != 0 && cb0_addr == env.ui_color_addr) ||
         (cb0_addr == 0 && db_addr != 0 &&
          (db_addr == env.ui_depth_addr || raw_cb0_addr == env.ui_color_addr)));
    if (is_ui_target) {
        out_scene_size = 0;
        const auto& vp = regs.viewports[0];
        const bool native_coords =
            env.ui_native_ui != 0 &&
            (UiComposition::NativeViewport(vp.xscale * 2, vp.yscale * 2) ||
             (regs.IsClipDisabled() && !regs.viewport_control.xscale_enable &&
              !regs.viewport_control.yscale_enable));
        out_scale = UiComposition::Scale(env.ui_guest_width, env.ui_guest_height,
                                         env.ui_output_width, env.ui_output_height, native_coords);
        return;
    }
    if (env.scene_size == 0) {
        out_scene_size = 0;
        out_scale = {1.0f, 1.0f};
        return;
    }
    out_scene_size = env.scene_size;
    out_scale = {env.target_scale[0], env.target_scale[1]};
}

/// The viewport transform of the first viewport, as the pass push block carries it (raster_bind's
/// MakeUserData and ScaleToTarget).
void FillPassTransform(const Gcn::Regs& regs, const float target_scale[2],
                       Shader::AbiV2::ReadyCompactPassPush& push) noexcept {
    const auto& ctl = regs.viewport_control;
    const auto& vp = regs.viewports[0];
    push.xoffset = (ctl.xoffset_enable ? vp.xoffset : 0.f) * target_scale[0];
    push.xscale = (ctl.xscale_enable ? vp.xscale : 1.f) * target_scale[0];
    push.yoffset = (ctl.yoffset_enable ? vp.yoffset : 0.f) * target_scale[1];
    push.yscale = (ctl.yscale_enable ? vp.yscale : 1.f) * target_scale[1];
}

bool BeginSpan(GameThreadCtx& ctx, const PublishedPipeline& pub,
               const PipelineRenderingFormats& formats, const PassEnv& env,
               u64 start_addr, const Gcn::Regs& regs) noexcept {
    RecordedSpan& span = ctx.build.span;
    span = {};
    span.start_addr = start_addr;
    span.formats = formats;
    span.formats_hash = HashRenderingFormats(formats);
    span.expected_static_hash = HashGamePipelineStaticState(regs, u32(regs.primitive_type));
    span.expected_inherited_hash = HashInheritedPassState(regs);
    span.expected_dynamic_base_hash = HashDynamicBaseState(regs);
    span.table_epoch = env.table_epoch;
    span.table_masks = env.table_masks;
    span.invalidation_epoch = env.invalidation_epoch;
    span.set1 = env.bindless_set;
    span.set2 = env.ready_set;
    span.gpu_write_seq = g_gpu_memory != nullptr ? g_gpu_memory->SourceVersion() : 0;
    span.published = &pub;
    span.prim_topology = u32(regs.primitive_type);
    std::array<float, 2> effective_scale{};
    u32 effective_scene_size = 0;
    EffectivePassScale(regs, env, effective_scale, effective_scene_size);
    span.recorded_target_scale = effective_scale;
    span.jitter_scene = env.jitter_scene;
    span.jitter_ndc = {env.jitter_ndc[0], env.jitter_ndc[1]};
    Shader::AbiV2::ReadyCompactPassPush& pass = span.recorded_cpass;
    pass = {};
    FillPassTransform(regs, effective_scale.data(), pass);
    // A motion span's draws are the gated static class: the ordinary path's own parameter for
    // them is 0 (no history slot), whatever the last inline draw published in the environment.
    pass.motion_param = pub.motion_vectors ? 0u : env.ui_motion_param;
    pass.scene_size = effective_scene_size;
    pass.zero_bda_lo = u32(env.zero_bda);
    pass.zero_bda_hi = u32(env.zero_bda >> 32);
    pass.table_epoch = env.table_epoch;
    pass.table_masks = env.table_masks;
    const u64 rows = pub.multistage ? MultiRowsBaseBda() : RowsBaseBda();
    pass.rows_base_bda_lo = u32(rows);
    pass.rows_base_bda_hi = u32(rows >> 32);
    ctx.build.open = true;
    ctx.build.any_draw = false;
    ctx.build.last_pipeline = nullptr;
    ctx.build.last_dynamic_hash = 0;
    ctx.build.dyn_state.Reset();
    ctx.build.delta.Clear();
    ctx.build.pending_hash = 0;
    ctx.build.pending_dwords = 0;
    ctx.build.committed_hash = 0;
    ctx.build.committed_dwords = 0;
    ctx.build.committed_first_word = 0;
    ctx.build.committed_last_word = 0;
    ctx.build.last_noted_ib_va = 0;
    ctx.build.last_noted_ib_size = 0;
    ctx.build.last_noted_vb_begin = 0;
    ctx.build.last_noted_vb_end = 0;
    ctx.build.last_hw_vb_pub = nullptr;
    ctx.build.last_hw_vb_first_block = 0;
    ctx.build.last_hw_vb_end_block = 0;
    NoteOpenSpan(ctx, true, start_addr);
    return true;
}

bool ReserveSlot(GameThreadCtx& ctx, u32& out_slot) noexcept {
    SpanSlots& slots = ctx.build.slots;
    if (slots.NeedsChunk()) {
        if (slots.held) {
            // The current chunk is full: flush it and keep it as part of this span.
            FlushInputs(slots.first, slots.used);
            if (HostPrepEnabled()) {
                if (ShaderV2::ReadyGpuFlatPrepVerify()) {
                    FlushVerifyRows(slots.first, slots.used);
                    if (HostPrepMultiEnabled()) {
                        FlushMultiVerifyRows(slots.first, slots.used);
                    }
                } else if (slots.host_ok) {
                    FlushRows(slots.first, slots.used);
                    if (HostPrepMultiEnabled()) {
                        FlushMultiRows(slots.first, slots.used);
                    }
                    MarkChunkHostPrepped(slots.first, slots.host_table_epoch, slots.host_inv_epoch,
                                         slots.host_ready_set, slots.host_resolve_snapshot);
                } else {
                    ctx.build.span.any_gpu_prep_needed = true;
                }
            }
            ctx.build.span.slot_chunks.push_back(slots.CompleteFull());
        }
        u32 first = 0;
        if (!ReserveChunk(kChunkSlots, first)) {
            // The completed chunks stay in the span so PublishBuild/CloseSpan can release them.
            g_count.spans_rejected_limit.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        slots.Begin(first);
    }
    out_slot = slots.Next();
    return true;
}

bool SplitHostPrepChunk(GameThreadCtx& ctx, u32& out_slot) noexcept {
    SpanSlots& slots = ctx.build.slots;
    if (!slots.held || slots.used == 0) {
        out_slot = slots.Next();
        return true;
    }
    FlushInputs(slots.first, slots.used);
    if (slots.host_ok) {
        FlushRows(slots.first, slots.used);
        if (HostPrepMultiEnabled()) {
            FlushMultiRows(slots.first, slots.used);
        }
        MarkChunkHostPrepped(slots.first, slots.host_table_epoch, slots.host_inv_epoch,
                             slots.host_ready_set, slots.host_resolve_snapshot);
    } else {
        ctx.build.span.any_gpu_prep_needed = true;
    }
    if (const u32 tail = slots.Tail(); tail != 0) {
        DiscardChunk(slots.first + slots.used, tail);
    }
    SlotChunk chunk{};
    if (slots.SealTail(chunk)) {
        ctx.build.span.slot_chunks.push_back(chunk);
    }
    u32 first = 0;
    if (!ReserveChunk(kChunkSlots, first)) {
        g_count.spans_rejected_limit.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    slots.Begin(first);
    out_slot = slots.Next();
    return true;
}

bool BeginSecondary(GameThreadCtx& ctx) noexcept {
    if (ctx.build.cmdbuf) {
        return true;
    }
    const vk::CommandBuffer cmd = AcquireSecondary(ctx);
    if (!cmd) {
        return false;
    }
    RecordedSpan& span = ctx.build.span;
    // The pass environment decides whether this secondary may run inside an active query
    // scope; an unpublished environment means the draw cannot be recorded at all. Read it
    // before cmd.begin: a refusal must hand the never-begun command buffer back as it is.
    PassEnv env{};
    if (!ReadPassEnv(env) || !env.ready_layout) {
        PushReturned(ctx, {cmd, 0});
        return false;
    }
    // The secondary's inheritance flags must equal the primary's minus CONTENTS_SECONDARY
    // (VUID-vkCmdExecuteCommands-flags-06026). A mixed pass (session constant) begins every
    // instance with CONTENTS_INLINE|CONTENTS_SECONDARY, so the secondary declares INLINE too.
    const bool mixed_pass = g_scheduler != nullptr && g_scheduler->MixedPasses();
    ctx.build.rendering = span.formats.InheritanceRenderingInfo(
        mixed_pass ? vk::RenderingFlags{vk::RenderingFlagBits::eContentsInlineKHR}
                   : vk::RenderingFlags{});
    ctx.build.inheritance = vk::CommandBufferInheritanceInfo{};
    ctx.build.inheritance.renderPass = nullptr;
    ctx.build.inheritance.occlusionQueryEnable =
        env.caps.inherited_queries ? VK_TRUE : VK_FALSE;
    ctx.build.inheritance.queryFlags =
        (env.caps.inherited_queries && env.caps.occlusion_query_precise)
            ? vk::QueryControlFlagBits::ePrecise
            : vk::QueryControlFlags{};
    ctx.build.inheritance.pNext = &ctx.build.rendering;
    span.inherited_queries = env.caps.inherited_queries;
    const vk::CommandBufferBeginInfo info{
        .flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit |
                 vk::CommandBufferUsageFlagBits::eRenderPassContinue,
        .pInheritanceInfo = &ctx.build.inheritance,
    };
    const vk::PipelineLayout layout = env.ready_layout;
    {
        const RecordProfScope bine_vk_begin{ctx, RecordProf::VkBeginEnd};
        if (cmd.begin(info) != vk::Result::eSuccess) {
            PushReturned(ctx, {cmd, 0});
            return false;
        }
        if (env.bindless_set) {
            cmd.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, layout,
                                   Shader::AbiV2::BindlessSet, env.bindless_set, {});
        }
        if (env.ready_set) {
            cmd.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, layout, Shader::AbiV2::ReadySet,
                                   env.ready_set, {});
        }
        cmd.pushConstants(layout, AllGraphicsStageBits, 0, sizeof(span.recorded_cpass),
                          &span.recorded_cpass);
    }
    ctx.build.last_cpass = span.recorded_cpass;
    ctx.build.has_last_write_masks = false;
    // A fresh command buffer starts with no bound index/vertex buffers: the first draw must
    // emit its bindings even if the previous secondary ended with the same ones.
    ctx.build.has_last_index = false;
    if (VbIbFastEnabled()) {
        ctx.build.has_last_vertex_input = false;
        ctx.build.last_vb_count = 0;
    }
    ctx.build.cmdbuf = cmd;
    return true;
}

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

bool ResolveIndexRange(const Gcn::Regs& regs, u32 index_offset, IndexRange& out) noexcept {
    out = {};
    out.index16 = regs.index_buffer_type.index_type == Gcn::IndexType::Index16;
    out.size = out.index16 ? 2u : 4u;
    out.base = regs.index_base_address.Address<u64>() + u64(index_offset) * out.size;
    out.count = regs.num_indices;
    if (out.base == 0 || out.count == 0) {
        return false;
    }
    out.byte_size = u64(out.count) * out.size;
    // The in-place binding may not wrap the top of the address space.
    return out.byte_size - 1 <= ~u64{0} - out.base;
}

/// Resolves `[va, va + size)` to a valid GpuMemory VRAM mirror buffer if the entire range is
/// covered by a single mirror and all spanned blocks are valid. Reads ValidVersion() before and
/// after to guard against TOCTOU.
bool TryResolveMirrorBufferFrom(const BbLayer::GpuMemory* memory, u64 va, u64 size,
                                vk::Buffer& out_buffer, vk::DeviceSize& out_offset,
                                u64& out_valid_version) noexcept {
    if (memory == nullptr || va == 0 || size == 0 || size > ~u64{0} - va) {
        return false;
    }
    const u64 valid_version = memory->ValidVersion();
    const auto mirror = memory->MirrorAt(va);
    if (!mirror || mirror->buffer == VK_NULL_HANDLE || va < mirror->base ||
        size > (mirror->base + mirror->size) - va) {
        return false;
    }
    const u32 block_shift = memory->BlockShift();
    const u64 first_block = va >> block_shift;
    const u64 end_block = ((va + size - 1) >> block_shift) + 1;
    if (!memory->AllValid(first_block, end_block) || memory->ValidVersion() != valid_version) {
        return false;
    }
    out_buffer = vk::Buffer(mirror->buffer);
    out_offset = va - mirror->base;
    out_valid_version = valid_version;
    return true;
}

bool TryResolveMirrorBuffer(u64 va, u64 size, vk::Buffer& out_buffer, vk::DeviceSize& out_offset,
                            u64& out_valid_version) noexcept {
    return TryResolveMirrorBufferFrom(g_gpu_memory, va, size, out_buffer, out_offset,
                                      out_valid_version);
}

bool ResolveIndex(const Gcn::Regs& regs, BbCp::Op op, u32 index_offset,
                  IndexSource& out) noexcept {
    if (g_gpu_memory == nullptr) {
        return false;
    }
    IndexRange range{};
    if (!ResolveIndexRange(regs, index_offset, range)) {
        return false;
    }
    if (GpuVbIbEnabled() && IsGpuWrittenIbRange(range.base, range.byte_size)) {
        vk::Buffer mirror_buf{};
        vk::DeviceSize mirror_off = 0;
        u64 valid_version = 0;
        if (TryResolveMirrorBuffer(range.base, range.byte_size, mirror_buf, mirror_off,
                                   valid_version)) {
            out.buffer = mirror_buf;
            out.offset = mirror_off;
            out.type = range.index16 ? vk::IndexType::eUint16 : vk::IndexType::eUint32;
            out.count = range.count;
            out.first_index = 0;
            out.va = range.base;
            out.byte_size = range.byte_size;
            out.is_mirror = true;
            out.valid_version = valid_version;
            return true;
        }
    }
    BbLayer::InPlaceBinding binding{};
    if (!g_gpu_memory->ResolveInPlaceNoPopulate(range.base, range.byte_size, binding)) {
        return false;
    }
    // A read-only mirror keeps the identical bytes in guest RAM, so the in-place binding stays
    // valid; a GPU write into the index range is checked by the executor (HasGpuWrittenInRange)
    // before the span's in-place binding is used. Such a draw stays inline.
    out.buffer = vk::Buffer(binding.buffer);
    out.offset = binding.offset;
    out.type = range.index16 ? vk::IndexType::eUint16 : vk::IndexType::eUint32;
    out.count = range.count;
    out.first_index = 0;
    out.va = range.base;
    out.byte_size = range.byte_size;
    out.is_mirror = false;
    out.valid_version = 0;
    return static_cast<bool>(out.buffer);
}

/// BB_GAME_VK_DIRECT_PREP_REUSE: a repeated index draw (same range, no source or mirror change)
/// reuses the previous in-place binding instead of translating and searching the source list
/// again. The answer carries the versions it was derived under, exactly like InPlaceBinding.
bool ResolveIndexCached(GameThreadCtx& ctx, const Gcn::Regs& regs, BbCp::Op op,
                        u32 index_offset, IndexSource& out) noexcept {
    if (!PrepReuseEnabled() || g_gpu_memory == nullptr) {
        return ResolveIndex(regs, op, index_offset, out);
    }
    IndexRange range{};
    if (!ResolveIndexRange(regs, index_offset, range)) {
        return false;
    }
    const bool vbib_fast = VbIbFastEnabled();
    if (GpuVbIbEnabled() && (!vbib_fast || (g_gpu_ib_table.Version() & 1ull) != 0) &&
        IsGpuWrittenIbRange(range.base, range.byte_size)) {
        return ResolveIndex(regs, op, index_offset, out);
    }
    GameThreadCtx::IndexCache& cache = ctx.index_cache;
    const u64 source_version = g_gpu_memory->SourceVersion();
    const u64 valid_version = g_gpu_memory->ValidVersion();
    // The type is part of the key: 16-bit indices with twice the count and 32-bit indices with
    // half the count name the same base and byte size, and only the type (and count) tell them
    // apart. With equal type and byte size the count follows.
    const vk::IndexType range_type =
        range.index16 ? vk::IndexType::eUint16 : vk::IndexType::eUint32;
    if (cache.buffer && cache.va == range.base && cache.size == range.byte_size &&
        cache.type == range_type && cache.source_version == source_version &&
        cache.valid_version == valid_version) {
        out.buffer = cache.buffer;
        out.offset = cache.offset;
        out.type = cache.type;
        out.count = range.count;
        out.first_index = 0;
        out.va = range.base;
        out.byte_size = range.byte_size;
        return true;
    }
    if (!ResolveIndex(regs, op, index_offset, out)) {
        return false;
    }
    cache.va = out.va;
    cache.size = out.byte_size;
    cache.source_version = source_version;
    cache.valid_version = valid_version;
    cache.offset = out.offset;
    cache.buffer = out.buffer;
    cache.type = out.type;
    return true;
}

/// BB_GAME_VK_DIRECT_REPORT: remembers the distinct (vs, ps) pairs a no_candidate reject named,
/// so the report can print the hot pairs from the level instead of the boot budget's samples.
/// Open-addressed with a bounded probe; a full table drops the new pair (counters only).
void NoteMissPair(u64 vs, u64 ps) noexcept {
    static const bool report = bb_env_on("BB_GAME_VK_DIRECT_REPORT");
    if (!report) {
        return;
    }
    {
        u32 variants = 0;
        const auto kind = LookupTemplatePair(vs, ps, variants);
        g_count.pipe_miss_pair_kind[u32(kind)].fetch_add(1, std::memory_order_relaxed);
    }
    u64 key = vs * 0x9E3779B97F4A7C15ull ^ ps;
    key ^= key >> 33;
    key *= 0xff51afd7ed558ccdull;
    key ^= key >> 33;
    key |= 1; // 0 means "empty"
    u32 index = u32(key) & (kMissPairSlots - 1);
    for (u32 probe = 0; probe < 8; ++probe, index = (index + 1) & (kMissPairSlots - 1)) {
        MissPair& pair = g_count.pipe_miss_pair[index];
        const u64 seen = pair.key.load(std::memory_order_acquire);
        if (seen == key) {
            pair.count.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (seen != 0) {
            continue;
        }
        u64 expected = 0;
        if (pair.key.compare_exchange_strong(expected, key, std::memory_order_acq_rel)) {
            pair.vs.store(vs, std::memory_order_relaxed);
            pair.ps.store(ps, std::memory_order_relaxed);
            pair.count.store(1, std::memory_order_relaxed);
            return;
        }
        if (expected == key) {
            pair.count.fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }
}

/// BB_GAME_VK_DIRECT_REPORT: a small sample of each distinct reject class (boot `no_env` must
/// not starve the bridge's `pipe_miss`), with the state the directory lookup saw and what the
/// sliced stream had written. Cheap when the variable is unset (one static read).
///
/// The first four rejects of each class are printed as they happen (boot). After that every
/// 65536th reject of the class is sampled until 48 extra lines were printed: the level's rejects
/// arrive long after the frame counter passed its boot threshold, so a frame-based "steady"
/// budget used to be spent entirely on loading and left the level unexplained.
void ReportDrawReject(const char* reason, const char* detail, const DcbStream& stream,
                      const PublishedPipeline* pub, u32 candidates = 0) noexcept {
    static const bool report = bb_env_on("BB_GAME_VK_DIRECT_REPORT");
    if (!report) {
        return;
    }
    static constexpr std::array<const char*, 9> kClasses{{
        "env", "state", "pipe_miss", "pipe_ineligible", "pipe_no_plan", "pipe_fmt_corrupt",
        "pipe_fmt_mismatch", "limit", "index",
    }};
    static std::array<std::atomic<u32>, kClasses.size()> printed{};
    std::size_t class_index = kClasses.size();
    for (std::size_t i = 0; i < kClasses.size(); ++i) {
        if (std::strcmp(kClasses[i], reason) == 0) {
            class_index = i;
            break;
        }
    }
    if (class_index == kClasses.size()) {
        return;
    }
    const u32 seen = printed[class_index].fetch_add(1, std::memory_order_relaxed);
    const bool boot_sample = seen < 4;
    // Every 4096th reject of the class, not every 65536th: a level can stay below 65536 rejects
    // of one class, and then the boot samples are all the report ever shows.
    const bool periodic_sample = !boot_sample && (seen & 0xFFF) == 0;
    if (!boot_sample && !periodic_sample) {
        return;
    }
    if (periodic_sample && g_count.reject_samples.fetch_add(1, std::memory_order_relaxed) >= 48) {
        return;
    }
    PipelineRenderingFormats formats{};
    bool formats_known = false;
    u64 formats_hash = 0;
    if (g_instance != nullptr) {
        formats_known =
            PassStateKnown(stream) && BuildFormatsFromRegs(*g_instance, stream.shadow, formats);
        if (formats_known) {
            formats_hash = HashRenderingFormats(formats);
        }
    }
    const u64 vs = stream.shadow.vs_program.Address<u64>();
    const u64 ps = stream.shadow.ps_program.Address<u64>();
    const u32 prim = u32(stream.shadow.primitive_type);
    const u32 stage_en = stream.shadow.stage_enable.raw;
    const u64 static_hash = HashGamePipelineStaticState(stream.shadow, prim);
    const u64 plain_hash = HashGamePipelineStaticStateNoFormats(stream.shadow, prim);
    if (detail != nullptr) {
        std::printf("Game VK direct report: draw reject %s (%s): vs %#llx ps %#llx prim %u "
                    "stage_en %#x static_hash %#llx plain_hash %#llx formats_known %d "
                    "formats_hash %#llx written_snap %zu clear_state %d candidates %u\n",
                    reason, detail, (unsigned long long)vs, (unsigned long long)ps, prim,
                    stage_en, (unsigned long long)static_hash, (unsigned long long)plain_hash,
                    int(formats_known), (unsigned long long)formats_hash,
                    stream.written_snapshot_words.size(), int(stream.clear_state_seen),
                    candidates);
    } else {
        std::printf("Game VK direct report: draw reject %s: vs %#llx ps %#llx prim %u "
                    "stage_en %#x static_hash %#llx plain_hash %#llx formats_known %d "
                    "formats_hash %#llx written_snap %zu clear_state %d candidates %u\n",
                    reason, (unsigned long long)vs, (unsigned long long)ps, prim, stage_en,
                    (unsigned long long)static_hash, (unsigned long long)plain_hash,
                    int(formats_known), (unsigned long long)formats_hash,
                    stream.written_snapshot_words.size(), int(stream.clear_state_seen),
                    candidates);
    }
    if (detail != nullptr && std::strcmp(reason, "state") == 0 &&
        std::strcmp(detail, "programs") == 0) {
        std::printf("Game VK direct report:   dcb %#llx begin %#llx end %#llx cursor %#llx\n",
                    (unsigned long long)stream.dcb, (unsigned long long)stream.walk_begin,
                    (unsigned long long)stream.walk_end, (unsigned long long)stream.walk_cursor);
    }
    if (std::strcmp(reason, "pipe_miss") == 0) {
        u32 variants = 0;
        const char* pair = "unknown";
        switch (LookupTemplatePair(vs, ps, variants)) {
        case TemplatePair::Known: pair = "known"; break;
        case TemplatePair::Ambiguous: pair = "ambiguous"; break;
        case TemplatePair::Overflowed: pair = "OVERFLOWED"; break;
        case TemplatePair::Unknown: break;
        }
        std::printf("Game VK direct report:   template %s (%u variants), vs_known %d ps_known %d\n",
                    pair, variants, int(stream.RangeKnown(0x2C48, 2)),
                    int(stream.RangeKnown(0x2C08, 2)));
    }
    if (pub != nullptr) {
        std::printf("Game VK direct report:   published formats_hash %#llx plan_id %u eligible %d "
                    "ineligible_flags %#x inherited_hash %#llx\n",
                    (unsigned long long)pub->formats_hash, pub->plan_id, int(pub->eligible),
                    u32(pub->ineligible_flags), (unsigned long long)pub->inherited_state_hash);
    }
}

/// BB_GAME_VK_DIRECT_WITNESS (on unless set to 0): a directory entry names the draw's V# formats
/// (the fetch attributes' and the two v2 plans' formatted buffers' word 3). The pipeline's module
/// bakes the format's unpack/conversion code in, so an entry published for another format must
/// not be recorded: the draw falls back to the old path, which publishes its own variant.
bool WitnessEnabled() noexcept {
    static const bool enabled = !bb_env_off("BB_GAME_VK_DIRECT_WITNESS");
    return enabled;
}

std::atomic<int> g_witness_ext_override{-1};

bool WitnessExtEnabledImpl() noexcept {
    const int ov = g_witness_ext_override.load(std::memory_order_relaxed);
    if (ov >= 0) {
        return ov != 0;
    }
    static const bool enabled = Enabled() && !bb_env_off("BB_GAME_VK_DIRECT_WITNESS_EXT");
    return enabled;
}

u64 WitnessMix(u64 hash, u64 value) noexcept {
    hash ^= value + 0x9E3779B97F4A7C15ull + (hash << 6) + (hash >> 2);
    hash *= 0xFF51AFD7ED558CCDull;
    hash ^= hash >> 32;
    return hash;
}

/// The V# word 3 a fetch attribute reads from `ud`: the table pointer in the attribute's SGPR
/// pair, the V# at its dword offset, then the instruction's typed-format override, exactly as
/// VertexAttribute::GetSharp builds it. Only word 3 (dst_sel/num_format/data_format/type) names
/// the format; the base address and stride are per-draw data the module reads at run time.
bool WitnessFetchSharp(const WitnessAttribute& attr, std::span<const u32> ud,
                       Gcn::Buffer& out_sharp) noexcept {
    if (u32(attr.sgpr_base) + 1 >= ud.size()) {
        return false;
    }
    const u64 table = (u64(ud[attr.sgpr_base]) | (u64(ud[u32(attr.sgpr_base) + 1]) << 32)) &
                      kFetchAddressMask;
    std::array<u32, 4> words{};
    if (table != 0) {
        V2BindTables::Snapshot(table + u64(attr.dword_offset) * 4, 16, words);
    }
    std::memcpy(&out_sharp, words.data(), sizeof(out_sharp));
    out_sharp.base_address += attr.inst_offset;
    if (attr.data_format != 0) {
        out_sharp.data_format = attr.data_format;
        out_sharp.num_format = attr.num_format;
    }
    return true;
}

bool WitnessFetchWord3(const WitnessAttribute& attr, std::span<const u32> ud,
                       u32& word3) noexcept {
    Gcn::Buffer sharp;
    if (!WitnessFetchSharp(attr, ud, sharp)) {
        return false;
    }
    std::memcpy(&word3, reinterpret_cast<const u8*>(&sharp) + 12, sizeof(word3));
    return true;
}

struct VbMergedRange {
    u64 begin = 0;
    u64 end = 0;
};

bool ResolveHwVertexBuffers(
    HwVbCache& vb_cache, const PublishedPipeline& pub, const Gcn::Regs& effective,
    const DynamicDeviceCaps& caps, HwVertexInputDesc& out_vi,
    std::array<vk::Buffer, kMaxHwVertexAttributes>& out_buffers,
    std::array<vk::DeviceSize, kMaxHwVertexAttributes>& out_offsets,
    std::array<vk::DeviceSize, kMaxHwVertexAttributes>& out_sizes, u64& out_source_version,
    bool vbib_fast = false, std::span<const u32> pre_vs_ud = {},
    std::array<VbMergedRange, kMaxHwVertexAttributes>* out_merged_ranges = nullptr,
    u32* out_merged_count = nullptr) noexcept {
    out_source_version = 0;
    if (out_merged_count != nullptr) {
        *out_merged_count = 0;
    }
    const u32 count = u32(pub.fetch_attributes.size());
    if (count > kMaxHwVertexAttributes) {
        return false;
    }
    std::array<Gcn::Buffer, kMaxHwVertexAttributes> sharps{};
    std::span<const u32> vs_ud = pre_vs_ud;
    if (!vbib_fast) {
        const StagePrograms progs = ResolveStagePrograms(effective);
        vs_ud = progs.vertex_prog != nullptr ? std::span<const u32>{progs.vertex_prog->user_data}
                                             : std::span<const u32>{};
    }
    for (u32 i = 0; i < count; ++i) {
        if (!WitnessFetchSharp(pub.fetch_attributes[i], vs_ud, sharps[i])) {
            return false;
        }
    }
    if (!BuildHwVertexInput(pub.fetch_attributes, {sharps.data(), count},
                            effective.vgt_instance_step_rate_0,
                            effective.vgt_instance_step_rate_1, caps.max_vertex_stride, out_vi)) {
        return false;
    }
    if (count == 0) {
        return true;
    }
    if (g_gpu_memory == nullptr) {
        for (u32 i = 0; i < count; ++i) {
            if (out_vi.vas[i] != 0) {
                return false;
            }
            out_buffers[i] = VK_NULL_HANDLE;
            out_offsets[i] = 0;
            out_sizes[i] = 0;
        }
        return true;
    }
    struct Range {
        u64 begin = 0;
        u64 end = 0;
        u32 members = 0;
        BbLayer::InPlaceBinding binding{};
        bool resolved = false;
    };
    std::array<Range, kMaxHwVertexAttributes> ranges{};
    u32 range_count = 0;
    for (u32 i = 0; i < count; ++i) {
        if (out_vi.vas[i] == 0 || out_vi.sizes[i] == 0) {
            out_buffers[i] = VK_NULL_HANDLE;
            out_offsets[i] = 0;
            out_sizes[i] = 0;
            continue;
        }
        const u64 va = out_vi.vas[i];
        const u64 end = va + out_vi.sizes[i];
        if (vbib_fast && range_count == 1 && ranges[0].begin == va && ranges[0].end == end) {
            ++ranges[0].members;
            continue;
        }
        ranges[range_count++] = Range{
            .begin = va,
            .end = end,
            .members = 1,
        };
    }
    if (range_count == 0) {
        return true;
    }
    u32 merged_count = 0;
    if (vbib_fast && range_count == 1) {
        merged_count = 1;
    } else {
        std::sort(ranges.begin(), ranges.begin() + range_count,
                  [](const Range& a, const Range& b) { return a.begin < b.begin; });
        for (u32 i = 0; i < range_count; ++i) {
            if (merged_count == 0 || ranges[merged_count - 1].end < ranges[i].begin) {
                ranges[merged_count++] = ranges[i];
            } else {
                ranges[merged_count - 1].end =
                    std::max(ranges[merged_count - 1].end, ranges[i].end);
                ranges[merged_count - 1].members += ranges[i].members;
            }
        }
    }
    if (out_merged_ranges != nullptr && out_merged_count != nullptr) {
        *out_merged_count = merged_count;
        for (u32 m = 0; m < merged_count; ++m) {
            (*out_merged_ranges)[m] = {ranges[m].begin, ranges[m].end};
        }
    }
    const u64 source_version = g_gpu_memory->SourceVersion();
    out_source_version = source_version;
    bool need_individual = false;
    for (u32 m = 0; m < merged_count; ++m) {
        const u64 range_size = ranges[m].end - ranges[m].begin;
        vk::Buffer cached_buf{};
        u64 cached_off = 0;
        if (vb_cache.Lookup(ranges[m].begin, range_size, source_version, cached_buf, cached_off)) {
            ranges[m].binding.buffer = cached_buf;
            ranges[m].binding.offset = cached_off;
            ranges[m].resolved = true;
            continue;
        }
        ranges[m].resolved = g_gpu_memory->ResolveInPlaceNoPopulate(ranges[m].begin, range_size,
                                                                    ranges[m].binding);
        if (ranges[m].resolved) {
            if (g_gpu_memory->SourceVersion() == source_version) {
                vb_cache.Insert(ranges[m].begin, range_size, source_version,
                                vk::Buffer(ranges[m].binding.buffer), ranges[m].binding.offset);
            }
        } else {
            if (ranges[m].members == 1) {
                return false;
            }
            need_individual = true;
        }
    }
    for (u32 i = 0; i < count; ++i) {
        const u64 va = out_vi.vas[i];
        const u64 size = out_vi.sizes[i];
        if (va == 0 || size == 0) {
            continue;
        }
        bool bound = false;
        for (u32 m = 0; m < merged_count; ++m) {
            if (ranges[m].resolved && va >= ranges[m].begin && va + size <= ranges[m].end) {
                out_buffers[i] = vk::Buffer(ranges[m].binding.buffer);
                out_offsets[i] = ranges[m].binding.offset + (va - ranges[m].begin);
                out_sizes[i] = size;
                bound = true;
                break;
            }
        }
        if (!bound) {
            if (!need_individual) {
                return false;
            }
            vk::Buffer cached_buf{};
            u64 cached_off = 0;
            if (vb_cache.Lookup(va, size, source_version, cached_buf, cached_off)) {
                out_buffers[i] = cached_buf;
                out_offsets[i] = cached_off;
                out_sizes[i] = size;
            } else {
                BbLayer::InPlaceBinding binding{};
                if (!g_gpu_memory->ResolveInPlaceNoPopulate(va, size, binding) ||
                    binding.buffer == VK_NULL_HANDLE) {
                    return false;
                }
                if (g_gpu_memory->SourceVersion() == source_version) {
                    vb_cache.Insert(va, size, source_version, vk::Buffer(binding.buffer),
                                    binding.offset);
                }
                out_buffers[i] = vk::Buffer(binding.buffer);
                out_offsets[i] = binding.offset;
                out_sizes[i] = size;
            }
        }
        if (!out_buffers[i]) {
            return false;
        }
    }
    return true;
}

u64 HashHwVertexInput(const HwVertexInputDesc& desc) noexcept {
    u64 h = WitnessMix(0x485756494E505554ull, desc.count); // "HWVINPUT"
    for (u32 i = 0; i < desc.count; ++i) {
        const auto& b = desc.bindings[i];
        const auto& a = desc.attrs[i];
        h = WitnessMix(h, u64(b.binding) | (u64(b.stride) << 8) | (u64(b.inputRate) << 40));
        h = WitnessMix(h, u64(b.divisor) | (u64(a.location) << 32) | (u64(a.binding) << 40) |
                              (u64(a.format) << 48));
        h = WitnessMix(h, a.offset);
    }
    return h;
}

/// Word 3 of one plan V# as the draw's own user data resolves it. A table V# is read through the
/// guest page table (V2BindTables::Resolve, the binder's read); false when it cannot be read, so
/// the draw is not recorded rather than recorded against a witness the draw does not share.
bool WitnessBufferWord3(const WitnessBuffer& buffer, std::span<const u32> ud,
                        u32& word3) noexcept {
    ShaderV2::DescriptorBinding binding{};
    binding.kind = ShaderV2::DescriptorKind(buffer.kind);
    binding.dwords = buffer.dwords;
    binding.usage = buffer.usage;
    binding.table_mask = buffer.table_mask;
    binding.source = buffer.source;
    binding.table_offset = buffer.table_offset;
    binding.immediate = buffer.immediate;
    std::array<u32, 8> dwords{};
    if (!V2BindTables::Resolve(binding, ud, dwords)) {
        return false;
    }
    word3 = dwords[3];
    return true;
}

/// How D1 may record a motion-vector draw. `Static`: the mip/POS0 history the ordinary path
/// prepares for this draw is the constant slot (`motion_param` 0): no Skeleton V# and no
/// per-instance world matrix. `Dynamic`: a bone palette or an instanced matrix feed the draw's
/// history slot, so the secondary would need the per-draw motion parameter; the draw falls back
/// to the ordinary path. `Unknown`: a plan V# could not be read.
enum class MotionClass : u8 { Plain, Static, Dynamic, Unknown };

/// PipelineCache::MotionWanted over the draw's own V#s (the same stride-16 palette rule), then
/// the classes D1 records. Every plan StorageBuffer is resolved from the draw's user data, like
/// the format witness resolves its formatted ones.
MotionClass ClassifyMotion(const ProgramWitness& witness, std::span<const u32> ud,
                           u32 instances) noexcept {
    // BB_OBJECT_MOTION_ALL=1: the old broad selection clears `gated` for every draw, so the
    // ordinary path asks PrepareDraw/PrepareInstancedDraw for a history slot even without a
    // palette. D1 cannot name that parameter here: keep every draw on the ordinary path.
    static const bool all_motion = bb_env_on("BB_OBJECT_MOTION_ALL");
    if (all_motion) {
        return MotionClass::Dynamic;
    }
    bool wanted = false;
    for (const WitnessBuffer& buffer : witness.storage_buffers) {
        ShaderV2::DescriptorBinding binding{};
        binding.kind = ShaderV2::DescriptorKind(buffer.kind);
        binding.dwords = buffer.dwords;
        binding.usage = buffer.usage;
        binding.table_mask = buffer.table_mask;
        binding.source = buffer.source;
        binding.table_offset = buffer.table_offset;
        binding.immediate = buffer.immediate;
        std::array<u32, 8> dwords{};
        if (!V2BindTables::Resolve(binding, ud, dwords)) {
            return MotionClass::Unknown;
        }
        Gcn::Buffer sharp{};
        std::memcpy(&sharp, dwords.data(), sizeof(sharp));
        if (!sharp.Valid() || sharp.GetStride() != 16) {
            continue;
        }
        const Motion::BufferRole role = Motion::ClassifyBuffer(sharp.GetSize());
        if (role == Motion::BufferRole::Other) {
            continue;
        }
        if (role == Motion::BufferRole::Skeleton) {
            return MotionClass::Dynamic;
        }
        wanted = true;
    }
    if (!wanted) {
        return MotionClass::Plain;
    }
    if (instances > 1 && witness.motion_instance_matrix) {
        return MotionClass::Dynamic;
    }
    return MotionClass::Static;
}

bool WitnessResourceWords(const WitnessResource& resource, std::span<const u32> ud,
                          std::array<u32, 8>& dwords) noexcept;
ResCache::Epoch CaptureResEpoch() noexcept;

bool ComputeStageResourceWitness(const ProgramWitness& witness, std::span<const u32> ud,
                                 ResCache* res_cache, bool use_expected_spec,
                                 u64& hash) noexcept {
    const ResCache::Epoch res_epoch =
        res_cache != nullptr ? CaptureResEpoch() : ResCache::Epoch{};
    for (const WitnessResource& resource : witness.ready_resources) {
        std::array<u32, 8> dwords{};
        if (!WitnessResourceWords(resource, ud, dwords)) {
            return false;
        }
        if (resource.kind == u8(ShaderV2::DescriptorKind::SampledImage)) {
            ResCache::ImageKey cache_key{dwords, 0, resource.usage, 0, resource.force_degamma};
            if (res_cache != nullptr) {
                u32 cached_spec = 0;
                u8 cached_kind = 0;
                bool cached_null = false;
                if (res_cache->LookupImageSpec(cache_key, res_epoch, cached_spec, cached_kind,
                                               cached_null)) {
                    const u64 val = cached_null
                                        ? 0x4E554C4C00000000ull
                                        : (use_expected_spec
                                               ? (u64(resource.expected_spec_key) |
                                                  (u64(resource.bindless_kind) << 32))
                                               : (u64(cached_spec) | (u64(cached_kind) << 32)));
                    hash = WitnessMix(hash, val);
                    continue;
                }
            }
            const BbResources::ReadyValues::ImageLookup lookup =
                BbResources::ReadyValues::LookupImage(dwords, resource.usage,
                                                      resource.force_degamma);
            if (!lookup.value.matched) {
                return false;
            }
            if (lookup.value.is_null) {
                if (res_cache != nullptr) {
                    res_cache->StoreImage(cache_key, res_epoch, 0, 0, 0, true);
                }
                hash = WitnessMix(hash, 0x4E554C4C00000000ull);
                continue;
            }
            if (res_cache != nullptr && lookup.memo_valid &&
                (lookup.value.memo.status ==
                     BbResources::ReadyValues::ValueStatus::PublishedEligible ||
                 lookup.value.memo.status == BbResources::ReadyValues::ValueStatus::Pending)) {
                cache_key.spec_key = lookup.value.spec_key;
                cache_key.bindless_kind = lookup.value.bindless_kind;
                res_cache->StoreImage(cache_key, res_epoch, lookup.value.memo.image_tag,
                                      lookup.value.memo.image_gen,
                                      lookup.value.memo.required_seq, false);
            }
            const u32 spec = use_expected_spec ? resource.expected_spec_key : lookup.value.spec_key;
            const u8 kind =
                use_expected_spec ? resource.bindless_kind : lookup.value.bindless_kind;
            hash = WitnessMix(hash, u64(spec) | (u64(kind) << 32));
        } else if (resource.kind == u8(ShaderV2::DescriptorKind::Sampler)) {
            const std::array<u32, 4> raw4{dwords[0], dwords[1], dwords[2], dwords[3]};
            ResCache::SamplerKey cache_key{raw4, 0, resource.sampler_edits, resource.usage,
                                           resource.apply_scene_mip_bias};
            if (res_cache != nullptr) {
                u32 cached_spec = 0;
                if (res_cache->LookupSamplerSpec(cache_key, res_epoch, cached_spec)) {
                    const u32 spec = use_expected_spec ? resource.expected_spec_key : cached_spec;
                    hash = WitnessMix(hash, u64(spec) | (u64(resource.sampler_edits) << 32));
                    continue;
                }
            }
            const BbResources::ReadyValues::SamplerLookup lookup =
                BbResources::ReadyValues::LookupSampler(raw4, resource.usage,
                                                        resource.sampler_edits,
                                                        resource.apply_scene_mip_bias);
            if (!lookup.value.matched) {
                return false;
            }
            if (res_cache != nullptr && resource.sampler_edits == 0 && lookup.memo_valid &&
                (lookup.value.memo.status ==
                     BbResources::ReadyValues::ValueStatus::PublishedEligible ||
                 lookup.value.memo.status == BbResources::ReadyValues::ValueStatus::Pending)) {
                cache_key.spec_key = lookup.value.spec_key;
                res_cache->StoreSampler(cache_key, res_epoch, lookup.value.memo.required_seq);
            }
            const u32 spec = use_expected_spec ? resource.expected_spec_key : lookup.value.spec_key;
            hash = WitnessMix(hash, u64(spec) | (u64(resource.sampler_edits) << 32));
        }
    }
    return true;
}

bool ComputeDrawWitness(u64 fetch_spec_hash, std::span<const WitnessAttribute> fetch_attrs,
                        const ProgramWitness& vs_witness, const ProgramWitness* ps_witness,
                        const ProgramWitness* hs_witness, const ProgramWitness* ds_witness,
                        const ProgramWitness* gs_witness, std::span<const u32> vs_ud,
                        std::span<const u32> ps_ud, std::span<const u32> hs_ud,
                        std::span<const u32> ds_ud, std::span<const u32> gs_ud,
                        ResCache* res_cache, u64& out, bool use_expected_spec = false) noexcept {
    u64 hash = WitnessMix(0x5749544E45535331ull, fetch_spec_hash); // "WITNESS1"
    for (const WitnessAttribute& attr : fetch_attrs) {
        u32 word3 = 0;
        if (!WitnessFetchWord3(attr, vs_ud, word3)) {
            return false;
        }
        hash = WitnessMix(hash, word3);
    }
    const auto hash_stage = [&](const ProgramWitness* witness, std::span<const u32> ud) -> bool {
        if (witness == nullptr) {
            return true;
        }
        for (const WitnessBuffer& buffer : witness->formatted_buffers) {
            u32 word3 = 0;
            if (!WitnessBufferWord3(buffer, ud, word3)) {
                return false;
            }
            hash = WitnessMix(hash, word3);
        }
        return true;
    };
    if (!hash_stage(&vs_witness, vs_ud) || !hash_stage(ps_witness, ps_ud) ||
        !hash_stage(hs_witness, hs_ud) || !hash_stage(ds_witness, ds_ud) ||
        !hash_stage(gs_witness, gs_ud)) {
        return false;
    }
    if (WitnessKeyEnabled()) {
        const auto res_stage = [&](const ProgramWitness* witness,
                                   std::span<const u32> ud) -> bool {
            if (witness == nullptr) {
                return true;
            }
            return ComputeStageResourceWitness(*witness, ud, res_cache, use_expected_spec, hash);
        };
        if (!res_stage(&vs_witness, vs_ud) || !res_stage(ps_witness, ps_ud) ||
            !res_stage(hs_witness, hs_ud) || !res_stage(ds_witness, ds_ud) ||
            !res_stage(gs_witness, gs_ud)) {
            return false;
        }
    }
    out = hash;
    return true;
}

/// The witness of one draw against its entry: the fetch shader's static layout plus every
/// format-bearing V# word 3, in the entry's publication order.
bool DrawWitness(const PublishedPipeline& entry, const ProgramWitness& vs_witness,
                 const ProgramWitness* ps_witness, const ProgramWitness* hs_witness,
                 const ProgramWitness* ds_witness, const ProgramWitness* gs_witness,
                 std::span<const u32> vs_ud, std::span<const u32> ps_ud,
                 std::span<const u32> hs_ud, std::span<const u32> ds_ud,
                 std::span<const u32> gs_ud, u64& out) noexcept {
    return ComputeDrawWitness(entry.fetch_spec_hash, entry.fetch_attributes, vs_witness,
                              ps_witness, hs_witness, ds_witness, gs_witness, vs_ud, ps_ud, hs_ud,
                              ds_ud, gs_ud, nullptr, out);
}

bool DrawGatesAllow(const PublishedPipeline& entry, std::span<const u32> vs_ud,
                    std::span<const u32> ps_ud, std::span<const u32> hs_ud,
                    std::span<const u32> ds_ud, std::span<const u32> gs_ud,
                    bool* out_ce = nullptr) noexcept;
bool GateFilterEnabled() noexcept;

enum class WitnessCheck : u8 {
    Match,
    Mismatch,
    Unresolved, ///< a plan is not published yet or a V# cannot be read
};

/// Resolves one plan T#/S# from the draw's own user data (the binder's read).
bool WitnessResourceWords(const WitnessResource& resource, std::span<const u32> ud,
                          std::array<u32, 8>& dwords) noexcept {
    ShaderV2::DescriptorBinding binding{};
    binding.kind = ShaderV2::DescriptorKind(resource.kind);
    binding.dwords = resource.dwords;
    binding.usage = resource.usage;
    binding.sampler_edits = resource.sampler_edits;
    binding.table_mask = resource.table_mask;
    binding.source = resource.source;
    binding.table_offset = resource.table_offset;
    binding.immediate = resource.immediate;
    return V2BindTables::Resolve(binding, ud, dwords);
}

/// The module's compile-time specialization must name this draw's T#/S# before its secondary can
/// be recorded: otherwise the bound resource is read by code baked for another dimension/format/
/// sample class, and the Ready prep lookup would miss its table entry (NoIndex: null descriptors).
/// A null T# is skipped like the admission scan skips it; a null S# is compared like any other.
ResCache::Epoch CaptureResEpoch() noexcept {
    return ResCache::Epoch{
        .table_epoch = V2Ready::CurrentEpoch(),
        .invalidation_epoch = V2Ready::InvalidationEpoch(),
        .release_epoch = Bindless::ReleaseEpoch(),
    };
}

WitnessCheck CheckOneStageResources(const ProgramWitness& witness,
                                    std::span<const u32> expected_spec_keys,
                                    std::span<const u32> ud,
                                    ResCache* res_cache = nullptr) noexcept {
    const ResCache::Epoch res_epoch = res_cache != nullptr ? CaptureResEpoch() : ResCache::Epoch{};
    for (std::size_t idx = 0; idx < witness.ready_resources.size(); ++idx) {
        const WitnessResource& resource = witness.ready_resources[idx];
        const u32 expected_spec_key =
            idx < expected_spec_keys.size() ? expected_spec_keys[idx] : resource.expected_spec_key;
        std::array<u32, 8> dwords{};
        if (!WitnessResourceWords(resource, ud, dwords)) {
            return WitnessCheck::Unresolved;
        }
        if (resource.kind == u8(ShaderV2::DescriptorKind::SampledImage)) {
            ResCache::ImageKey cache_key{};
            if (res_cache != nullptr) {
                cache_key = {dwords, expected_spec_key, resource.usage,
                             resource.bindless_kind, resource.force_degamma};
                u64 dummy_seq = 0;
                bool dummy_null = false;
                if (res_cache->LookupImage(cache_key, res_epoch, dummy_seq, dummy_null)) {
                    continue;
                }
            }
            const BbResources::ReadyValues::ImageLookup lookup = BbResources::ReadyValues::LookupImage(
                dwords, resource.usage, resource.force_degamma);
            if (!lookup.value.matched) {
                return WitnessCheck::Unresolved;
            }
            if (lookup.value.is_null) {
                if (res_cache != nullptr) {
                    res_cache->StoreImage(cache_key, res_epoch, 0, 0, 0, true);
                }
                continue;
            }
            if (lookup.value.spec_key != expected_spec_key ||
                lookup.value.bindless_kind != resource.bindless_kind) {
                return WitnessCheck::Mismatch;
            }
            if (res_cache != nullptr && lookup.memo_valid &&
                (lookup.value.memo.status == BbResources::ReadyValues::ValueStatus::PublishedEligible ||
                 lookup.value.memo.status == BbResources::ReadyValues::ValueStatus::Pending)) {
                res_cache->StoreImage(cache_key, res_epoch,
                                      lookup.value.memo.image_tag, lookup.value.memo.image_gen,
                                      lookup.value.memo.required_seq, false,
                                      lookup.value.memo.table_slot);
            }
        } else if (resource.kind == u8(ShaderV2::DescriptorKind::Sampler)) {
            const std::array<u32, 4> raw4{dwords[0], dwords[1], dwords[2], dwords[3]};
            ResCache::SamplerKey cache_key{};
            if (res_cache != nullptr) {
                cache_key = {raw4, expected_spec_key, resource.sampler_edits,
                             resource.usage, resource.apply_scene_mip_bias};
                u64 dummy_seq = 0;
                if (res_cache->LookupSampler(cache_key, res_epoch, dummy_seq)) {
                    continue;
                }
            }
            const BbResources::ReadyValues::SamplerLookup lookup =
                BbResources::ReadyValues::LookupSampler(raw4, resource.usage,
                                                        resource.sampler_edits,
                                                        resource.apply_scene_mip_bias);
            if (!lookup.value.matched) {
                return WitnessCheck::Unresolved;
            }
            if (lookup.value.spec_key != expected_spec_key) {
                return WitnessCheck::Mismatch;
            }
            if (res_cache != nullptr && resource.sampler_edits == 0 && lookup.memo_valid &&
                (lookup.value.memo.status == BbResources::ReadyValues::ValueStatus::PublishedEligible ||
                 lookup.value.memo.status == BbResources::ReadyValues::ValueStatus::Pending)) {
                res_cache->StoreSampler(cache_key, res_epoch,
                                        lookup.value.memo.required_seq,
                                        lookup.value.memo.table_slot);
            }
        }
    }
    return WitnessCheck::Match;
}

bool CheckSceneMipBias(const PublishedPipeline& entry, bool scene_mip_bias_active) noexcept {
    // RecordAllowed's scene-mip-bias rule: a G-buffer Ready draw may only run when the module
    // baked the bias the upscaler is using now (the bias changes the sampled level, so a module
    // compiled for another state reads the wrong mip).
    if (entry.pipeline != nullptr && entry.pipeline->UsesReadyImages() &&
        std::popcount(entry.pipeline->GetGraphicsKey().mrt_mask & 0xffu) >= 5) {
        const bool mismatch =
            scene_mip_bias_active
                ? (!ShaderV2::ReadyMipBiasWanted() ||
                   !entry.pipeline->UsesReadySceneMipBias() ||
                   entry.pipeline->StageHasReadyResources(u32(Shader::SwStage::Vertex)))
                : entry.pipeline->UsesReadySceneMipBias();
        if (mismatch) {
            return false;
        }
    }
    return true;
}

WitnessCheck CheckReadyResources(const PublishedPipeline& entry,
                                 const ProgramWitness& vs_witness,
                                 const ProgramWitness* ps_witness,
                                 const ProgramWitness* hs_witness,
                                 const ProgramWitness* ds_witness,
                                 const ProgramWitness* gs_witness,
                                 std::span<const u32> vs_ud,
                                 std::span<const u32> ps_ud,
                                 std::span<const u32> hs_ud,
                                 std::span<const u32> ds_ud,
                                 std::span<const u32> gs_ud,
                                 bool scene_mip_bias_active,
                                 ResCache* res_cache = nullptr) noexcept {
    const auto check_stage = [&](const ProgramWitness* witness,
                                 std::span<const u32> expected_spec_keys,
                                 std::span<const u32> ud) -> WitnessCheck {
        if (witness == nullptr) {
            return WitnessCheck::Match;
        }
        return CheckOneStageResources(*witness, expected_spec_keys, ud, res_cache);
    };
    if (const WitnessCheck vs = check_stage(&vs_witness, entry.vs_ready_spec_keys, vs_ud);
        vs != WitnessCheck::Match) {
        return vs;
    }
    if (const WitnessCheck ps = check_stage(ps_witness, entry.ps_ready_spec_keys, ps_ud);
        ps != WitnessCheck::Match) {
        return ps;
    }
    if (const WitnessCheck hs = check_stage(hs_witness, {}, hs_ud); hs != WitnessCheck::Match) {
        return hs;
    }
    if (const WitnessCheck ds = check_stage(ds_witness, {}, ds_ud); ds != WitnessCheck::Match) {
        return ds;
    }
    if (const WitnessCheck gs = check_stage(gs_witness, {}, gs_ud); gs != WitnessCheck::Match) {
        return gs;
    }
    return CheckSceneMipBias(entry, scene_mip_bias_active) ? WitnessCheck::Match
                                                           : WitnessCheck::Mismatch;
}

/// Register the chosen draw's own T#/S# and return the sequence the GPU thread must publish
/// before the secondary runs. The by-value memo answers most draws without the table lock; a miss
/// reads.
WitnessCheck RegisterOneStageResources(const ProgramWitness& witness,
                                       std::span<const u32> expected_spec_keys,
                                       std::span<const u32> ud,
                                       u64& required_seq, u32& images, u32& samplers,
                                       u64& res_key_hash,
                                       ResCache* res_cache = nullptr,
                                       DrawResTags* out_tags = nullptr,
                                       HostRowIndices* host_indices = nullptr,
                                       u32 image_base = 0,
                                       u32 aux_slot = ~0u) noexcept {
    const auto set_host_slot = [host_indices, image_base, aux_slot](bool is_sampler, u32 ordinal,
                                                                     u16 val) noexcept {
        if (host_indices == nullptr) {
            return;
        }
        if (aux_slot < Shader::AbiV2::ReadyAuxStageCount) {
            const u32 limit = is_sampler ? Shader::AbiV2::ReadyAuxStageSamplers
                                         : Shader::AbiV2::ReadyAuxStageImages;
            if (ordinal < limit) {
                if (is_sampler) {
                    host_indices->aux_samplers[aux_slot][ordinal] = val;
                } else {
                    host_indices->aux_images[aux_slot][ordinal] = val;
                }
            } else {
                host_indices->ordinal_overflow = true;
            }
            return;
        }
        if (ordinal < 8u && image_base + ordinal < 16u) {
            if (is_sampler) {
                host_indices->samplers[image_base + ordinal] = val;
            } else {
                host_indices->images[image_base + ordinal] = val;
            }
        } else {
            host_indices->ordinal_overflow = true;
        }
    };
    if (host_indices != nullptr && witness.has_storage_image) {
        host_indices->has_storage_image = true;
    }
    const ResCache::Epoch res_epoch = res_cache != nullptr ? CaptureResEpoch() : ResCache::Epoch{};
    for (std::size_t idx = 0; idx < witness.ready_resources.size(); ++idx) {
        const WitnessResource& resource = witness.ready_resources[idx];
        const u32 expected_spec_key =
            idx < expected_spec_keys.size() ? expected_spec_keys[idx] : resource.expected_spec_key;
        std::array<u32, 8> dwords{};
        if (!WitnessResourceWords(resource, ud, dwords)) {
            return WitnessCheck::Unresolved;
        }
        if (resource.kind == u8(ShaderV2::DescriptorKind::SampledImage)) {
            ResCache::ImageKey cache_key{};
            if (res_cache != nullptr) {
                cache_key = {dwords, expected_spec_key, resource.usage,
                             resource.bindless_kind, resource.force_degamma};
                u64 cached_seq = 0;
                bool cached_null = false;
                u32 cached_tag = 0;
                u64 cached_gen = 0;
                u16 cached_slot = Shader::AbiV2::ReadyNoIndex;
                if (res_cache->LookupImage(cache_key, res_epoch, cached_seq, cached_null,
                                           out_tags != nullptr ? &cached_tag : nullptr,
                                           out_tags != nullptr ? &cached_gen : nullptr,
                                           host_indices != nullptr ? &cached_slot : nullptr) &&
                    (host_indices == nullptr || cached_null ||
                     cached_slot != Shader::AbiV2::ReadyNoIndex)) {
                    if (!cached_null) {
                        if (out_tags != nullptr && cached_tag != 0) {
                            out_tags->Add(cached_tag, cached_gen);
                        }
                        required_seq = std::max(required_seq, cached_seq);
                        ++images;
                        res_key_hash = WitnessMix(res_key_hash,
                                                  u64(expected_spec_key) |
                                                      (u64(resource.bindless_kind) << 32));
                    }
                    if (host_indices != nullptr) {
                        if (!cached_null && cached_slot == Shader::AbiV2::ReadyNoIndex) {
                            host_indices->has_pending = true;
                        }
                        set_host_slot(false, resource.ordinal,
                                      cached_null ? Shader::AbiV2::ReadyNoIndex : cached_slot);
                    }
                    continue;
                }
            }
            const BbResources::ReadyValues::ImageLookup lookup = BbResources::ReadyValues::LookupImage(
                dwords, resource.usage, resource.force_degamma);
            if (!lookup.value.matched) {
                return WitnessCheck::Unresolved;
            }
            if (lookup.value.is_null) {
                if (res_cache != nullptr) {
                    res_cache->StoreImage(cache_key, res_epoch, 0, 0, 0, true,
                                          Shader::AbiV2::ReadyNoIndex);
                }
                if (host_indices != nullptr) {
                    set_host_slot(false, resource.ordinal, Shader::AbiV2::ReadyNoIndex);
                }
                continue;
            }
            const u32 spec_key = lookup.value.spec_key;
            if (spec_key != expected_spec_key ||
                lookup.value.bindless_kind != resource.bindless_kind) {
                return WitnessCheck::Mismatch;
            }
            if (lookup.memo_valid &&
                lookup.value.memo.status != BbResources::ReadyValues::ValueStatus::Pending &&
                (host_indices == nullptr ||
                 lookup.value.memo.table_slot != Shader::AbiV2::ReadyNoIndex)) {
                const BbResources::ReadyValues::ValueStatus status = lookup.value.memo.status;
                if (status != BbResources::ReadyValues::ValueStatus::PublishedEligible &&
                    status != BbResources::ReadyValues::ValueStatus::Pending) {
                    return WitnessCheck::Mismatch;
                }
                const u16 memo_slot = lookup.value.memo.table_slot;
                if (res_cache != nullptr) {
                    res_cache->StoreImage(cache_key, res_epoch,
                                          lookup.value.memo.image_tag, lookup.value.memo.image_gen,
                                          lookup.value.memo.required_seq, false, memo_slot);
                }
                if (host_indices != nullptr) {
                    if (memo_slot == Shader::AbiV2::ReadyNoIndex) {
                        host_indices->has_pending = true;
                    }
                    set_host_slot(false, resource.ordinal, memo_slot);
                }
                if (out_tags != nullptr && lookup.value.memo.image_tag != 0) {
                    out_tags->Add(lookup.value.memo.image_tag, lookup.value.memo.image_gen);
                }
                required_seq = std::max(required_seq, lookup.value.memo.required_seq);
                ++images;
                res_key_hash = WitnessMix(res_key_hash, u64(spec_key) |
                                                          (u64(lookup.value.bindless_kind) << 32));
                continue;
            }
            const BbResources::ReadyValues::ValueEpoch epoch =
                BbResources::ReadyValues::CaptureMemoEpoch();
            const V2Ready::ReadyRegisterResult result =
                V2Ready::PreRegisterImageSlot(dwords, spec_key);
            if (result.status != V2Ready::RegStatus::Pending &&
                result.table_slot != Shader::AbiV2::ReadyNoIndex) {
                BbResources::ReadyValues::MemoFill fill;
                fill.status = result.status == V2Ready::RegStatus::PublishedEligible
                                  ? BbResources::ReadyValues::ValueStatus::PublishedEligible
                              : result.status == V2Ready::RegStatus::ContextUnavailable
                                  ? BbResources::ReadyValues::ValueStatus::ContextUnavailable
                                  : BbResources::ReadyValues::ValueStatus::Missing;
                fill.table_slot = result.table_slot;
                fill.required_seq = result.required_seq;
                fill.image_tag = result.image_tag;
                fill.image_gen = result.image_gen;
                fill.epoch = epoch;
                (void)BbResources::ReadyValues::NoteImageMemo(dwords, resource.usage,
                                                              resource.force_degamma, fill);
            }
            if (result.status != V2Ready::RegStatus::PublishedEligible &&
                result.status != V2Ready::RegStatus::Pending) {
                return WitnessCheck::Mismatch;
            }
            if (res_cache != nullptr) {
                res_cache->StoreImage(cache_key, res_epoch, result.image_tag, result.image_gen,
                                      result.required_seq, false, result.table_slot);
            }
            if (host_indices != nullptr) {
                if (result.table_slot == Shader::AbiV2::ReadyNoIndex) {
                    host_indices->has_pending = true;
                }
                set_host_slot(false, resource.ordinal, result.table_slot);
            }
            if (out_tags != nullptr && result.image_tag != 0) {
                out_tags->Add(result.image_tag, result.image_gen);
            }
            required_seq = std::max(required_seq, result.required_seq);
            ++images;
            res_key_hash = WitnessMix(res_key_hash, u64(spec_key) |
                                                      (u64(lookup.value.bindless_kind) << 32));
        } else if (resource.kind == u8(ShaderV2::DescriptorKind::Sampler)) {
            const std::array<u32, 4> raw4{dwords[0], dwords[1], dwords[2], dwords[3]};
            ResCache::SamplerKey cache_key{};
            if (res_cache != nullptr) {
                cache_key = {raw4, expected_spec_key, resource.sampler_edits,
                             resource.usage, resource.apply_scene_mip_bias};
                u64 cached_seq = 0;
                u16 cached_slot = Shader::AbiV2::ReadyNoIndex;
                if (res_cache->LookupSampler(cache_key, res_epoch, cached_seq,
                                             host_indices != nullptr ? &cached_slot : nullptr) &&
                    (host_indices == nullptr || cached_slot != Shader::AbiV2::ReadyNoIndex)) {
                    required_seq = std::max(required_seq, cached_seq);
                    ++samplers;
                    res_key_hash = WitnessMix(res_key_hash,
                                              u64(expected_spec_key) |
                                                  (u64(resource.sampler_edits) << 32));
                    if (host_indices != nullptr) {
                        if (cached_slot == Shader::AbiV2::ReadyNoIndex) {
                            host_indices->has_pending = true;
                        }
                        set_host_slot(true, resource.ordinal, cached_slot);
                    }
                    continue;
                }
            }
            const BbResources::ReadyValues::SamplerLookup lookup =
                BbResources::ReadyValues::LookupSampler(raw4, resource.usage,
                                                        resource.sampler_edits,
                                                        resource.apply_scene_mip_bias);
            if (!lookup.value.matched) {
                return WitnessCheck::Unresolved;
            }
            const u32 spec_key = lookup.value.spec_key;
            if (spec_key != expected_spec_key) {
                return WitnessCheck::Mismatch;
            }
            u64 sampler_req_seq = 0;
            u16 sampler_slot = Shader::AbiV2::ReadyNoIndex;
            bool sampler_published = false;
            if (lookup.memo_valid &&
                lookup.value.memo.status != BbResources::ReadyValues::ValueStatus::Pending &&
                (host_indices == nullptr ||
                 lookup.value.memo.table_slot != Shader::AbiV2::ReadyNoIndex)) {
                const BbResources::ReadyValues::ValueStatus status = lookup.value.memo.status;
                if (status != BbResources::ReadyValues::ValueStatus::PublishedEligible &&
                    status != BbResources::ReadyValues::ValueStatus::Pending) {
                    return WitnessCheck::Mismatch;
                }
                sampler_req_seq = lookup.value.memo.required_seq;
                sampler_slot = lookup.value.memo.table_slot;
                sampler_published = sampler_slot != Shader::AbiV2::ReadyNoIndex;
            } else {
                const BbResources::ReadyValues::ValueEpoch epoch =
                    BbResources::ReadyValues::CaptureMemoEpoch();
                const V2Ready::ReadyRegisterResult result =
                    V2Ready::PreRegisterSamplerSlot(raw4, spec_key);
                if (result.status != V2Ready::RegStatus::Pending &&
                    result.table_slot != Shader::AbiV2::ReadyNoIndex) {
                    BbResources::ReadyValues::MemoFill fill;
                    fill.status = result.status == V2Ready::RegStatus::PublishedEligible
                                      ? BbResources::ReadyValues::ValueStatus::PublishedEligible
                                  : result.status == V2Ready::RegStatus::ContextUnavailable
                                      ? BbResources::ReadyValues::ValueStatus::ContextUnavailable
                                      : BbResources::ReadyValues::ValueStatus::Missing;
                    fill.table_slot = result.table_slot;
                    fill.required_seq = result.required_seq;
                    fill.epoch = epoch;
                    (void)BbResources::ReadyValues::NoteSamplerMemo(
                        raw4, resource.usage, resource.sampler_edits, fill,
                        resource.apply_scene_mip_bias);
                }
                if (result.status != V2Ready::RegStatus::PublishedEligible &&
                    result.status != V2Ready::RegStatus::Pending) {
                    return WitnessCheck::Mismatch;
                }
                sampler_req_seq = result.required_seq;
                sampler_slot = result.table_slot;
                sampler_published = sampler_slot != Shader::AbiV2::ReadyNoIndex;
            }
            // The module's S# chain may bake the edit masks into the sharp it looks up; the
            // ordinary admission registers that edited sharp as well (bbport_gnm_ready.cpp).
            // Without it the prep lookup misses by the edited dword 0 and the module reads
            // NoIndex (a default sampler: wrong wrap/clamp, the HUD's clamp-last-texel cases).
            if (resource.sampler_edits != 0) {
                const u32 edited0 =
                    GcnV2::Plan::ApplySamplerEdits(raw4[0], resource.sampler_edits);
                if (edited0 != raw4[0]) {
                    const std::array<u32, 4> edited4{edited0, raw4[1], raw4[2], raw4[3]};
                    const V2Ready::ReadyRegisterResult edit_result =
                        V2Ready::PreRegisterSamplerSlot(edited4, spec_key);
                    if (edit_result.status != V2Ready::RegStatus::PublishedEligible &&
                        edit_result.status != V2Ready::RegStatus::Pending) {
                        return WitnessCheck::Mismatch;
                    }
                    sampler_req_seq = std::max(sampler_req_seq, edit_result.required_seq);
                }
            }
            required_seq = std::max(required_seq, sampler_req_seq);
            if (res_cache != nullptr) {
                res_cache->StoreSampler(cache_key, res_epoch, sampler_req_seq,
                                        sampler_published ? sampler_slot
                                                          : Shader::AbiV2::ReadyNoIndex);
            }
            if (host_indices != nullptr) {
                if (!sampler_published) {
                    host_indices->has_pending = true;
                }
                set_host_slot(true, resource.ordinal, sampler_slot);
            }
            ++samplers;
            res_key_hash = WitnessMix(res_key_hash, u64(spec_key) |
                                                      (u64(resource.sampler_edits) << 32));
        }
    }
    return WitnessCheck::Match;
}

WitnessCheck RegisterDrawReadyResources(const PublishedPipeline& entry,
                                        std::span<const u32> vs_ud,
                                        std::span<const u32> ps_ud,
                                        std::span<const u32> hs_ud,
                                        std::span<const u32> ds_ud,
                                        std::span<const u32> gs_ud,
                                        u64& required_seq, VerifyDraw* detail,
                                        ResCache* res_cache = nullptr,
                                        DrawResTags* out_tags = nullptr,
                                        HostRowIndices* host_indices = nullptr) noexcept {
    if (!WitnessEnabled() || entry.pipeline == nullptr) {
        if (host_indices != nullptr && !WitnessEnabled()) {
            host_indices->has_pending = true;
        }
        return WitnessCheck::Match;
    }
    const auto find_stage_witness = [](u64 pgm_addr, const ProgramWitness*& out) -> bool {
        if (pgm_addr == 0) {
            out = nullptr;
            return true;
        }
        out = FindProgramWitness(pgm_addr);
        return out != nullptr && out->valid;
    };
    const ProgramWitness* vs_witness = nullptr;
    const ProgramWitness* ps_witness = nullptr;
    const ProgramWitness* hs_witness = nullptr;
    const ProgramWitness* ds_witness = nullptr;
    const ProgramWitness* gs_witness = nullptr;
    if (!find_stage_witness(entry.vs_pgm_addr, vs_witness) || vs_witness == nullptr ||
        !find_stage_witness(entry.ps_pgm_addr, ps_witness) ||
        !find_stage_witness(entry.hs_pgm_addr, hs_witness) ||
        !find_stage_witness(entry.ds_pgm_addr, ds_witness) ||
        !find_stage_witness(entry.gs_pgm_addr, gs_witness)) {
        return WitnessCheck::Unresolved;
    }
    u32 images = 0;
    u32 samplers = 0;
    u64 res_key_hash = 0xcbf29ce484222325ull;
    const auto reg_stage = [&](const ProgramWitness* witness,
                               std::span<const u32> expected_spec_keys,
                               std::span<const u32> ud,
                               HostRowIndices* stage_host_indices,
                               u32 stage_image_base,
                               u32 aux_slot = ~0u) -> WitnessCheck {
        if (witness == nullptr) {
            return WitnessCheck::Match;
        }
        return RegisterOneStageResources(*witness, expected_spec_keys, ud, required_seq, images,
                                         samplers, res_key_hash, res_cache, out_tags,
                                         stage_host_indices, stage_image_base, aux_slot);
    };
    if (const WitnessCheck vs =
            reg_stage(vs_witness, entry.vs_ready_spec_keys, vs_ud, host_indices, 8u);
        vs != WitnessCheck::Match) {
        return vs;
    }
    if (const WitnessCheck ps =
            reg_stage(ps_witness, entry.ps_ready_spec_keys, ps_ud, host_indices, 0u);
        ps != WitnessCheck::Match) {
        return ps;
    }
    HostRowIndices* const aux_host_indices =
        (host_indices != nullptr && HostPrepMultiEnabled()) ? host_indices : nullptr;
    if (const WitnessCheck hs =
            reg_stage(hs_witness, {}, hs_ud, aux_host_indices, 0u, Shader::AbiV2::ReadyAuxSlotHull);
        hs != WitnessCheck::Match) {
        return hs;
    }
    if (const WitnessCheck ds = reg_stage(ds_witness, {}, ds_ud, aux_host_indices, 0u,
                                          Shader::AbiV2::ReadyAuxSlotDomain);
        ds != WitnessCheck::Match) {
        return ds;
    }
    if (const WitnessCheck gs = reg_stage(gs_witness, {}, gs_ud, aux_host_indices, 0u,
                                          Shader::AbiV2::ReadyAuxSlotGeometry);
        gs != WitnessCheck::Match) {
        return gs;
    }
    if (detail != nullptr) {
        detail->images = images;
        detail->samplers = samplers;
        detail->res_key_hash = res_key_hash;
    }
    return WitnessCheck::Match;
}

/// Computes a 64-bit hash of all material/format descriptors read by WitnessCheck and
/// RegisterDrawReadyResources (fetch V# word3, formatted buffer V# word3, and Ready T#/S# dwords)
/// using pre-resolved witness pointers, ignoring per-object CB/VB pointers in user data.
bool ComputeMaterialDescriptorHash(const FetchWitness* fetch_witness,
                                   const ProgramWitness* vs_witness,
                                   const ProgramWitness* ps_witness,
                                   const ProgramWitness* hs_witness,
                                   const ProgramWitness* ds_witness,
                                   const ProgramWitness* gs_witness,
                                   std::span<const u32> vs_ud,
                                   std::span<const u32> ps_ud,
                                   std::span<const u32> hs_ud,
                                   std::span<const u32> ds_ud,
                                   std::span<const u32> gs_ud,
                                   u64& out_hash) noexcept {
    u64 h = 0x4D4154455249414Cull; // "MATERIAL"
    if (fetch_witness != nullptr) {
        for (const WitnessAttribute& attr : fetch_witness->attributes) {
            u32 word3 = 0;
            if (!WitnessFetchWord3(attr, vs_ud, word3)) {
                return false;
            }
            h = WitnessMix(h, word3);
        }
    }
    const auto hash_stage = [&](const ProgramWitness* witness, std::span<const u32> ud) -> bool {
        if (witness == nullptr) {
            return true;
        }
        for (const WitnessBuffer& buffer : witness->formatted_buffers) {
            u32 word3 = 0;
            if (!WitnessBufferWord3(buffer, ud, word3)) {
                return false;
            }
            h = WitnessMix(h, word3);
        }
        for (const WitnessResource& resource : witness->ready_resources) {
            std::array<u32, 8> dwords{};
            if (!WitnessResourceWords(resource, ud, dwords)) {
                return false;
            }
            const u32 n = resource.kind == u8(ShaderV2::DescriptorKind::Sampler) ? 4u : 8u;
            for (u32 i = 0; i < n; ++i) {
                h = WitnessMix(h, dwords[i]);
            }
        }
        return true;
    };
    if (!hash_stage(vs_witness, vs_ud) || !hash_stage(ps_witness, ps_ud) ||
        !hash_stage(hs_witness, hs_ud) || !hash_stage(ds_witness, ds_ud) ||
        !hash_stage(gs_witness, gs_ud)) {
        return false;
    }
    out_hash = h;
    return true;
}

/// Whether the draw's live formats and T#/S# specializations select `entry`. With the switch off
/// every entry matches (the old behaviour; the entry still carries its witness for a later run).
WitnessCheck CheckDrawWitness(const PublishedPipeline& entry, std::span<const u32> vs_ud,
                              std::span<const u32> ps_ud, std::span<const u32> hs_ud,
                              std::span<const u32> ds_ud, std::span<const u32> gs_ud,
                              bool scene_mip_bias_active,
                              ResCache* res_cache = nullptr) noexcept {
    // The gate diagnostic is independent of the witness switch; DrawGatesAllow is one cached
    // flag check when BB_GAME_VK_DIRECT_GATE_CHECK is off.
    if (!DrawGatesAllow(entry, vs_ud, ps_ud, hs_ud, ds_ud, gs_ud) && GateFilterEnabled()) {
        return WitnessCheck::Mismatch;
    }
    if (!WitnessEnabled()) {
        return WitnessCheck::Match;
    }
    if (!entry.witness_valid) {
        return WitnessCheck::Mismatch;
    }
    const auto find_stage_witness = [](u64 pgm_addr, const ProgramWitness*& out) -> bool {
        if (pgm_addr == 0) {
            out = nullptr;
            return true;
        }
        out = FindProgramWitness(pgm_addr);
        return out != nullptr && out->valid;
    };
    const ProgramWitness* vs_witness = nullptr;
    const ProgramWitness* ps_witness = nullptr;
    const ProgramWitness* hs_witness = nullptr;
    const ProgramWitness* ds_witness = nullptr;
    const ProgramWitness* gs_witness = nullptr;
    if (!find_stage_witness(entry.vs_pgm_addr, vs_witness) || vs_witness == nullptr ||
        !find_stage_witness(entry.ps_pgm_addr, ps_witness) ||
        !find_stage_witness(entry.hs_pgm_addr, hs_witness) ||
        !find_stage_witness(entry.ds_pgm_addr, ds_witness) ||
        !find_stage_witness(entry.gs_pgm_addr, gs_witness)) {
        return WitnessCheck::Unresolved;
    }
    u64 witness = 0;
    if (!DrawWitness(entry, *vs_witness, ps_witness, hs_witness, ds_witness, gs_witness,
                     vs_ud, ps_ud, hs_ud, ds_ud, gs_ud, witness)) {
        return WitnessCheck::Unresolved;
    }
    if (witness != entry.witness) {
        return WitnessCheck::Mismatch;
    }
    return CheckReadyResources(entry, *vs_witness, ps_witness, hs_witness, ds_witness, gs_witness,
                               vs_ud, ps_ud, hs_ud, ds_ud, gs_ud, scene_mip_bias_active,
                               res_cache);
}

WitnessCheck TryComputeDrawWitness(u64 vs_pgm_addr, u64 ps_pgm_addr, u64 hs_pgm_addr,
                                   u64 ds_pgm_addr, u64 gs_pgm_addr, u64 fetch_addr,
                                   std::span<const u32> vs_ud, std::span<const u32> ps_ud,
                                   std::span<const u32> hs_ud, std::span<const u32> ds_ud,
                                   std::span<const u32> gs_ud, ResCache* res_cache,
                                   u64& out_witness) noexcept {
    const auto find_stage = [](u64 pgm_addr, const ProgramWitness*& out) -> bool {
        if (pgm_addr == 0) {
            out = nullptr;
            return true;
        }
        out = FindProgramWitness(pgm_addr);
        return out != nullptr && out->valid;
    };
    const ProgramWitness* vs_witness = nullptr;
    const ProgramWitness* ps_witness = nullptr;
    const ProgramWitness* hs_witness = nullptr;
    const ProgramWitness* ds_witness = nullptr;
    const ProgramWitness* gs_witness = nullptr;
    if (!find_stage(vs_pgm_addr, vs_witness) || vs_witness == nullptr ||
        !find_stage(ps_pgm_addr, ps_witness) || !find_stage(hs_pgm_addr, hs_witness) ||
        !find_stage(ds_pgm_addr, ds_witness) || !find_stage(gs_pgm_addr, gs_witness)) {
        return WitnessCheck::Unresolved;
    }
    // NotePublishPipeline hashes FetchWitnessSpec(nullptr) into entry->witness when a pipeline
    // has no fetch shader; match that seed when fetch_addr == 0 under WITNESS_EXT.
    u64 fetch_spec_hash = WitnessExtEnabledImpl() ? FetchWitnessSpec(nullptr) : 0;
    std::span<const WitnessAttribute> fetch_attrs{};
    if (fetch_addr != 0) {
        const FetchWitness* const fetch_witness = FindFetchWitness(fetch_addr);
        if (fetch_witness == nullptr || !fetch_witness->valid) {
            return WitnessCheck::Unresolved;
        }
        fetch_spec_hash = fetch_witness->fetch_spec_hash;
        fetch_attrs = fetch_witness->attributes;
    }
    if (!ComputeDrawWitness(fetch_spec_hash, fetch_attrs, *vs_witness, ps_witness, hs_witness,
                            ds_witness, gs_witness, vs_ud, ps_ud, hs_ud, ds_ud, gs_ud, res_cache,
                            out_witness)) {
        return WitnessCheck::Unresolved;
    }
    return WitnessCheck::Match;
}

/// BB_GAME_VK_DIRECT_GATE_CHECK (off): the per-draw Ready gates (V2Ready::PipelineAllowed) are
/// asked by the old path before it draws a Ready pipeline; D1 records from the publication's
/// static state and never asks them. Count the draws the gates would refuse: a stage root or V#
/// in CE RAM, or a range the page table cannot back. BB_GAME_VK_DIRECT_GATE_FILTER sends such a
/// draw to the old path instead of recording it and implies the gate evaluation GATE_CHECK=1
/// asks for. It stays off by default: on the 2026-11-23 Deck D1 scene the gate refused 112k of
/// 183k draws (101.8k more than without the filter) and coverage fell 64.1 % -> 7.9 %, because
/// the admission gate refuses most catalog entries the old path still draws through its non-Ready
/// twins.
bool GateCheckEnabled() noexcept {
    static const bool enabled = bb_env_on("BB_GAME_VK_DIRECT_GATE_CHECK");
    return enabled;
}

bool GateFilterEnabled() noexcept {
    static const bool enabled = bb_env_on("BB_GAME_VK_DIRECT_GATE_FILTER");
    return enabled;
}

bool DrawGatesAllow(const PublishedPipeline& entry, std::span<const u32> vs_ud,
                    std::span<const u32> ps_ud, std::span<const u32> hs_ud,
                    std::span<const u32> ds_ud, std::span<const u32> gs_ud,
                    bool* out_ce) noexcept {
    // One cached flag check when neither the diagnostic nor the filter is on.
    if (!(GateCheckEnabled() || GateFilterEnabled()) || entry.pipeline == nullptr) {
        return true;
    }
    const Pipeline& pipeline = *entry.pipeline;
    bool allowed = true;
    for (const Shader::Info* const stage : pipeline.GetStages()) {
        if (stage == nullptr) {
            continue;
        }
        const u32 st = u32(stage->sw_stage);
        std::span<const u32> ud;
        switch (stage->sw_stage) {
        case Shader::SwStage::Vertex: ud = vs_ud; break;
        case Shader::SwStage::Fragment: ud = ps_ud; break;
        case Shader::SwStage::TessellationControl: ud = hs_ud; break;
        case Shader::SwStage::TessellationEval: ud = ds_ud; break;
        case Shader::SwStage::Geometry: ud = gs_ud; break;
        default: ud = ps_ud; break;
        }
        if (V2Ready::IsProgramUnready(stage->pgm_hash)) {
            g_count.gate_unready.fetch_add(1, std::memory_order_relaxed);
            allowed = false;
            continue;
        }
        const auto& summary = pipeline.GetV2StageSummary(st);
        const bool ce_touches =
            V2Ready::NonReadyAdmitWanted()
                ? V2Ready::StageTouchesCe(pipeline.ReadyCpuRootMask(st), ud,
                                          pipeline.ReadyRootBytes(st))
                : (V2Ready::StageTouchesCe(u16(summary.pending_read_mask), ud,
                                           summary.pending_read_bytes) ||
                   V2Ready::StageTouchesCe(pipeline.ReadyRootMask(st), ud,
                                           pipeline.ReadyRootBytes(st)));
        if (ce_touches) {
            g_count.gate_ce.fetch_add(1, std::memory_order_relaxed);
            if (out_ce != nullptr) {
                *out_ce = true;
            }
            allowed = false;
            continue;
        }
        if (!V2Ready::StageRootsBacked(u16(summary.pending_read_mask), ud,
                                       summary.pending_read_bytes) ||
            !V2Ready::StageRootsBacked(pipeline.ReadyRootMask(st), ud,
                                       pipeline.ReadyRootBytes(st)) ||
            !V2Ready::StageInlineBuffersBacked(pipeline.V2Descriptors(st), ud) ||
            (stage->sw_stage == Shader::SwStage::Vertex &&
             !V2VertexPull::DataBacked(pipeline, ud))) {
            g_count.gate_unbacked.fetch_add(1, std::memory_order_relaxed);
            allowed = false;
        }
        if (pipeline.StageHasReadyResources(st) &&
            !BbGnmReady::IsStageAdmitted(st, stage->pgm_hash, pipeline.ReadyStageState(st))) {
            // The ordinary path's last per-draw gate: the Ready pipeline's stage state was not
            // admitted for this draw's resources, so GateReadySelection hands it the non-Ready
            // twin. D1's catalog entry was published for the admitted one.
            g_count.gate_admit.fetch_add(1, std::memory_order_relaxed);
            allowed = false;
        }
    }
    return allowed;
}

namespace {
constexpr std::size_t kZeroAbFateSlots = 131072; // 1 MiB, allocated only under REPORT=1
constexpr u64 kZeroAbFateAddrMask = (u64{1} << 56) - 1;
std::once_flag g_zero_ab_fate_once;
std::unique_ptr<std::atomic<u64>[]> g_zero_ab_fate;

std::atomic<u64>* ZeroAbFateTable() noexcept {
    std::call_once(g_zero_ab_fate_once, [] {
        g_zero_ab_fate = std::make_unique<std::atomic<u64>[]>(kZeroAbFateSlots);
    });
    return g_zero_ab_fate.get();
}

std::size_t ZeroAbFateSlot(u64 addr) noexcept {
    const u64 h = (addr >> 2) ^ (addr >> 19);
    return std::size_t(h) & (kZeroAbFateSlots - 1);
}

void NoteDrawFate(u64 addr, ZeroAbInlineReason reason) noexcept {
    if (addr == 0) {
        return;
    }
    const u64 packed = (addr & kZeroAbFateAddrMask) | (u64(reason) << 56);
    ZeroAbFateTable()[ZeroAbFateSlot(addr)].store(packed, std::memory_order_release);
}
} // namespace

bool RecordDrawCore(GameThreadCtx& ctx, BbCp::Op op, u32 body_words, u64 packet_addr,
                    u32 index_offset) noexcept {
    const auto reject_fate = [packet_addr](ZeroAbInlineReason reason) {
        if (ReportEnabled()) {
            NoteDrawFate(packet_addr, reason);
        }
        return false;
    };
    const RecordProfScope bine_prof{ctx, RecordProf::RecordDraw};
    DcbStream& stream = ctx.streams.Active();
    const bool indexed = IsIndexedDraw(op);

    PassEnv env{};
    bool env_ok = false;
    {
        const RecordProfScope bine_env{ctx, RecordProf::ReadPassEnv};
        env_ok = ReadPassEnv(env);
    }
    if (!env_ok) {
        g_count.spans_rejected_env.fetch_add(1, std::memory_order_relaxed);
        g_count.env_no_env.fetch_add(1, std::memory_order_relaxed);
        ReportDrawReject("env", "no_env", stream, nullptr);
        return reject_fate(ZeroAbInlineReason::RecOther);
    }
    if (!env.jitter_zero) {
        g_count.spans_rejected_env.fetch_add(1, std::memory_order_relaxed);
        g_count.env_jitter.fetch_add(1, std::memory_order_relaxed);
        ReportDrawReject("env", "jitter", stream, nullptr);
        return reject_fate(ZeroAbInlineReason::RecOther);
    }
    // BB_V2_JITTER_SHADER: a scene span carries the pass's NDC jitter so the GPU thread can put
    // it into the pass's BDA buffer before the span's draws run. The value is the one the last
    // inline draw published; after a frame boundary it belongs to the previous frame's phase, and
    // writing it would shift this frame's scene by the wrong sub-pixel offset. Refuse the draw
    // and let the inline path open the pass (or publish) with the live phase instead.
    if (env.jitter_scene &&
        env.frame != BbStats::gpu_frames.load(std::memory_order_relaxed)) {
        g_count.spans_rejected_env.fetch_add(1, std::memory_order_relaxed);
        g_count.env_jitter_stale.fetch_add(1, std::memory_order_relaxed);
        ReportDrawReject("env", "jitter_stale", stream, nullptr);
        return reject_fate(ZeroAbInlineReason::RecOther);
    }
    if (!env.ready_layout || !env.bindless_set || !env.ready_set) {
        g_count.spans_rejected_env.fetch_add(1, std::memory_order_relaxed);
        g_count.env_sets.fetch_add(1, std::memory_order_relaxed);
        ReportDrawReject("env", "layout_or_sets", stream, nullptr);
        return reject_fate(ZeroAbInlineReason::RecOther);
    }
    if (!PrepArenaAvailable() || RowsBaseBda() == 0 || ctx.effective_regs == nullptr) {
        g_count.spans_rejected_state.fetch_add(1, std::memory_order_relaxed);
        ReportDrawReject("state", nullptr, stream, nullptr);
        return reject_fate(ZeroAbInlineReason::RecOther);
    }

    const StagePrograms progs = ResolveStagePrograms(stream.shadow);
    const u64 vs = progs.vertex_pgm;
    const u64 ps = progs.ps_pgm;
    const u64 hs = progs.hs_pgm;
    const u64 ds = progs.ds_pgm;
    const u64 gs = progs.gs_pgm;
    if (!progs.valid_mode || vs == 0) {
        g_count.spans_rejected_state.fetch_add(1, std::memory_order_relaxed);
        ReportDrawReject("state", "programs", stream, nullptr);
        return reject_fate(ZeroAbInlineReason::RecOther);
    }
    if (ZeroIndexEnabled() && stream.shadow.num_indices == 0 && ctx.build.open &&
        ctx.build.span.draws != 0) {
        RecordedSpan& span = ctx.build.span;
        span.dwords = u32((packet_addr + u64(1u + body_words) * 4 - span.start_addr) / 4);
        span.end_cmdptr = packet_addr + u64(1u + body_words) * 4;
        return true;
    }
    if (EarlyRejectEnabled() &&
        ((indexed && (stream.shadow.index_base_address.Address<u64>() == 0 ||
                      stream.shadow.num_indices == 0)) ||
         (!indexed && stream.shadow.num_indices == 0))) {
        g_count.spans_rejected_index.fetch_add(1, std::memory_order_relaxed);
        ReportDrawReject("index", "slice", stream, nullptr, 0);
        return reject_fate(ZeroAbInlineReason::RecIndex);
    }

    if (ResCacheEnabled() && ctx.res_cache == nullptr) {
        ctx.res_cache = std::make_unique<ResCache>();
    }
    ResCache* const res_cache = ctx.res_cache.get();
    const std::span<const u32> vs_ud = progs.vertex_prog->user_data;
    const std::span<const u32> ps_ud = progs.ps_prog->user_data;
    const std::span<const u32> hs_ud =
        progs.hs_prog != nullptr ? std::span<const u32>{progs.hs_prog->user_data} : std::span<const u32>{};
    const std::span<const u32> ds_ud =
        progs.ds_prog != nullptr ? std::span<const u32>{progs.ds_prog->user_data} : std::span<const u32>{};
    const std::span<const u32> gs_ud =
        progs.gs_prog != nullptr ? std::span<const u32>{progs.gs_prog->user_data} : std::span<const u32>{};

    bool motion_possible = false;
    MotionClass motion_class = MotionClass::Plain;
    bool motion_draw = false;
    u32 prim = 0;
    u64 fetch_addr = 0;
    bool self_contained = false;
    {
        const RecordProfScope bine_state{ctx, RecordProf::StateDecode};
        prim = u32(stream.shadow.primitive_type);

        // The directory key carries the motion-vector bit: a static G-buffer draw (a motion
        // pipeline whose V#s name no bone palette and no per-instance world matrix) is recorded
        // with the constant motion parameter 0. Anything else keeps the ordinary path, which
        // prepares the draw's own history slot. Without the format witness the class cannot be
        // named, and the post-seed check below refuses the draw rather than record a variant the
        // live pass did not select.
        motion_possible = PipelineStore::MotionPossibleFromRegs(stream.shadow);
        if (motion_possible) {
            const ProgramWitness* const vs_witness = FindProgramWitness(vs);
            motion_class = vs_witness != nullptr && vs_witness->valid
                               ? ClassifyMotion(*vs_witness, vs_ud,
                                                stream.shadow.num_instances.NumInstances())
                               : MotionClass::Unknown;
            switch (motion_class) {
            case MotionClass::Static:
                BB_GVK_INC(ctx, motion_static);
                break;
            case MotionClass::Dynamic:
                BB_GVK_INC(ctx, motion_dynamic);
                break;
            case MotionClass::Plain:
                BB_GVK_INC(ctx, motion_plain);
                break;
            case MotionClass::Unknown:
                BB_GVK_INC(ctx, motion_unknown);
                break;
            }
            if (motion_class == MotionClass::Unknown) {
                g_count.spans_rejected_pipeline.fetch_add(1, std::memory_order_relaxed);
                g_count.pipe_miss.fetch_add(1, std::memory_order_relaxed);
                g_count.pipe_miss_motion.fetch_add(1, std::memory_order_relaxed);
                ReportDrawReject("pipe_miss", "motion_unknown", stream, nullptr);
                return reject_fate(ZeroAbInlineReason::RecOther);
            }
            if (motion_class == MotionClass::Dynamic && !MotionDynamicEnabled()) {
                g_count.spans_rejected_pipeline.fetch_add(1, std::memory_order_relaxed);
                g_count.pipe_miss.fetch_add(1, std::memory_order_relaxed);
                g_count.pipe_miss_motion.fetch_add(1, std::memory_order_relaxed);
                ReportDrawReject("pipe_miss", "motion_dynamic", stream, nullptr);
                return reject_fate(ZeroAbInlineReason::RecOther);
            }
        }
        motion_draw = motion_class == MotionClass::Static ||
                      (motion_class == MotionClass::Dynamic && MotionDynamicEnabled());

        // The fetch address this draw names. The pulled vertex module bakes one uber-shader fetch
        // layout in, so a pipeline (exact or candidate) only matches when this agrees.
        if (const s32 fetch_base = FindProgramFetch(vs);
            fetch_base >= 0 && u32(fetch_base) + 1 < Gcn::NUM_USER_DATA) {
            fetch_addr = (u64(vs_ud[u32(fetch_base)]) | (u64(vs_ud[u32(fetch_base) + 1]) << 32)) &
                         kFetchAddressMask;
        }

        self_contained =
            stream.clear_state_seen ||
            (stream.Has(0xC242) && // VGT_PRIMITIVE_TYPE
             PassStateKnown(stream) &&
             DynamicStateKnown(stream.known, Gcn::Regs::NumRegs) &&
             DrawStateKnown(stream.known, Gcn::Regs::NumRegs, indexed));
    }

    const Gcn::Regs* effective = nullptr;
    MotionClass effective_motion_class = motion_class;
    const PublishedPipeline* pub = nullptr;
    PipelineRenderingFormats formats{};

    const bool witness_key_active = WitnessEnabled() && WitnessKeyEnabled();
    bool draw_witness_computed = false;
    bool draw_witness_ok = false;
    u64 draw_witness = 0;
    const auto ensure_draw_witness = [&]() -> bool {
        if (!draw_witness_computed) {
            draw_witness_computed = true;
            const RecordProfScope bine_witness{ctx, RecordProf::WitnessCheck};
            draw_witness_ok =
                TryComputeDrawWitness(vs, ps, hs, ds, gs, fetch_addr, vs_ud, ps_ud, hs_ud, ds_ud,
                                      gs_ud, res_cache, draw_witness) == WitnessCheck::Match;
        }
        return draw_witness_ok;
    };

    bool seed_cache_hit = false;
    u64 seed_dynamic_hash = 0;
    u64 seed_generation = 0;
    u64 draw_ready_req_seq = 0;
    VerifyDraw verify_draw{};
    HostRowIndices host_indices{};
    const HostRowIndices* active_host_indices = &host_indices;
    DrawResTags draw_res_tags{};
    bool draw_cache_hit = false;
    bool draw_cache_key_ready = false;
    DrawCache::Key draw_cache_key{};
    u32 draw_cache_set = 0;
    DrawCache::Entry* draw_cache_slot = nullptr;

    const auto apply_draw_regs_to = [&](Gcn::Regs& seeded) {
        seeded.vs_program = stream.shadow.vs_program;
        seeded.ps_program = stream.shadow.ps_program;
        seeded.hs_program = stream.shadow.hs_program;
        seeded.gs_program = stream.shadow.gs_program;
        seeded.es_program = stream.shadow.es_program;
        seeded.ls_program = stream.shadow.ls_program;
        seeded.index_base_address = stream.shadow.index_base_address;
        seeded.index_buffer_type = stream.shadow.index_buffer_type;
        seeded.num_indices = stream.shadow.num_indices;
        seeded.num_instances = stream.shadow.num_instances;
        seeded.index_offset = stream.shadow.index_offset;
    };

    if (DrawCacheEnabled() && !GateFilterEnabled()) {
        if (ctx.draw_cache == nullptr) {
            ctx.draw_cache = std::make_unique<DrawCache>(bb_cpu_deck_opt() != 0);
        }
        const bool opt = DrawCacheOptEnabled();
        const u64 formats_hint =
            self_contained
                ? 0ull
                : ((ctx.build.open && ctx.build.span.published != nullptr)
                       ? ctx.build.span.published->formats_hash
                       : stream.last_formats_hash);
        const u64 live_dir_gen = DirectoryGeneration();
        const WitnessMemo::Entry* const wmemo =
            ctx.draw_cache->witness_memo.Lookup(vs, ps, hs, ds, gs, fetch_addr, live_dir_gen);
        u64 cur_mat_hash = 0;
        if (wmemo == nullptr) {
            if (ReportEnabled()) {
                BB_GVK_INC(ctx, draw_cache_misses);
                BB_GVK_INC(ctx, draw_cache_miss_wmemo);
            }
        } else if (!ComputeMaterialDescriptorHash(wmemo->fetch_witness, wmemo->vs_witness,
                                                  wmemo->ps_witness, wmemo->hs_witness,
                                                  wmemo->ds_witness, wmemo->gs_witness, vs_ud,
                                                  ps_ud, hs_ud, ds_ud, gs_ud, cur_mat_hash)) {
            if (ReportEnabled()) {
                BB_GVK_INC(ctx, draw_cache_misses);
                BB_GVK_INC(ctx, draw_cache_miss_mat_hash);
            }
        } else {
            draw_cache_key_ready = true;
            draw_cache_key.vs = vs;
            draw_cache_key.ps = ps;
            draw_cache_key.hs = hs;
            draw_cache_key.ds = ds;
            draw_cache_key.gs = gs;
            draw_cache_key.fetch_addr = fetch_addr;
            draw_cache_key.material_hash = cur_mat_hash;
            draw_cache_key.motion_class = u8(motion_class);
            draw_cache_key.motion_draw = motion_draw;
            draw_cache_key.instanced = stream.shadow.num_instances.NumInstances() > 1;
            draw_cache_key.self_contained = self_contained;
            draw_cache_key.scene_mip_bias_active = env.scene_mip_bias_active;

            draw_cache_set = DrawCache::SetIndex(draw_cache_key, ctx.draw_cache->num_sets);
            auto set = ctx.draw_cache->SetAt(draw_cache_set);
            const u32 num_ways = ctx.draw_cache->num_ways;
            const ResCache::Epoch live_res_epoch = CaptureResEpoch();
            DrawCache::Entry* key_match = nullptr;
            bool saw_pass_mismatch = false;
            bool self_formats_checked = false;
            bool self_formats_valid = false;
            u64 self_formats_hash = 0;
            const auto self_entry_matches = [&](const DrawCache::Entry& e) -> bool {
                if (e.stream_serial == stream.serial &&
                    e.static_regs_version == stream.static_regs_version) {
                    return true;
                }
                if (!opt || e.pub == nullptr) {
                    return false;
                }
                if (!SnapshotMatchesWrittenStatics(e.pub->snapshot, stream.shadow, stream.known,
                                                   Gcn::Regs::NumRegs)) {
                    return false;
                }
                if (!self_formats_checked) {
                    self_formats_checked = true;
                    PipelineRenderingFormats tmp_fmts{};
                    bool tmp_invalid = false;
                    if (g_instance != nullptr &&
                        BuildFormatsFromRegs(*g_instance, stream.shadow, tmp_fmts, &tmp_invalid,
                                             motion_draw) &&
                        !tmp_invalid) {
                        self_formats_valid = true;
                        self_formats_hash = HashRenderingFormats(tmp_fmts);
                    }
                }
                return self_formats_valid && e.pub->formats_hash == self_formats_hash;
            };

            if (!opt) {
                for (u32 w = 0; w < num_ways; ++w) {
                    if (set[w].valid && DrawCache::KeysEqual(set[w].key, draw_cache_key)) {
                        key_match = &set[w];
                        break;
                    }
                }
            } else {
                for (u32 w = 0; w < num_ways; ++w) {
                    if (!set[w].valid || !DrawCache::KeysEqual(set[w].key, draw_cache_key)) {
                        continue;
                    }
                    const bool pass_ok =
                        self_contained
                            ? self_entry_matches(set[w])
                            : (set[w].pub != nullptr &&
                               (formats_hint == 0 || set[w].pub->formats_hash == formats_hint) &&
                               SnapshotMatchesWrittenStatics(set[w].pub->snapshot, stream.shadow,
                                                             stream.known, Gcn::Regs::NumRegs));
                    if (pass_ok) {
                        key_match = &set[w];
                        break;
                    }
                    saw_pass_mismatch = true;
                }
            }

            if (key_match != nullptr) {
                bool valid = true;
                bool tag_refresh_hit = false;
                if (key_match->directory_generation != live_dir_gen) {
                    valid = false;
                    if (ReportEnabled()) {
                        BB_GVK_INC(ctx, draw_cache_miss_dir_gen);
                    }
                } else if (!(key_match->res_epoch == live_res_epoch)) {
                    valid = false;
                    if (ReportEnabled()) {
                        BB_GVK_INC(ctx, draw_cache_miss_epoch);
                    }
                } else if (!key_match->res_tags.StillValid()) {
                    if (opt && key_match->pub != nullptr) {
                        pub = key_match->pub;
                        formats = key_match->formats;
                        effective_motion_class = MotionClass(key_match->effective_motion_class);
                        WitnessCheck registered = WitnessCheck::Unresolved;
                        {
                            const RecordProfScope bine_reg{ctx, RecordProf::RegisterRes};
                            registered = RegisterDrawReadyResources(
                                *pub, vs_ud, ps_ud, hs_ud, ds_ud, gs_ud, draw_ready_req_seq,
                                VerifyMode() ? &verify_draw : nullptr, res_cache, &draw_res_tags,
                                HostPrepEnabled() ? &host_indices : nullptr);
                        }
                        const bool can_cache_refresh =
                            registered == WitnessCheck::Match && !draw_res_tags.overflow &&
                            (!HostPrepEnabled() || host_indices.CanCacheInDrawCache());
                        if (can_cache_refresh) {
                            tag_refresh_hit = true;
                            key_match->res_tags = draw_res_tags;
                            key_match->draw_ready_req_seq = draw_ready_req_seq;
                            if (HostPrepEnabled()) {
                                key_match->host_indices = host_indices;
                            }
                            if (VerifyMode()) {
                                key_match->verify_images = verify_draw.images;
                                key_match->verify_samplers = verify_draw.samplers;
                                key_match->verify_res_key_hash = verify_draw.res_key_hash;
                            }
                            if (self_contained) {
                                key_match->stream_serial = stream.serial;
                                key_match->static_regs_version = stream.static_regs_version;
                            }
                            if (ReportEnabled()) {
                                BB_GVK_INC(ctx, draw_cache_tag_refresh);
                            }
                        } else {
                            if (registered == WitnessCheck::Match) {
                                key_match->valid = false;
                            }
                            pub = nullptr;
                            formats = {};
                            effective_motion_class = motion_class;
                            draw_ready_req_seq = 0;
                            host_indices = {};
                            draw_res_tags = {};
                            verify_draw = {};
                            valid = false;
                            if (ReportEnabled()) {
                                BB_GVK_INC(ctx, draw_cache_miss_tag);
                            }
                        }
                    } else {
                        valid = false;
                        if (ReportEnabled()) {
                            BB_GVK_INC(ctx, draw_cache_miss_tag);
                        }
                    }
                } else if (!opt && self_contained) {
                    if (key_match->stream_serial != stream.serial ||
                        key_match->static_regs_version != stream.static_regs_version) {
                        valid = false;
                        if (ReportEnabled()) {
                            BB_GVK_INC(ctx, draw_cache_miss_self_ver);
                        }
                    }
                } else if (!opt) {
                    if ((formats_hint != 0 && key_match->pub->formats_hash != formats_hint) ||
                        !SnapshotMatchesWrittenStatics(key_match->pub->snapshot, stream.shadow,
                                                       stream.known, Gcn::Regs::NumRegs)) {
                        valid = false;
                        if (ReportEnabled()) {
                            BB_GVK_INC(ctx, draw_cache_miss_indirect);
                        }
                    }
                }
                if (valid) {
                    draw_cache_hit = true;
                    draw_cache_slot = key_match;
                    const u8 old_lru = key_match->lru;
                    for (u32 w = 0; w < num_ways; ++w) {
                        if (set[w].lru > old_lru) {
                            --set[w].lru;
                        }
                    }
                    key_match->lru = u8(num_ways - 1);
                    if (!tag_refresh_hit) {
                        if (ReportEnabled()) {
                            BB_GVK_INC(ctx, draw_cache_hits);
                        }
                        pub = key_match->pub;
                        formats = key_match->formats;
                        effective_motion_class = MotionClass(key_match->effective_motion_class);
                        draw_ready_req_seq = key_match->draw_ready_req_seq;
                        if (HostPrepEnabled()) {
                            active_host_indices = &key_match->host_indices;
                        }
                        if (VerifyMode()) {
                            verify_draw.images = key_match->verify_images;
                            verify_draw.samplers = key_match->verify_samplers;
                            verify_draw.res_key_hash = key_match->verify_res_key_hash;
                        }
                        if (opt && self_contained) {
                            key_match->stream_serial = stream.serial;
                            key_match->static_regs_version = stream.static_regs_version;
                        }
                    }
                    if (self_contained) {
                        effective = &stream.shadow;
                    } else {
                        Gcn::Regs& seeded = *ctx.effective_regs;
                        if (ctx.last_seeded_pub == pub && ctx.last_seeded_serial == stream.serial &&
                            ctx.last_seeded_static_version == stream.static_regs_version) {
                            if (ctx.last_seeded_dynamic_version != stream.dynamic_version) {
                                if (stream.clear_state_seen) {
                                    std::memcpy(&seeded, &stream.shadow, sizeof(seeded));
                                } else {
                                    for (const u32 word : stream.written_snapshot_words) {
                                        if (word < Gcn::Regs::NumRegs) {
                                            seeded.reg_array[word] = stream.shadow.reg_array[word];
                                        }
                                    }
                                }
                                ctx.last_seeded_dynamic_version = stream.dynamic_version;
                                ctx.last_dynamic_hash = HashDynamicBaseState(seeded);
                            }
                            seed_cache_hit = true;
                            seed_dynamic_hash = ctx.last_dynamic_hash;
                        } else {
                            ctx.last_seeded_pub = nullptr;
                            if (stream.clear_state_seen) {
                                std::memcpy(&seeded, &stream.shadow, sizeof(seeded));
                            } else {
                                ApplyRegSnapshot(pub->snapshot, seeded);
                                for (const u32 word : stream.written_snapshot_words) {
                                    if (word < Gcn::Regs::NumRegs) {
                                        seeded.reg_array[word] = stream.shadow.reg_array[word];
                                    }
                                }
                            }
                            ctx.last_seeded_pub = pub;
                            ctx.last_seeded_serial = stream.serial;
                            ctx.last_seeded_static_version = stream.static_regs_version;
                            ctx.last_seeded_dynamic_version = stream.dynamic_version;
                            if (key_match->dynamic_serial == stream.serial &&
                                key_match->dynamic_version == stream.dynamic_version) {
                                seed_cache_hit = true;
                                seed_dynamic_hash = key_match->dynamic_hash;
                                ctx.last_dynamic_hash = key_match->dynamic_hash;
                            }
                        }
                        apply_draw_regs_to(seeded);
                        if (ZeroIndexEnabled() && seeded.num_indices == 0 && ctx.build.open &&
                            ctx.build.span.draws != 0) {
                            RecordedSpan& span = ctx.build.span;
                            span.dwords =
                                u32((packet_addr + u64(1u + body_words) * 4 - span.start_addr) / 4);
                            span.end_cmdptr = packet_addr + u64(1u + body_words) * 4;
                            return true;
                        }
                        if ((indexed && (seeded.index_base_address.Address<u64>() == 0 ||
                                         seeded.num_indices == 0)) ||
                            (!indexed && seeded.num_indices == 0)) {
                            g_count.spans_rejected_index.fetch_add(1, std::memory_order_relaxed);
                            ReportDrawReject("index", "slice", stream, pub, 0);
                            return reject_fate(ZeroAbInlineReason::RecIndex);
                        }
                        effective = &seeded;
                    }
                } else {
                    draw_cache_slot = key_match;
                    if (ReportEnabled()) {
                        g_count.draw_cache_misses.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            } else {
                if (ReportEnabled()) {
                    g_count.draw_cache_misses.fetch_add(1, std::memory_order_relaxed);
                    if (saw_pass_mismatch) {
                        if (self_contained) {
                            BB_GVK_INC(ctx, draw_cache_miss_self_ver);
                        } else {
                            BB_GVK_INC(ctx, draw_cache_miss_indirect);
                        }
                    } else {
                        BB_GVK_INC(ctx, draw_cache_miss_key);
                    }
                }
                for (u32 w = 0; w < num_ways; ++w) {
                    if (!set[w].valid || set[w].lru == 0) {
                        draw_cache_slot = &set[w];
                        break;
                    }
                }
                if (draw_cache_slot == nullptr) {
                    draw_cache_slot = &set[0];
                }
            }
        }
    }

    // Path A: the stream knows the whole pass, so the draw's own register file is authoritative.
    if (!draw_cache_hit && self_contained) {
        const RecordProfScope bine_path_a{ctx, RecordProf::PathALookup};
        bool formats_invalid = false;
        const bool formats_known = BuildFormatsFromRegs(*g_instance, stream.shadow, formats,
                                                        &formats_invalid, motion_draw);
        if (formats_invalid) {
            g_count.spans_rejected_pipeline.fetch_add(1, std::memory_order_relaxed);
            g_count.pipe_fmt_mismatch.fetch_add(1, std::memory_order_relaxed);
            ReportDrawReject("pipe_fmt_corrupt", nullptr, stream, nullptr);
            return reject_fate(ZeroAbInlineReason::RecOther);
        }
        if (formats_known) {
            const u64 static_hash = HashGamePipelineStaticState(stream.shadow, prim);
            const u64 formats_hash = HashRenderingFormats(formats);
            const u64 lookup_witness =
                (witness_key_active && ensure_draw_witness()) ? draw_witness : 0;
            if (!witness_key_active || draw_witness_ok) {
                const u64 dir_gen = PipeMemoEnabled() ? DirectoryGeneration() : 0;
                const PipeMemo::ExactKey memo_key{vs,           ps,           hs,
                                                  ds,           gs,           static_hash,
                                                  fetch_addr,   formats_hash, lookup_witness,
                                                  motion_draw};
                const PublishedPipeline* exact = nullptr;
                if (!PipeMemoEnabled() || !ctx.pipe_memo.LookupExact(memo_key, dir_gen, exact)) {
                    exact = FindPipeline(vs, ps, static_hash, fetch_addr, motion_draw, hs, ds, gs,
                                         lookup_witness);
                    if (PipeMemoEnabled() && exact != nullptr && exact->eligible && exact->handle &&
                        exact->plan_id != kInvalidPlanId && formats_hash == exact->formats_hash) {
                        ctx.pipe_memo.StoreExact(memo_key, dir_gen, exact);
                    }
                }
                if (exact != nullptr && exact->eligible && exact->handle &&
                    exact->plan_id != kInvalidPlanId && formats_hash == exact->formats_hash) {
                    if (witness_key_active) {
                        const bool gate_ok =
                            !GateFilterEnabled() ||
                            DrawGatesAllow(*exact, vs_ud, ps_ud, hs_ud, ds_ud, gs_ud);
                        if (gate_ok && exact->witness_valid &&
                            CheckSceneMipBias(*exact, env.scene_mip_bias_active)) {
                            pub = exact;
                            effective = &stream.shadow;
                        } else {
                            NoteWitnessMiss(true);
                        }
                    } else {
                        WitnessCheck witness = WitnessCheck::Unresolved;
                        {
                            const RecordProfScope bine_witness{ctx, RecordProf::WitnessCheck};
                            witness = CheckDrawWitness(*exact, vs_ud, ps_ud, hs_ud, ds_ud, gs_ud,
                                                       env.scene_mip_bias_active, res_cache);
                        }
                        if (witness == WitnessCheck::Match) {
                            pub = exact;
                            effective = &stream.shadow;
                        } else {
                            NoteWitnessMiss(witness == WitnessCheck::Mismatch);
                        }
                    }
                }
            } else {
                NoteWitnessMiss(false);
            }
        }
    }

    // Path B: a sliced DCB. Seed from every template variant of the (vs, ps) pair and keep the
    // ones whose static words the slice actually wrote still agree.
    // BB_GAME_VK_DIRECT_SEED_CACHE: while the stream's seed_version is unchanged, the template,
    // the seeded register file and both hashes built for the previous draw are still exactly
    // what this draw needs: only the per-draw index/program fields are refreshed.
    std::array<const PublishedPipeline*, kMaxTemplateVariants> matching{};
    u32 matching_count = 0;
    if (!draw_cache_hit && effective == nullptr) {
        bool cached = SeedCacheEnabled() && ctx.seed_cache.valid &&
                      ctx.seed_cache.serial == stream.serial &&
                      ctx.seed_cache.version == stream.seed_version &&
                      ctx.seed_cache.directory_generation == DirectoryGeneration() &&
                      ctx.seed_cache.fetch_addr == fetch_addr &&
                      ctx.seed_cache.motion == motion_draw &&
                      ctx.seed_cache.pub != nullptr;
        if (cached) {
            if (witness_key_active) {
                if (!ensure_draw_witness() || !ctx.seed_cache.pub->witness_valid ||
                    ctx.seed_cache.pub->witness != draw_witness ||
                    !CheckSceneMipBias(*ctx.seed_cache.pub, env.scene_mip_bias_active) ||
                    (GateFilterEnabled() &&
                     !DrawGatesAllow(*ctx.seed_cache.pub, vs_ud, ps_ud, hs_ud, ds_ud, gs_ud))) {
                    cached = false;
                }
            } else {
                WitnessCheck witness = WitnessCheck::Unresolved;
                {
                    const RecordProfScope bine_witness{ctx, RecordProf::WitnessCheck};
                    witness = CheckDrawWitness(*ctx.seed_cache.pub, vs_ud, ps_ud, hs_ud, ds_ud,
                                               gs_ud, env.scene_mip_bias_active, res_cache);
                }
                if (witness != WitnessCheck::Match) {
                    // The cached variant was published for another format, or its V# is unreadable
                    // now: the candidate pass below may still find a matching variant of the pair.
                    cached = false;
                }
            }
        }
        Gcn::Regs& seeded = *ctx.effective_regs;
        const auto apply_seed = [&](const PublishedPipeline& entry) {
            if (stream.clear_state_seen) {
                std::memcpy(&seeded, &stream.shadow, sizeof(seeded));
            } else {
                ApplyRegSnapshot(entry.snapshot, seeded);
                for (const u32 word : stream.written_snapshot_words) {
                    if (word < Gcn::Regs::NumRegs) {
                        seeded.reg_array[word] = stream.shadow.reg_array[word];
                    }
                }
            }
        };
        // The per-draw registers are never part of the template seed: a sliced DCB writes them
        // before every draw, and the seed cache keeps them out of its key.
        const auto apply_draw_regs = [&] {
            seeded.vs_program = stream.shadow.vs_program;
            seeded.ps_program = stream.shadow.ps_program;
            seeded.hs_program = stream.shadow.hs_program;
            seeded.gs_program = stream.shadow.gs_program;
            seeded.es_program = stream.shadow.es_program;
            seeded.ls_program = stream.shadow.ls_program;
            seeded.index_base_address = stream.shadow.index_base_address;
            seeded.index_buffer_type = stream.shadow.index_buffer_type;
            seeded.num_indices = stream.shadow.num_indices;
            seeded.num_instances = stream.shadow.num_instances;
            seeded.index_offset = stream.shadow.index_offset;
        };
        if (cached) {
            seed_cache_hit = true;
            pub = ctx.seed_cache.pub;
            seed_dynamic_hash = ctx.seed_cache.dynamic_hash;
        } else {
            // Read before the lookup: a publication racing the recording then only makes the
            // next draw miss (conservative), never reuse a variant the lookup did not see.
            seed_generation = DirectoryGeneration();
            u32 candidate_count = 0;
            {
                const RecordProfScope bine_prof{ctx, RecordProf::PathBLookup};
                std::array<const PublishedPipeline*, kMaxTemplateVariants> candidates{};
                if (!PipeMemoEnabled() ||
                    !ctx.pipe_memo.LookupCandidates(vs, ps, hs, ds, gs, seed_generation,
                                                    candidates, candidate_count)) {
                    candidate_count = FindCandidates(vs, ps, candidates, hs, ds, gs);
                    if (PipeMemoEnabled()) {
                        ctx.pipe_memo.StoreCandidates(vs, ps, hs, ds, gs, seed_generation,
                                                      candidates, candidate_count);
                    }
                }
                const PublishedPipeline* first_ineligible = nullptr;
                bool saw_ineligible = false;
                bool saw_no_plan = false;
                bool saw_fetch_mismatch = false;
                bool saw_statics_mismatch = false;
                bool saw_witness_mismatch = false;
                bool saw_witness_unresolved = false;
                bool saw_gate_ce = false;
                const PublishedPipeline* first_statics_candidate = nullptr;
                matching_count = 0;
                for (u32 i = 0; i < candidate_count; ++i) {
                    const PublishedPipeline* const candidate = candidates[i];
                    if (candidate == nullptr) {
                        continue;
                    }
                    if (!candidate->eligible) {
                        if (first_ineligible == nullptr) {
                            first_ineligible = candidate;
                        }
                        saw_ineligible = true;
                        continue;
                    }
                    // A self-contained stream's registers are authoritative for the motion bit;
                    // a slice's are not (its color/depth words may come from the seed), and the
                    // post-seed check below decides between the two variants.
                    if (self_contained &&
                        (candidate->motion_vectors ? 1 : 0) != (motion_draw ? 1 : 0)) {
                        continue;
                    }
                    if (candidate->fetch_addr != fetch_addr) {
                        saw_fetch_mismatch = true;
                        continue; // another uber-shader fetch layout: its vertices are not ours
                    }
                    if (!candidate->handle || candidate->plan_id == kInvalidPlanId) {
                        saw_no_plan = true;
                        continue;
                    }
                    if (!SnapshotMatchesWrittenStatics(candidate->snapshot, stream.shadow,
                                                       stream.known, Gcn::Regs::NumRegs)) {
                        saw_statics_mismatch = true;
                        if (first_statics_candidate == nullptr) {
                            first_statics_candidate = candidate;
                        }
                        continue;
                    }
                    if (witness_key_active) {
                        if (!ensure_draw_witness()) {
                            saw_witness_unresolved = true;
                            break;
                        }
                        if (!candidate->witness_valid || candidate->witness != draw_witness ||
                            !CheckSceneMipBias(*candidate, env.scene_mip_bias_active) ||
                            (GateFilterEnabled() &&
                             !DrawGatesAllow(*candidate, vs_ud, ps_ud, hs_ud, ds_ud, gs_ud,
                                             &saw_gate_ce))) {
                            saw_witness_mismatch = true;
                            continue;
                        }
                    } else {
                        WitnessCheck witness = WitnessCheck::Unresolved;
                        {
                            const RecordProfScope bine_witness{ctx, RecordProf::WitnessCheck};
                            witness = CheckDrawWitness(*candidate, vs_ud, ps_ud, hs_ud, ds_ud,
                                                       gs_ud, env.scene_mip_bias_active, res_cache);
                        }
                        if (witness != WitnessCheck::Match) {
                            saw_witness_mismatch |= witness == WitnessCheck::Mismatch;
                            saw_witness_unresolved |= witness == WitnessCheck::Unresolved;
                            continue;
                        }
                    }
                    matching[matching_count++] = candidate;
                }
                const u64 formats_hint =
                    (ctx.build.open && ctx.build.span.published != nullptr)
                        ? ctx.build.span.published->formats_hash
                        : stream.last_formats_hash;
                if (matching_count > 1 && formats_hint != 0) {
                    u32 kept = 0;
                    for (u32 i = 0; i < matching_count; ++i) {
                        if (matching[i]->formats_hash == formats_hint) {
                            matching[kept++] = matching[i];
                        }
                    }
                    if (kept != 0) {
                        matching_count = kept;
                    }
                }
                if (matching_count > 1 && stream.last_inherited_hash != 0) {
                    u32 kept = 0;
                    for (u32 i = 0; i < matching_count; ++i) {
                        if (matching[i]->inherited_state_hash == stream.last_inherited_hash) {
                            matching[kept++] = matching[i];
                        }
                    }
                    if (kept != 0) {
                        matching_count = kept;
                    }
                }
                if (matching_count != 0) {
                    u32 best = 0;
                    u32 best_score = 0;
                    u64 best_hits = 0;
                    for (u32 i = 0; i < matching_count; ++i) {
                        u32 score = 0;
                        if (formats_hint != 0 && matching[i]->formats_hash == formats_hint) {
                            score += 2;
                        }
                        if (stream.last_inherited_hash != 0 &&
                            matching[i]->inherited_state_hash == stream.last_inherited_hash) {
                            ++score;
                        }
                        const u64 hits = matching[i]->use_hits.load(std::memory_order_relaxed);
                        // Equal scores (0 included) fall back to the variant that served the
                        // most draws: a pass whose hint is unknown must not flip between
                        // variants.
                        if (i == 0 || score > best_score ||
                            (score == best_score && hits > best_hits)) {
                            best_score = score;
                            best_hits = hits;
                            best = i;
                        }
                    }
                    pub = matching[best];
                } else {
                    g_count.spans_rejected_pipeline.fetch_add(1, std::memory_order_relaxed);
                    ZeroAbInlineReason pipe_reason = ZeroAbInlineReason::RecOther;
                    if (candidate_count == 0) {
                        g_count.pipe_miss.fetch_add(1, std::memory_order_relaxed);
                        pipe_reason = (hs != 0 || ds != 0 || gs != 0)
                                          ? ZeroAbInlineReason::RecNocandMultistage
                                          : ZeroAbInlineReason::RecNocandReady;
                        g_count.pipe_miss_nocand.fetch_add(1, std::memory_order_relaxed);
                        if (vs == 0) {
                            g_count.pipe_miss_vs_zero.fetch_add(1, std::memory_order_relaxed);
                        } else if (ps == 0) {
                            g_count.pipe_miss_ps_zero.fetch_add(1, std::memory_order_relaxed);
                        } else {
                            g_count.pipe_miss_pair_unknown.fetch_add(1, std::memory_order_relaxed);
                        }
                        NoteMissPair(vs, ps);
                        ReportDrawReject("pipe_miss", "no_candidate", stream, nullptr,
                                         candidate_count);
                    } else if (saw_ineligible) {
                        g_count.pipe_ineligible.fetch_add(1, std::memory_order_relaxed);
                        ReportDrawReject("pipe_ineligible", nullptr, stream, first_ineligible,
                                         candidate_count);
                    } else if (saw_no_plan) {
                        g_count.pipe_no_plan.fetch_add(1, std::memory_order_relaxed);
                        ReportDrawReject("pipe_no_plan", nullptr, stream, nullptr,
                                         candidate_count);
                    } else if (saw_gate_ce) {
                        g_count.pipe_miss.fetch_add(1, std::memory_order_relaxed);
                        g_count.pipe_miss_witness.fetch_add(1, std::memory_order_relaxed);
                        pipe_reason = ZeroAbInlineReason::RecCe;
                        ReportDrawReject("pipe_miss", "gate_ce", stream, nullptr, candidate_count);
                    } else if (saw_witness_mismatch || saw_witness_unresolved) {
                        NoteWitnessMiss(saw_witness_mismatch);
                        g_count.pipe_miss.fetch_add(1, std::memory_order_relaxed);
                        g_count.pipe_miss_witness.fetch_add(1, std::memory_order_relaxed);
                        pipe_reason = ZeroAbInlineReason::RecWitness;
                        ReportDrawReject("pipe_miss",
                                         saw_witness_mismatch ? "witness" : "witness_unresolved",
                                         stream, nullptr, candidate_count);
                    } else if (!saw_statics_mismatch && saw_fetch_mismatch) {
                        g_count.pipe_miss.fetch_add(1, std::memory_order_relaxed);
                        g_count.pipe_miss_fetch_addr.fetch_add(1, std::memory_order_relaxed);
                        pipe_reason = ZeroAbInlineReason::RecFetch;
                        ReportDrawReject("pipe_miss", "fetch_addr", stream, nullptr,
                                         candidate_count);
                    } else {
                        g_count.pipe_miss.fetch_add(1, std::memory_order_relaxed);
                        g_count.pipe_miss_statics.fetch_add(1, std::memory_order_relaxed);
                        pipe_reason = ZeroAbInlineReason::RecStatics;
                        if (ReportEnabled()) {
                            if (first_statics_candidate != nullptr) {
                                const StaticsMismatchKind kind = DiagnoseSnapshotStaticsMismatch(
                                    first_statics_candidate->snapshot, stream.shadow, stream.known,
                                    Gcn::Regs::NumRegs);
                                if (kind != StaticsMismatchKind::None) {
                                    g_count.statics_mismatch[u32(kind)].fetch_add(
                                        1, std::memory_order_relaxed);
                                }
                            }
                        }
                        ReportDrawReject("pipe_miss", "statics", stream, nullptr, candidate_count);
                    }
                    return reject_fate(pipe_reason);
                }
            }
            {
                const RecordProfScope bine_prof{ctx, RecordProf::SeedApply};
                ctx.last_seeded_pub = nullptr;
                apply_seed(*pub);
            }
        }
        // The per-draw registers are never part of the template seed: a sliced DCB writes them
        // before every draw, and the seed cache keeps them out of its key.
        apply_draw_regs();
        if (ZeroIndexEnabled() && seeded.num_indices == 0 && ctx.build.open &&
            ctx.build.span.draws != 0) {
            RecordedSpan& span = ctx.build.span;
            span.dwords = u32((packet_addr + u64(1u + body_words) * 4 - span.start_addr) / 4);
            span.end_cmdptr = packet_addr + u64(1u + body_words) * 4;
            return true;
        }
        if ((indexed && (seeded.index_base_address.Address<u64>() == 0 ||
                         seeded.num_indices == 0)) ||
            (!indexed && seeded.num_indices == 0)) {
            g_count.spans_rejected_index.fetch_add(1, std::memory_order_relaxed);
            ReportDrawReject("index", "slice", stream, pub, 0);
            return reject_fate(ZeroAbInlineReason::RecIndex);
        }
        if (!seed_cache_hit) {
            const RecordProfScope bine_prof{ctx, RecordProf::HashStatic};
            if (HashGamePipelineStaticState(seeded, u32(seeded.primitive_type)) !=
                pub->static_regs_hash) {
                g_count.spans_rejected_pipeline.fetch_add(1, std::memory_order_relaxed);
                g_count.pipe_miss.fetch_add(1, std::memory_order_relaxed);
                g_count.pipe_miss_seed.fetch_add(1, std::memory_order_relaxed);
                ReportDrawReject("pipe_miss", "seed_hash", stream, pub, 0);
                return reject_fate(ZeroAbInlineReason::RecStatics);
            }
        }
        // A sliced stream's shadow may not carry the color/depth words that made the selected
        // pipeline motion: the seeded register file and the draw's own V#s decide the class. A
        // disagreement falls back rather than record a variant the live pass may not hold.
        {
            const auto motion_class_of = [&](const Gcn::Regs& regs) {
                if (!PipelineStore::MotionPossibleFromRegs(regs)) {
                    return MotionClass::Plain;
                }
                const ProgramWitness* const witness = FindProgramWitness(vs);
                return witness != nullptr && witness->valid
                           ? ClassifyMotion(*witness, vs_ud, regs.num_instances.NumInstances())
                           : MotionClass::Unknown;
            };
            const MotionClass seeded_class = motion_class_of(seeded);
            // The entry must be exactly the class the seeded registers name: a plain entry
            // cannot stand in for a dynamic draw (the old plain/static boolean let Dynamic pass
            // as Plain, recording a character without its motion attachment).
            const bool motion_match =
                pub->motion_vectors
                    ? (seeded_class == MotionClass::Static ||
                       (MotionDynamicEnabled() && seeded_class == MotionClass::Dynamic))
                    : (seeded_class == MotionClass::Plain);
            if (!motion_match) {
                g_count.spans_rejected_pipeline.fetch_add(1, std::memory_order_relaxed);
                g_count.pipe_miss.fetch_add(1, std::memory_order_relaxed);
                g_count.pipe_miss_motion.fetch_add(1, std::memory_order_relaxed);
                ReportDrawReject("pipe_miss", "motion_seed", stream, pub);
                return reject_fate(ZeroAbInlineReason::RecOther);
            }
            effective_motion_class = seeded_class;
        }
        formats = pub->formats;
        effective = &seeded;
    }

    // Register the chosen draw's own T#/S# before its secondary can read the Ready tables: the
    // prep lookup is by value, so a draw whose sharp was never published reads NoIndex (null
    // descriptors). A failed registration falls back to the old path, which registers and draws
    // with its own admission answer; registering the image here is the Step B half D1 never had.
    if (!draw_cache_hit) {
        const RecordProfScope bine_reg{ctx, RecordProf::RegisterRes};
        if (const WitnessCheck registered = RegisterDrawReadyResources(
                *pub, vs_ud, ps_ud, hs_ud, ds_ud, gs_ud, draw_ready_req_seq,
                VerifyMode() ? &verify_draw : nullptr, res_cache,
                DrawCacheEnabled() ? &draw_res_tags : nullptr,
                HostPrepEnabled() ? &host_indices : nullptr);
            registered != WitnessCheck::Match) {
            NoteWitnessMiss(false);
            g_count.spans_rejected_pipeline.fetch_add(1, std::memory_order_relaxed);
            g_count.pipe_miss.fetch_add(1, std::memory_order_relaxed);
            g_count.pipe_miss_register.fetch_add(1, std::memory_order_relaxed);
            ReportDrawReject("pipe_miss", "witness_register", stream, pub);
            return reject_fate(ZeroAbInlineReason::RecWitness);
        }
    }

    // BB_GAME_VK_DIRECT_DEPTH_MASK: the pass instance the span will continue omits an unattached
    // depth/stencil, so the secondary's inheritance must omit it too (VUID 06774/06775). Only
    // the inheritance block changes: `stream.last_formats_hash` keeps the pipeline's key hash so
    // Path B's variant hints still match the published pipeline. The omission is legal only under
    // VK_EXT_dynamic_rendering_unused_attachments (VUIDs 08914/08915); without the extension the
    // inheritance keeps the key's formats.
    const vk::SampleCountFlagBits pre_mask_samples = formats.rasterization_samples;
    if (g_instance != nullptr && g_instance->HasDynamicRenderingUnusedAttachments()) {
        MaskGameVkDepthFormats(*effective, formats);
    }
    if (formats.num_color_attachments == 0 && formats.depth_format == vk::Format::eUndefined &&
        formats.stencil_format == vk::Format::eUndefined &&
        !AllowAllMaskedDepthFormats(pre_mask_samples, formats)) {
        g_count.spans_rejected_pipeline.fetch_add(1, std::memory_order_relaxed);
        g_count.pipe_fmt_mismatch.fetch_add(1, std::memory_order_relaxed);
        ReportDrawReject("pipe_fmt_mismatch", "all_masked", stream, pub);
        return reject_fate(ZeroAbInlineReason::RecOther);
    }

    bool use_pulled_twin =
        HwVfetchTwinEnabled() && pub->hw_vertex_input &&
        pub->gpu_vb_rejected.load(std::memory_order_acquire) &&
        pub->twin_ready.load(std::memory_order_acquire);
    bool use_hw_vi = pub->hw_vertex_input && !use_pulled_twin;
    if (use_pulled_twin) {
        g_count.vfetch_twin_draws.fetch_add(1, std::memory_order_relaxed);
    }

    const bool vbib_fast = VbIbFastEnabled();
    const std::span<const u32> eff_vs_ud = [&] {
        const StagePrograms eff_progs = ResolveStagePrograms(*effective);
        return eff_progs.vertex_prog != nullptr ? std::span<const u32>{eff_progs.vertex_prog->user_data}
                                                : std::span<const u32>{};
    }();
    HwVertexInputDesc hw_vi{};
    std::array<vk::Buffer, kMaxHwVertexAttributes> hw_vb_buffers{};
    std::array<vk::DeviceSize, kMaxHwVertexAttributes> hw_vb_offsets{};
    std::array<vk::DeviceSize, kMaxHwVertexAttributes> hw_vb_sizes{};
    std::array<VbMergedRange, kMaxHwVertexAttributes> vb_merged_ranges{};
    u32 vb_merged_count = 0;
    std::array<bool, kMaxHwVertexAttributes> hw_vb_is_mirror{};
    bool draw_has_mirror_vb = false;
    bool draw_has_vb_barrier = false;
    u64 draw_mirror_valid_version = 0;
    u64 vb_source_version = 0;
    if (use_hw_vi) {
        const RecordProfScope bine_prof{ctx, RecordProf::ResolveVb};
        if (!ResolveHwVertexBuffers(ctx.vb_cache, *pub, *effective, env.caps, hw_vi,
                                    hw_vb_buffers, hw_vb_offsets, hw_vb_sizes, vb_source_version,
                                    vbib_fast, eff_vs_ud, vbib_fast ? &vb_merged_ranges : nullptr,
                                    vbib_fast ? &vb_merged_count : nullptr)) {
            if (StaticsMaskEnabled() && pub->twin_ready.load(std::memory_order_acquire)) {
                use_pulled_twin = true;
                use_hw_vi = false;
                g_count.vfetch_twin_draws.fetch_add(1, std::memory_order_relaxed);
            } else {
                if (StaticsMaskEnabled()) {
                    pub->vfetch_rejected.store(true, std::memory_order_release);
                }
                g_count.spans_rejected_vfetch.fetch_add(1, std::memory_order_relaxed);
                ReportDrawReject("vfetch", nullptr, stream, pub);
                return reject_fate(ZeroAbInlineReason::RecVfetch);
            }
        } else if (GpuVbIbEnabled() && hw_vi.count > 0) {
            bool gpu_vb_hit = false;
            bool gpu_vb_need_twin = false;
            const bool hw_vb_ok = GpuVbHwEnabled();
            const bool table_nonempty = !vbib_fast || (g_gpu_vb_table.Version() & 1ull) != 0;
            if (table_nonempty && vbib_fast && !hw_vb_ok) {
                for (u32 m = 0; m < vb_merged_count; ++m) {
                    const u64 va = vb_merged_ranges[m].begin;
                    const u64 sz = vb_merged_ranges[m].end - vb_merged_ranges[m].begin;
                    if (va != 0 && sz != 0 && IsGpuWrittenVbRange(va, sz)) {
                        gpu_vb_hit = true;
                        gpu_vb_need_twin = true;
                        break;
                    }
                }
            } else if (table_nonempty) {
                for (u32 i = 0; i < hw_vi.count; ++i) {
                    const u64 va = hw_vi.vas[i];
                    const u64 size = hw_vi.sizes[i];
                    if (va == 0 || size == 0 || !IsGpuWrittenVbRange(va, size)) {
                        continue;
                    }
                    gpu_vb_hit = true;
                    if (!hw_vb_ok) {
                        gpu_vb_need_twin = true;
                        break;
                    }
                    vk::Buffer mirror_buf{};
                    vk::DeviceSize mirror_off = 0;
                    u64 valid_version = 0;
                    if (TryResolveMirrorBuffer(va, size, mirror_buf, mirror_off, valid_version)) {
                        if (draw_has_mirror_vb && valid_version != draw_mirror_valid_version) {
                            gpu_vb_need_twin = true;
                            break;
                        }
                        hw_vb_buffers[i] = mirror_buf;
                        hw_vb_offsets[i] = mirror_off;
                        hw_vb_is_mirror[i] = true;
                        draw_has_mirror_vb = true;
                        draw_has_vb_barrier = true;
                        draw_mirror_valid_version = valid_version;
                        continue;
                    }
                    // No valid mirror covers the whole range: if no mirror holds any valid or
                    // GPU-modified data in [va, va + size), the GPU wrote directly to the in-place
                    // buffer already resolved above and a VertexAttributeInput barrier suffices.
                    const u32 block_shift = g_gpu_memory != nullptr ? g_gpu_memory->BlockShift() : 16;
                    const u64 first_block = va >> block_shift;
                    const u64 end_block =
                        ((size > ~u64{0} - va ? ~u64{0} : va + size - 1) >> block_shift) + 1;
                    if (g_gpu_memory != nullptr && g_buffer_cache != nullptr &&
                        !g_gpu_memory->AnyValid(first_block, end_block) &&
                        !g_buffer_cache->HasMirrorGpuModifiedInRange(va, size)) {
                        draw_has_vb_barrier = true;
                        continue;
                    }
                    gpu_vb_need_twin = true;
                    break;
                }
            }
            if (gpu_vb_need_twin) {
                draw_has_mirror_vb = false;
                draw_has_vb_barrier = false;
                if (pub->twin_ready.load(std::memory_order_acquire)) {
                    use_pulled_twin = true;
                    use_hw_vi = false;
                    g_count.vfetch_twin_draws.fetch_add(1, std::memory_order_relaxed);
                    NoteZeroAbGpuVbTwinDraw();
                } else {
                    pub->vfetch_rejected.store(true, std::memory_order_release);
                    g_count.spans_rejected_vfetch.fetch_add(1, std::memory_order_relaxed);
                    ReportDrawReject("vfetch_gpu_vb", nullptr, stream, pub);
                    return reject_fate(ZeroAbInlineReason::RecVfetch);
                }
            } else if (gpu_vb_hit && draw_has_vb_barrier && ReportEnabled()) {
                NoteZeroAbGpuVbHwDraw();
            }
        }
    }

    std::array<float, 2> effective_scale{};
    u32 effective_scene_size = 0;
    EffectivePassScale(*effective, env, effective_scale, effective_scene_size);

    // A span is one pass instance: everything the executor re-checks must still name it. The
    // invalidation epoch is deliberately absent: a bump only stales the rows, and
    // PreDispatchReadyChunks re-dispatches them with the live epoch. The source version is
    // checked per span by the executor, and only for an indexed/HW-VB span (its binding is
    // resolved now); a bump that touches no in-place block must not split every span of the frame.
    u32 slot = 0;
    {
        const RecordProfScope bine_span{ctx, RecordProf::SpanBegin};
        if (ctx.build.open) {
            const RecordedSpan& span = ctx.build.span;
            const u64 live_source_version =
                g_gpu_memory != nullptr ? g_gpu_memory->SourceVersion() : 0;
            const bool color_formats_match =
                formats.num_color_attachments == span.formats.num_color_attachments &&
                formats.color_formats == span.formats.color_formats &&
                formats.color_samples == span.formats.color_samples;
            const bool color_unused_ok =
                formats.num_color_attachments == 0 && span.formats.num_color_attachments > 0 &&
                ((g_caps.color_write_mask && TmaskInPassEnabled() &&
                  effective->color_target_mask.raw == 0) ||
                 (SmaskInPassEnabled() && effective->color_shader_mask.raw == 0));
            const bool depth_formats_match =
                formats.depth_format == span.formats.depth_format &&
                formats.stencil_format == span.formats.stencil_format;
            const bool depth_unused_ok =
                formats.depth_format == vk::Format::eUndefined &&
                formats.stencil_format == vk::Format::eUndefined &&
                !effective->depth_control.depth_enable &&
                !effective->depth_control.stencil_enable &&
                !effective->depth_control.depth_bounds_enable &&
                (TmaskInPassEnabled() || SmaskInPassEnabled() || OcclusionBatchEnabled());
            const bool unused_attachments_ok =
                g_instance != nullptr && g_instance->HasDynamicRenderingUnusedAttachments() &&
                (color_formats_match || color_unused_ok) &&
                (depth_formats_match || depth_unused_ok) &&
                formats.rasterization_samples == span.formats.rasterization_samples &&
                formats.mixed_depth_samples == span.formats.mixed_depth_samples &&
                formats.sample_counts.depthStencilAttachmentSamples ==
                    span.formats.sample_counts.depthStencilAttachmentSamples;
            if ((!unused_attachments_ok && span.formats_hash != HashRenderingFormats(formats)) ||
                span.table_epoch != env.table_epoch || span.table_masks != env.table_masks ||
                span.set1 != env.bindless_set || span.set2 != env.ready_set ||
                (ScaleKeyEnabled() &&
                 (span.recorded_target_scale != effective_scale ||
                  span.recorded_cpass.scene_size != effective_scene_size)) ||
                (MotionKeyEnabled() &&
                 span.recorded_cpass.motion_param !=
                     (span.published != nullptr && span.published->motion_vectors
                          ? 0u
                          : env.ui_motion_param)) ||
                (span.has_in_place &&
                 (span.gpu_write_seq != live_source_version ||
                  (use_hw_vi && hw_vi.count > 0 && g_gpu_memory != nullptr &&
                   span.gpu_write_seq != vb_source_version))) ||
                ((span.has_mirror_ib || span.has_mirror_vb) && draw_has_mirror_vb &&
                 span.expected_valid_version != draw_mirror_valid_version)) {
                CloseSpan(ctx, CloseReason::EnvChange);
            }
        }
        if (!ctx.build.open) {
            if (!BeginSpan(ctx, *pub, formats, env, packet_addr, *effective)) {
                return reject_fate(ZeroAbInlineReason::RecOther);
            }
            ctx.build.span.expected_first_header =
                (3u << 30) | (((body_words - 1u) & 0x3FFFu) << 16) | (u32(op) << 8);
        }

        if (!ReserveSlot(ctx, slot)) {
            ReportDrawReject("limit", nullptr, stream, pub);
            CloseSpan(ctx, CloseReason::DrawReject);
            return reject_fate(ZeroAbInlineReason::RecOther);
        }
    }

    IndexSource index{};
    if (indexed) {
        const RecordProfScope bine_prof{ctx, RecordProf::ResolveIndex};
        if (!ResolveIndexCached(ctx, *effective, op, index_offset, index)) {
            g_count.spans_rejected_index.fetch_add(1, std::memory_order_relaxed);
            ReportDrawReject("index", nullptr, stream, pub);
            CloseSpan(ctx, CloseReason::DrawReject);
            return reject_fate(ZeroAbInlineReason::RecIndex);
        }
        RecordedSpan& span = ctx.build.span;
        if (index.is_mirror) {
            if (((span.has_mirror_ib || span.has_mirror_vb) &&
                 span.expected_valid_version != index.valid_version) ||
                (draw_has_mirror_vb && draw_mirror_valid_version != index.valid_version)) {
                CloseSpan(ctx, CloseReason::DrawReject);
                return reject_fate(ZeroAbInlineReason::RecOther);
            }
            span.has_mirror_ib = true;
            span.expected_valid_version = index.valid_version;
            if (ReportEnabled()) {
                NoteZeroAbGpuIbMirrorDraw();
            }
        } else {
            if (!span.has_in_place && g_gpu_memory != nullptr) {
                if (use_hw_vi && hw_vi.count > 0 &&
                    g_gpu_memory->SourceVersion() != vb_source_version) {
                    CloseSpan(ctx, CloseReason::DrawReject);
                    return reject_fate(ZeroAbInlineReason::RecOther);
                }
                span.gpu_write_seq = g_gpu_memory->SourceVersion();
            }
            if (!vbib_fast || index.va != ctx.build.last_noted_ib_va ||
                index.byte_size != ctx.build.last_noted_ib_size) {
                NoteSpanIndexRange(span.in_place_ranges, index.va, index.byte_size,
                                   g_gpu_memory->BlockShift());
                if (GpuVbIbEnabled() || ReportEnabled()) {
                    NoteSpanByteRange(span.exact_ib_ranges, index.va, index.byte_size);
                }
                if (vbib_fast) {
                    ctx.build.last_noted_ib_va = index.va;
                    ctx.build.last_noted_ib_size = index.byte_size;
                }
            }
        }
    }

    if (!BeginSecondary(ctx)) {
        CloseSpan(ctx, CloseReason::DrawReject);
        return reject_fate(ZeroAbInlineReason::RecOther);
    }
    const Pipeline* const draw_pipeline = use_pulled_twin ? pub->twin_pipeline : pub->pipeline;
    const bool host_ord8_fail = !HostPrepV2Enabled() && active_host_indices->ordinal_overflow;
    const bool host_eligible =
        HostPrepEnabled() && (!pub->multistage || HostPrepMultiEnabled()) &&
        g_buffer_cache != nullptr &&
        active_host_indices->CanHostPrep(HostPrepV2Enabled()) && draw_pipeline != nullptr;
    const u64 cur_snapshot = host_eligible ? V2Ready::ResolveSnapshot(*g_buffer_cache) : 0;
    const u64 cur_inv = host_eligible ? V2Ready::InvalidationEpoch() : 0;
    if (HostPrepV2Enabled() && !ShaderV2::ReadyGpuFlatPrepVerify() &&
        ctx.build.slots.NeedsHostPrepSplit(host_eligible, cur_snapshot, cur_inv, env.table_epoch,
                                            env.ready_set)) {
        if (!SplitHostPrepChunk(ctx, slot)) {
            ReportDrawReject("limit", nullptr, stream, pub);
            CloseSpan(ctx, CloseReason::DrawReject);
            return reject_fate(ZeroAbInlineReason::RecOther);
        }
    }
    u32 row = slot;
    if (pub->multistage && !ReserveMultiRow(slot, row)) {
        CloseSpan(ctx, CloseReason::DrawReject);
        return reject_fate(ZeroAbInlineReason::RecMultistageRow);
    }
    vk::CommandBuffer cmd = ctx.build.cmdbuf;
    const vk::PipelineLayout layout = env.ready_layout;

    {
        const RecordProfScope bine_prep{ctx, RecordProf::PrepRow};
        Shader::AbiV2::ReadyGpuPrepInput* input = InputPtr(slot);
        if (input == nullptr) {
            CloseSpan(ctx, CloseReason::DrawReject);
            return reject_fate(ZeroAbInlineReason::RecOther);
        }
        // BB_GAME_VK_DIRECT_PREP_NO_ZERO: the arena is zeroed once at allocation and only this
        // recorder writes an input record, so the unused fields (flags, aux user data, verify
        // row) are still zero; the classic path re-zeroes the whole 384-byte record per draw.
        FillReadyPrepInputFromRegs(*effective, use_pulled_twin ? pub->twin_plan_id : pub->plan_id,
                                   row, env.table_epoch, env.table_masks, env.page_shift,
                                   !PrepNoZeroEnabled(), *input);

        if (HostPrepEnabled()) {
            const bool verify_prep = ShaderV2::ReadyGpuFlatPrepVerify();
            const bool nested_srt = ShaderV2::ReadyNestedSrtWanted();
            const bool draw_cache_opt = DrawCacheOptEnabled();
            const auto finish_host_row = [&](auto& dst, u64 verify_base_bda, u32 verify_index,
                                             u32 row_bytes) {
                if (draw_cache_opt) {
                    const std::size_t n_vs = std::min(vs_ud.size(), dst.vs_ud.size());
                    std::copy_n(vs_ud.begin(), n_vs, dst.vs_ud.begin());
                    if (n_vs < dst.vs_ud.size()) {
                        std::fill(dst.vs_ud.begin() + n_vs, dst.vs_ud.end(), 0u);
                    }
                    const std::size_t n_ps = std::min(ps_ud.size(), dst.ps_ud.size());
                    std::copy_n(ps_ud.begin(), n_ps, dst.ps_ud.begin());
                    if (n_ps < dst.ps_ud.size()) {
                        std::fill(dst.ps_ud.begin() + n_ps, dst.ps_ud.end(), 0u);
                    }
                    dst.motion_param = 0;
                } else {
                    std::copy_n(vs_ud.begin(), std::min(vs_ud.size(), dst.vs_ud.size()),
                                dst.vs_ud.begin());
                    std::copy_n(ps_ud.begin(), std::min(ps_ud.size(), dst.ps_ud.size()),
                                dst.ps_ud.begin());
                }
                for (u32 i = 0; i < dst.image_index.size(); ++i) {
                    dst.image_index[i] = u32(active_host_indices->images[i * 2]) |
                                         (u32(active_host_indices->images[i * 2 + 1]) << 16);
                    dst.sampler_index[i] = u32(active_host_indices->samplers[i * 2]) |
                                           (u32(active_host_indices->samplers[i * 2 + 1]) << 16);
                }
                if (verify_prep) {
                    const u64 ref_bda = verify_base_bda + u64(verify_index) * row_bytes;
                    input->flags |= Shader::AbiV2::ReadyGpuPrepInputVerify;
                    input->verify_row_bda_lo = u32(ref_bda);
                    input->verify_row_bda_hi = u32(ref_bda >> 32);
                } else if (ctx.build.slots.used == 0) {
                    ctx.build.slots.host_ok = true;
                    ctx.build.slots.host_resolve_snapshot = cur_snapshot;
                    ctx.build.slots.host_inv_epoch = cur_inv;
                    ctx.build.slots.host_table_epoch = env.table_epoch;
                    ctx.build.slots.host_ready_set = env.ready_set;
                } else if (ctx.build.slots.host_resolve_snapshot != cur_snapshot ||
                           ctx.build.slots.host_inv_epoch != cur_inv ||
                           ctx.build.slots.host_table_epoch != env.table_epoch ||
                           ctx.build.slots.host_ready_set != env.ready_set) {
                    ctx.build.slots.host_ok = false;
                    g_count.hp_fail_snap.fetch_add(1, std::memory_order_relaxed);
                }
            };
            bool filled = false;
            if (pub->multistage) {
                Shader::AbiV2::ReadyGpuMultiDrawRow* const dst_multi =
                    verify_prep ? MultiVerifyRowPtr(row) : MultiRowPtr(row);
                if (host_eligible && dst_multi != nullptr) {
                    const bool typed_hw = ShaderV2::ReadyTypedHwWanted();
                    const u32 multi_row_bytes =
                        Shader::AbiV2::ReadyGpuRowBytes(true, nested_srt);
                    std::span<Shader::AbiV2::ReadyFlatPullAttr> pull;
                    if (typed_hw) {
                        pull = dst_multi->pull;
                    }
                    Shader::AbiV2::ReadyFlatExtArgs* ext =
                        nested_srt ? reinterpret_cast<Shader::AbiV2::ReadyFlatExtArgs*>(
                                         reinterpret_cast<u8*>(dst_multi) +
                                         Shader::AbiV2::ReadyGpuRowExtOffset(true))
                                   : nullptr;
                    if (draw_cache_opt) {
                        if (typed_hw || verify_prep) {
                            dst_multi->pull.fill({});
                        }
                        if (ext != nullptr) {
                            std::memset(ext, 0, sizeof(*ext));
                        }
                    } else {
                        std::memset(dst_multi, 0, multi_row_bytes);
                    }
                    V2Ready::AuxIndexBlock aux_index{};
                    for (u32 a = 0; a < Shader::AbiV2::ReadyAuxStageCount; ++a) {
                        for (u32 i = 0; i < 4; ++i) {
                            aux_index.aux[a].image[i] =
                                u32(active_host_indices->aux_images[a][i * 2]) |
                                (u32(active_host_indices->aux_images[a][i * 2 + 1]) << 16);
                            aux_index.aux[a].sampler[i] =
                                u32(active_host_indices->aux_samplers[a][i * 2]) |
                                (u32(active_host_indices->aux_samplers[a][i * 2 + 1]) << 16);
                        }
                    }
                    (void)V2Ready::BuildMultiStageFlatRow(
                        *g_buffer_cache, *draw_pipeline, vs_ud, ps_ud, hs_ud, ds_ud, gs_ud,
                        aux_index, dst_multi->flat, pull, false, ext);
                    finish_host_row(*dst_multi, MultiVerifyRowsBaseBda(), row, multi_row_bytes);
                    filled = true;
                }
            } else {
                Shader::AbiV2::ReadyGpuDrawRow* const dst_row =
                    verify_prep ? VerifyRowPtr(slot) : RowPtr(slot);
                if (host_eligible && dst_row != nullptr) {
                    const bool typed_hw = ShaderV2::ReadyTypedHwWanted();
                    const u32 row_bytes = Shader::AbiV2::ReadyGpuRowBytes(false, nested_srt);
                    std::span<Shader::AbiV2::ReadyFlatPullAttr> pull;
                    if (typed_hw) {
                        pull = dst_row->pull;
                    }
                    Shader::AbiV2::ReadyFlatExtArgs* ext =
                        nested_srt ? reinterpret_cast<Shader::AbiV2::ReadyFlatExtArgs*>(
                                         reinterpret_cast<u8*>(dst_row) +
                                         Shader::AbiV2::ReadyGpuRowExtOffset(false))
                                   : nullptr;
                    if (draw_cache_opt) {
                        if (typed_hw || verify_prep) {
                            dst_row->pull.fill({});
                        }
                        if (ext != nullptr) {
                            std::memset(ext, 0, sizeof(*ext));
                        }
                    } else {
                        std::memset(dst_row, 0, row_bytes);
                    }
                    (void)V2Ready::BuildFlatRow(*g_buffer_cache, *draw_pipeline, vs_ud, ps_ud,
                                                dst_row->flat, pull, false, ext);
                    finish_host_row(*dst_row, VerifyRowsBaseBda(), slot, row_bytes);
                    filled = true;
                }
            }
            if (!filled) {
                if (pub->multistage && !HostPrepMultiEnabled()) {
                    g_count.hp_fail_multi.fetch_add(1, std::memory_order_relaxed);
                } else if (active_host_indices->has_storage_image) {
                    g_count.hp_fail_storage.fetch_add(1, std::memory_order_relaxed);
                } else if (active_host_indices->has_pending) {
                    g_count.hp_fail_pending.fetch_add(1, std::memory_order_relaxed);
                } else if (host_ord8_fail) {
                    g_count.hp_fail_ord8.fetch_add(1, std::memory_order_relaxed);
                } else if (pub->multistage) {
                    g_count.hp_fail_multi.fetch_add(1, std::memory_order_relaxed);
                }
                if (verify_prep) {
                    input->flags &= ~Shader::AbiV2::ReadyGpuPrepInputVerify;
                }
                ctx.build.slots.host_ok = false;
            }
        }

        // BB_V2_READY_WRITE_WAIT: the span runs in a later submission than this recording, so its
        // draws are logged when the GPU thread flushes it (with the tick that carries it). Keep the
        // pipeline and the exact user data the row carries: the read ranges are resolved from them.
        if (Vulkan::V2ReadyReads::RangesWanted() && draw_pipeline != nullptr) {
            RecordedSpan& span = ctx.build.span;
            ReadyDrawReads reads;
            reads.pipeline = draw_pipeline;
            std::copy_n(input->vs_ud.begin(), reads.vs_ud.size(), reads.vs_ud.begin());
            std::copy_n(input->ps_ud.begin(), reads.ps_ud.size(), reads.ps_ud.begin());
            const u32 read_idx = u32(span.ready_reads.size());
            span.ready_reads.push_back(reads);
            if (V2ReadyCeRing::Enabled()) {
                for (const Shader::Info* stage : draw_pipeline->GetStages()) {
                    if (stage == nullptr) {
                        continue;
                    }
                    const u32 st = u32(stage->sw_stage);
                    const u16 mask = draw_pipeline->ReadyConstOnlyRootMask(st);
                    std::span<const u32> ud;
                    switch (stage->sw_stage) {
                    case Shader::SwStage::Vertex: ud = input->vs_ud; break;
                    case Shader::SwStage::Fragment: ud = input->ps_ud; break;
                    case Shader::SwStage::TessellationControl:
                        ud = input->aux_ud[Shader::AbiV2::ReadyAuxSlotHull];
                        break;
                    case Shader::SwStage::TessellationEval:
                        ud = input->aux_ud[Shader::AbiV2::ReadyAuxSlotDomain];
                        break;
                    case Shader::SwStage::Geometry:
                        ud = input->aux_ud[Shader::AbiV2::ReadyAuxSlotGeometry];
                        break;
                    default: break;
                    }
                    if (mask != 0 && !ud.empty() &&
                        V2Ready::StageTouchesCe(mask, ud, draw_pipeline->ReadyRootBytes(st))) {
                        span.ce_draws.push_back({slot, read_idx});
                        V2ReadyCeRing::NoteRecorderCeDraw();
                        break;
                    }
                }
            }
        }
    }

    const RecordProfScope bine_vk_prof{ctx, RecordProf::VkRecord};
    const vk::Pipeline handle = use_pulled_twin ? pub->twin_handle : pub->handle;
    Shader::AbiV2::ReadyCompactPassPush cur_cpass = ctx.build.last_cpass;
    FillPassTransform(*effective, effective_scale.data(), cur_cpass);
    cur_cpass.motion_param = pub->motion_vectors ? 0u : env.ui_motion_param;
    const u64 draw_rows = pub->multistage ? MultiRowsBaseBda() : RowsBaseBda();
    cur_cpass.rows_base_bda_lo = u32(draw_rows);
    cur_cpass.rows_base_bda_hi = u32(draw_rows >> 32);
    const u64 dynamic_hash = seed_cache_hit ? seed_dynamic_hash : [&] {
        const RecordProfScope bine_prof{ctx, RecordProf::HashDynamic};
        return HashDynamicBaseState(*effective);
    }();
    if (DrawCacheEnabled()) {
        if (!self_contained && !seed_cache_hit) {
            ctx.last_seeded_pub = pub;
            ctx.last_seeded_serial = stream.serial;
            ctx.last_seeded_static_version = stream.static_regs_version;
            ctx.last_seeded_dynamic_version = stream.dynamic_version;
            ctx.last_dynamic_hash = dynamic_hash;
            if (draw_cache_hit && draw_cache_slot != nullptr) {
                draw_cache_slot->dynamic_hash = dynamic_hash;
                draw_cache_slot->dynamic_version = stream.dynamic_version;
                draw_cache_slot->dynamic_serial = stream.serial;
            }
        }
        if (!draw_cache_hit && !GateFilterEnabled()) {
            const ProgramWitness* const vs_w = FindProgramWitness(pub->vs_pgm_addr);
            const ProgramWitness* const ps_w = FindProgramWitness(pub->ps_pgm_addr);
            const ProgramWitness* const hs_w = FindProgramWitness(pub->hs_pgm_addr);
            const ProgramWitness* const ds_w = FindProgramWitness(pub->ds_pgm_addr);
            const ProgramWitness* const gs_w = FindProgramWitness(pub->gs_pgm_addr);
            const FetchWitness* const fetch_w =
                fetch_addr != 0 ? FindFetchWitness(fetch_addr) : nullptr;
            const u64 store_dir_gen =
                seed_generation != 0 ? seed_generation : DirectoryGeneration();
            ctx.draw_cache->witness_memo.Store(vs, ps, hs, ds, gs, fetch_addr, store_dir_gen,
                                               vs_w, ps_w, hs_w, ds_w, gs_w, fetch_w);
            const bool host_cache_ok =
                !HostPrepEnabled() ||
                (DrawCacheOptEnabled() ? active_host_indices->CanCacheInDrawCache()
                                       : (active_host_indices->has_storage_image ||
                                          active_host_indices->CanHostPrep(HostPrepV2Enabled())));
            if (!draw_res_tags.overflow && host_cache_ok) {
                u64 mat_hash = draw_cache_key.material_hash;
                if (draw_cache_key_ready ||
                    ComputeMaterialDescriptorHash(fetch_w, vs_w, ps_w, hs_w, ds_w, gs_w, vs_ud,
                                                  ps_ud, hs_ud, ds_ud, gs_ud, mat_hash)) {
                    if (!draw_cache_key_ready) {
                        draw_cache_key.vs = vs;
                        draw_cache_key.ps = ps;
                        draw_cache_key.hs = hs;
                        draw_cache_key.ds = ds;
                        draw_cache_key.gs = gs;
                        draw_cache_key.fetch_addr = fetch_addr;
                        draw_cache_key.material_hash = mat_hash;
                        draw_cache_key.motion_class = u8(motion_class);
                        draw_cache_key.motion_draw = motion_draw;
                        draw_cache_key.instanced = stream.shadow.num_instances.NumInstances() > 1;
                        draw_cache_key.self_contained = self_contained;
                        draw_cache_key.scene_mip_bias_active = env.scene_mip_bias_active;
                        draw_cache_set = DrawCache::SetIndex(draw_cache_key, ctx.draw_cache->num_sets);
                    }
                    auto set = ctx.draw_cache->SetAt(draw_cache_set);
                    const u32 num_ways = ctx.draw_cache->num_ways;
                    if (draw_cache_slot == nullptr) {
                        for (u32 w = 0; w < num_ways; ++w) {
                            if (!set[w].valid || set[w].lru == 0) {
                                draw_cache_slot = &set[w];
                                break;
                            }
                        }
                        if (draw_cache_slot == nullptr) {
                            draw_cache_slot = &set[0];
                        }
                    }
                    DrawCache::Entry& e = *draw_cache_slot;
                    const u8 old_lru = e.valid ? e.lru : 0;
                    e.key = draw_cache_key;
                    e.effective_motion_class = u8(effective_motion_class);
                    e.stream_serial = stream.serial;
                    e.static_regs_version = stream.static_regs_version;
                    e.directory_generation = store_dir_gen;
                    e.res_epoch = CaptureResEpoch();
                    e.res_tags = draw_res_tags;
                    if (HostPrepEnabled()) {
                        e.host_indices = host_indices;
                    }
                    e.pub = pub;
                    e.formats = pub->formats;
                    e.draw_ready_req_seq = draw_ready_req_seq;
                    e.verify_images = verify_draw.images;
                    e.verify_samplers = verify_draw.samplers;
                    e.verify_res_key_hash = verify_draw.res_key_hash;
                    e.dynamic_hash = dynamic_hash;
                    e.dynamic_version = stream.dynamic_version;
                    e.dynamic_serial = stream.serial;
                    for (u32 w = 0; w < num_ways; ++w) {
                        if (&set[w] != &e && set[w].lru > old_lru) {
                            --set[w].lru;
                        }
                    }
                    e.lru = u8(num_ways - 1);
                    e.valid = true;
                }
            }
        }
    }
    const bool emit_empty_vi = !use_hw_vi || hw_vi.count == 0;
    const u64 vi_hash = (use_hw_vi && hw_vi.count > 0) ? HashHwVertexInput(hw_vi) : 0;
    const u32 instances = effective->num_instances.NumInstances();
    u32 first_vertex = effective->index_offset;
    u32 first_instance = 0;
    {
        const s32 base_vertex_sgpr = pub->fetch_vertex_offset_sgpr;
        const s32 base_instance_sgpr = pub->fetch_instance_offset_sgpr;
        if (first_vertex == 0 && base_vertex_sgpr >= 0 &&
            base_vertex_sgpr < s32(eff_vs_ud.size())) {
            first_vertex = eff_vs_ud[base_vertex_sgpr];
            if (first_vertex != 0) {
                BB_GVK_INC(ctx, draw_base_vertex);
            }
        }
        if (base_instance_sgpr >= 0 && base_instance_sgpr < s32(eff_vs_ud.size())) {
            first_instance = eff_vs_ud[base_instance_sgpr];
            if (first_instance != 0) {
                BB_GVK_INC(ctx, draw_base_instance);
            }
        }
    }
    const u32 count = effective->num_indices;
    if (MotionDynamicEnabled() && effective_motion_class == MotionClass::Dynamic &&
        pub->pipeline != nullptr) {
        DynamicMotionDraw dyn{};
        dyn.slot = slot;
        dyn.pipeline = pub->pipeline;
        dyn.index_addr = indexed ? index.va : 0;
        dyn.count = count;
        dyn.instances = instances;
        dyn.first_vertex = s32(first_vertex);
        dyn.first_instance = first_instance;
        dyn.index_size =
            indexed ? (index.type == vk::IndexType::eUint16 ? u8(2) : u8(4)) : u8(0);
        dyn.primitive_restart = effective->enable_primitive_restart != 0;
        std::copy_n(eff_vs_ud.begin(), std::min<std::size_t>(eff_vs_ud.size(), dyn.vs_ud.size()),
                    dyn.vs_ud.begin());
        ctx.build.span.dynamic_motion.push_back(dyn);
    }
    {
        const RecordProfScope bine_vk_calls{ctx, RecordProf::VkCalls};
        if (ctx.build.last_pipeline != handle) {
            cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, handle);
            ctx.build.last_pipeline = handle;
        }
        if (std::memcmp(&cur_cpass, &ctx.build.last_cpass, sizeof(cur_cpass)) != 0) {
            cmd.pushConstants(layout, AllGraphicsStageBits, 0, sizeof(cur_cpass), &cur_cpass);
            ctx.build.last_cpass = cur_cpass;
        }
        if (DynDiffEnabled()) {
            if (!ctx.build.dyn_state.valid || ctx.build.last_dynamic_hash != dynamic_hash) {
                EmitDynamicStateDiff(cmd, *effective, effective_scale.data(), env.caps,
                                     pub->write_masks.data(), emit_empty_vi, ctx.build.dyn_state);
                ctx.build.last_dynamic_hash = dynamic_hash;
            } else {
                if (env.caps.color_write_mask &&
                    (!ctx.build.dyn_state.has_write_masks ||
                     std::memcmp(ctx.build.dyn_state.write_masks.data(), pub->write_masks.data(),
                                 sizeof(ctx.build.dyn_state.write_masks)) != 0)) {
                    cmd.setColorWriteMaskEXT(0, Gcn::NUM_COLOR_BUFFERS, pub->write_masks.data());
                    ctx.build.dyn_state.write_masks = pub->write_masks;
                    ctx.build.dyn_state.has_write_masks = true;
                }
                if (emit_empty_vi && env.caps.dynamic_vertex_input &&
                    ctx.build.dyn_state.vertex_input_mode !=
                        EmittedDynamicState::VertexInputMode::Empty) {
                    cmd.setVertexInputEXT({}, {});
                    ctx.build.dyn_state.vertex_input_mode =
                        EmittedDynamicState::VertexInputMode::Empty;
                }
            }
        } else if (ctx.build.last_dynamic_hash != dynamic_hash) {
            EmitDynamicState(cmd, *effective, effective_scale.data(), env.caps,
                             pub->write_masks.data(), emit_empty_vi);
            ctx.build.last_dynamic_hash = dynamic_hash;
            ctx.build.last_write_masks = pub->write_masks;
            ctx.build.has_last_write_masks = true;
            if (emit_empty_vi) {
                ctx.build.has_last_vertex_input = false;
            }
        } else {
            if (env.caps.color_write_mask &&
                (!ctx.build.has_last_write_masks ||
                 std::memcmp(ctx.build.last_write_masks.data(), pub->write_masks.data(),
                             sizeof(ctx.build.last_write_masks)) != 0)) {
                cmd.setColorWriteMaskEXT(0, Gcn::NUM_COLOR_BUFFERS, pub->write_masks.data());
                ctx.build.last_write_masks = pub->write_masks;
                ctx.build.has_last_write_masks = true;
            }
            if (emit_empty_vi && ctx.build.has_last_vertex_input && env.caps.dynamic_vertex_input) {
                cmd.setVertexInputEXT({}, {});
                ctx.build.has_last_vertex_input = false;
            }
        }
        if (use_hw_vi && hw_vi.count > 0) {
            const bool need_hw_vi =
                DynDiffEnabled()
                    ? (ctx.build.dyn_state.vertex_input_mode !=
                           EmittedDynamicState::VertexInputMode::Hw ||
                       ctx.build.last_vertex_input_hash != vi_hash)
                    : (!ctx.build.has_last_vertex_input ||
                       ctx.build.last_vertex_input_hash != vi_hash);
            if (need_hw_vi) {
                cmd.setVertexInputEXT(hw_vi.count, hw_vi.bindings.data(), hw_vi.count,
                                      hw_vi.attrs.data());
                ctx.build.last_vertex_input_hash = vi_hash;
                if (DynDiffEnabled()) {
                    ctx.build.dyn_state.vertex_input_mode =
                        EmittedDynamicState::VertexInputMode::Hw;
                } else {
                    ctx.build.has_last_vertex_input = true;
                }
            }
            bool vb_same = ctx.build.last_vb_count == hw_vi.count;
            if (vb_same) {
                for (u32 i = 0; i < hw_vi.count; ++i) {
                    if (ctx.build.last_vb_buffers[i] != hw_vb_buffers[i] ||
                        ctx.build.last_vb_offsets[i] != hw_vb_offsets[i] ||
                        ctx.build.last_vb_sizes[i] != hw_vb_sizes[i]) {
                        vb_same = false;
                        break;
                    }
                }
            }
            if (!vb_same) {
                cmd.bindVertexBuffers2(0, hw_vi.count, hw_vb_buffers.data(), hw_vb_offsets.data(),
                                       hw_vb_sizes.data(), nullptr);
                std::copy_n(hw_vb_buffers.data(), hw_vi.count, ctx.build.last_vb_buffers.data());
                std::copy_n(hw_vb_offsets.data(), hw_vi.count, ctx.build.last_vb_offsets.data());
                std::copy_n(hw_vb_sizes.data(), hw_vi.count, ctx.build.last_vb_sizes.data());
                ctx.build.last_vb_count = hw_vi.count;
            }
        }
        cmd.pushConstants(layout, AllGraphicsStageBits, Shader::AbiV2::ReadyCompactDrawIdOffset,
                          sizeof(u32), &row);
        if (indexed) {
            if (!PrepReuseEnabled() || !ctx.build.has_last_index ||
                ctx.build.last_index_buffer != index.buffer ||
                ctx.build.last_index_offset != index.offset ||
                ctx.build.last_index_type != index.type) {
                cmd.bindIndexBuffer(index.buffer, index.offset, index.type);
                ctx.build.last_index_buffer = index.buffer;
                ctx.build.last_index_offset = index.offset;
                ctx.build.last_index_type = index.type;
                ctx.build.has_last_index = true;
            }
            cmd.drawIndexed(count, instances, index.first_index, s32(first_vertex),
                            first_instance);
        } else {
            cmd.draw(count, instances, first_vertex, first_instance);
        }
    }

    ctx.build.slots.Advance();
    RecordedSpan& span = ctx.build.span;
    ++span.draws;
    if (ReportEnabled()) {
        span.draw_addrs.push_back(packet_addr);
        NoteDrawFate(packet_addr, ZeroAbInlineReason::SpanNotTaken);
    }
    span.ready_req_seq = std::max(span.ready_req_seq, draw_ready_req_seq);
    // The inline path reports every single-target draw to the temporal upscaler before its pass
    // begins (Rasterizer::NoteUpscalerDraw). The span's draws are executed in place of that walk,
    // so capture what the hook reads and let the executor replay it in draw order.
    if (pub->pipeline != nullptr &&
        std::popcount(pub->pipeline->GetGraphicsKey().mrt_mask) == 1) {
        SpanUpscalerDraw note;
        note.pipeline = pub->pipeline;
        const auto& vp = effective->viewports[0];
        note.native_viewport = UiComposition::NativeViewport(vp.xscale * 2, vp.yscale * 2);
        span.upscaler_draws.push_back(note);
    }
    if (VerifyMode()) {
        // Per-draw entries: a continuing secondary may bind several pipelines, so VerifyPipeline
        // must compare each draw's selection with the handle its own recorded draw bound, and the
        // diagnostic needs that draw's resource summary. The catalog entry's handle is the pulled
        // twin the secondary binds; the draw's own selection is the entry's source pipeline.
        verify_draw.handle = pub->source_handle ? pub->source_handle : handle;
        verify_draw.entry = pub;
        verify_draw.first_vertex = first_vertex;
        verify_draw.first_instance = first_instance;
        verify_draw.index_offset = index_offset;
        span.draw_pipelines.push_back(verify_draw);
    }
    span.dwords = u32((packet_addr + u64(1u + body_words) * 4 - span.start_addr) / 4);
    span.end_cmdptr = packet_addr + u64(1u + body_words) * 4;
    bool has_hw_vb = false;
    if (use_hw_vi && hw_vi.count > 0 && g_gpu_memory != nullptr) {
        const u32 block_shift = g_gpu_memory->BlockShift();
        if (vbib_fast && !draw_has_mirror_vb) {
            for (u32 m = 0; m < vb_merged_count; ++m) {
                const u64 va = vb_merged_ranges[m].begin;
                const u64 end = vb_merged_ranges[m].end;
                const u64 size = end - va;
                if (!span.has_in_place && !has_hw_vb && (!indexed || index.is_mirror)) {
                    span.gpu_write_seq = vb_source_version;
                }
                if (va != ctx.build.last_noted_vb_begin || end != ctx.build.last_noted_vb_end) {
                    NoteSpanIndexRange(span.in_place_ranges, va, size, block_shift);
                    if (GpuVbIbEnabled() || ReportEnabled()) {
                        NoteSpanByteRange(span.exact_vb_ranges, va, size);
                    }
                    ctx.build.last_noted_vb_begin = va;
                    ctx.build.last_noted_vb_end = end;
                }
                if (HwVfetchTwinEnabled() || ReportEnabled()) {
                    const u64 first_block = va >> block_shift;
                    const u64 last_byte = (size - 1 > ~u64{0} - va) ? ~u64{0} : (va + size - 1);
                    const u64 last_block = last_byte >> block_shift;
                    const u64 end_block = last_block == ~u64{0} ? ~u64{0} : last_block + 1;
                    if (pub != ctx.build.last_hw_vb_pub ||
                        first_block != ctx.build.last_hw_vb_first_block ||
                        end_block != ctx.build.last_hw_vb_end_block) {
                        bool covered = false;
                        for (RecordedSpan::SpanHwVbPub& item : span.hw_vb_pubs) {
                            if (item.pub == pub && first_block <= item.end_block &&
                                item.first_block <= end_block) {
                                item.first_block = std::min(item.first_block, first_block);
                                item.end_block = std::max(item.end_block, end_block);
                                covered = true;
                                break;
                            }
                        }
                        if (!covered) {
                            span.hw_vb_pubs.push_back({pub, first_block, end_block});
                        }
                        ctx.build.last_hw_vb_pub = pub;
                        ctx.build.last_hw_vb_first_block = first_block;
                        ctx.build.last_hw_vb_end_block = end_block;
                    }
                }
                has_hw_vb = true;
            }
        } else {
            for (u32 i = 0; i < hw_vi.count; ++i) {
                if (hw_vb_is_mirror[i]) {
                    continue;
                }
                const u64 va = hw_vi.vas[i];
                const u64 size = hw_vi.sizes[i];
                if (va != 0 && size != 0) {
                    if (!span.has_in_place && !has_hw_vb && (!indexed || index.is_mirror)) {
                        span.gpu_write_seq = vb_source_version;
                    }
                    NoteSpanIndexRange(span.in_place_ranges, va, size, block_shift);
                    if (GpuVbIbEnabled() || ReportEnabled()) {
                        NoteSpanByteRange(span.exact_vb_ranges, va, size);
                    }
                    if (HwVfetchTwinEnabled() || ReportEnabled()) {
                        const u64 first_block = va >> block_shift;
                        const u64 last_byte =
                            (size - 1 > ~u64{0} - va) ? ~u64{0} : (va + size - 1);
                        const u64 last_block = last_byte >> block_shift;
                        const u64 end_block = last_block == ~u64{0} ? ~u64{0} : last_block + 1;
                        bool covered = false;
                        for (RecordedSpan::SpanHwVbPub& item : span.hw_vb_pubs) {
                            if (item.pub == pub && first_block <= item.end_block &&
                                item.first_block <= end_block) {
                                item.first_block = std::min(item.first_block, first_block);
                                item.end_block = std::max(item.end_block, end_block);
                                covered = true;
                                break;
                            }
                        }
                        if (!covered) {
                            span.hw_vb_pubs.push_back({pub, first_block, end_block});
                        }
                    }
                    has_hw_vb = true;
                }
            }
        }
    }
    if (draw_has_mirror_vb) {
        span.has_mirror_vb = true;
        span.expected_valid_version = draw_mirror_valid_version;
    }
    if (draw_has_vb_barrier) {
        span.has_vb_barrier = true;
    }
    span.has_in_place = span.has_in_place || (indexed && !index.is_mirror) || has_hw_vb;
    ctx.build.any_draw = true;
    stream.last_formats_hash = pub->formats_hash;
    stream.last_inherited_hash = span.expected_inherited_hash;
    // BB_GAME_VK_DIRECT_SEED_CACHE: a successfully recorded Path B draw leaves exactly the seed
    // this stream's version names. A cache hit keeps the entry it just used.
    if (SeedCacheEnabled() && !seed_cache_hit && effective == ctx.effective_regs.get()) {
        ctx.seed_cache.valid = true;
        ctx.seed_cache.serial = stream.serial;
        ctx.seed_cache.version = stream.seed_version;
        ctx.seed_cache.directory_generation = seed_generation;
        ctx.seed_cache.pub = pub;
        ctx.seed_cache.dynamic_hash = dynamic_hash;
        ctx.seed_cache.fetch_addr = fetch_addr;
        // The bit the cache guards is the chosen entry's, not the shadow's: a sliced stream may
        // have looked the variant up before its registers were seeded.
        ctx.seed_cache.motion = pub->motion_vectors != 0;
    }
    ++ctx.recorded_draws;
    return true;
}

bool RecordDraw(GameThreadCtx& ctx, const u32* packet, u32 body_words, u64 packet_addr) noexcept {
    const BbCp::Op op = BbCp::Header{packet[0]}.Opcode();
    // body[0] is VGT_DMA_MAX_SIZE and body[1] the draw's index offset (cp_graphics.cpp passes
    // body[1] to Rasterizer::Draw); reading body[0] resolved the index buffer max_size * stride
    // past its start and drew garbage for every D1-recorded static mesh.
    const u32 index_offset =
        op == BbCp::Op::DrawIndexOffset2 ? DrawIndexOffset2Offset(packet + 1, body_words) : 0;
    return RecordDrawCore(ctx, op, body_words, packet_addr, index_offset);
}

GameThreadCtx* CtxForThread() noexcept {
    // `t_ctx_owner` is only valid while the session is alive: RecorderShutdown destroys every
    // context after WaitIdle, so the shutdown flag must be checked before the pointer is
    // dereferenced. The shared_ptr keeps the context (and its mutex) alive through the hook even
    // if shutdown takes the registry entry in between.
    if (!g_initialized.load(std::memory_order_acquire) ||
        g_recorder_shutting_down.load(std::memory_order_acquire)) {
        return nullptr;
    }
    const u64 session = g_session.load(std::memory_order_acquire);
    GameThreadCtx* ctx = t_ctx_owner.get();
    if (ctx != nullptr && t_ctx_session == session &&
        !g_recorder_shutting_down.load(std::memory_order_acquire) &&
        ctx->live.load(std::memory_order_acquire)) {
        return ctx;
    }
    std::scoped_lock lock{g_registry_mutex};
    if (g_instance == nullptr || g_recorder_shutting_down.load(std::memory_order_acquire)) {
        return nullptr;
    }
    auto owned = std::make_shared<GameThreadCtx>();
    ctx = owned.get();
    owned->self = owned;
    const vk::CommandPoolCreateInfo pool_info{
        // Transient: every secondary is one-time submit and usually short-lived. Reset the
        // buffer (not the whole pool): reuse resets one buffer instead of a pool-wide barrier.
        .flags = vk::CommandPoolCreateFlagBits::eTransient |
                 vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
        .queueFamilyIndex = g_instance->GetGraphicsQueueFamilyIndex(),
    };
    auto created = g_instance->GetDevice().createCommandPoolUnique(pool_info);
    ctx->pool = std::move(created.value);
    // Template seeding starts from the CLEAR_STATE defaults; only snapshot-range words and the
    // per-draw registers are overwritten per draw.
    ctx->effective_regs = std::make_unique<Gcn::Regs>();
    ctx->effective_regs->SetDefaults();
    // A fresh stream starts from the CLEAR_STATE defaults with every word treated as seen (the
    // table creates it that way). The executor re-checks the inherited pass and dynamic state,
    // not the pipeline's static registers.
    g_registry.push_back(std::move(owned));
    t_ctx_owner = g_registry.back();
    t_ctx_session = g_session.load(std::memory_order_acquire);
    for (u32 i = 0; i < kRecordProfCount; ++i) {
        t_ctx_owner->prof_ns[i].store(0, std::memory_order_relaxed);
        t_ctx_owner->prof_calls[i].store(0, std::memory_order_relaxed);
    }
    return t_ctx_owner.get();
}

void WalkTo(GameThreadCtx& ctx, u64 cmdptr) noexcept;

/// Handles one walked packet. Returns false when the walk must stop (a discontinuity).
bool HandlePacket(GameThreadCtx& ctx, DcbStream& stream, u64 packet_addr, const u32* packet,
                  u32 body_words) noexcept {
    const BbCp::Op op = BbCp::Header{packet[0]}.Opcode();
    // A changed CB_TARGET_MASK channel mask is expressible inside a continuing secondary only
    // through the dynamic colour write mask; without it (or with BB_GAME_VK_DIRECT_TMASK_SPAN=0)
    // every target-mask write still splits the span.
    const bool tmask_dynamic = g_caps.color_write_mask && TmaskSpanEnabled();
    const bool tmask_in_pass = g_caps.color_write_mask && TmaskInPassEnabled();
    const bool smask_in_pass = SmaskInPassEnabled();
    const bool db_ctl_filter = DbCtlFilterEnabled();
    if (op == BbCp::Op::ClearState) {
        CloseSpan(ctx, CloseReason::ClearState);
        ApplyToShadow(stream, packet, body_words, op);
        return true;
    }
    if (op == BbCp::Op::DrawIndex2 || op == BbCp::Op::DrawIndexOffset2 ||
        op == BbCp::Op::DrawIndexAuto) {
        ++ctx.observed_draws;
        ctx.packet_words.clear();
        ApplyToShadow(stream, packet, body_words, op, &ctx.packet_words);
        if ((packet[0] & 1) != 0) {
            // A predicated draw: the command processor may skip it, so a secondary that always
            // draws cannot stand in for it.
            CloseSpan(ctx, CloseReason::DrawReject);
            return true;
        }
        // A draw at another address than the span's next word cannot be folded into this span:
        // the skipped packets would replay a run the walk never saw. Close up to what was
        // committed (the previous accepted draw) and let RecordDraw open a fresh span here.
        if (ctx.build.open &&
            packet_addr !=
                ctx.build.span.start_addr + u64(ctx.build.pending_dwords) * 4) {
            CloseSpanOther(ctx, OtherClose::NonContig);
        }
        if (!RecordDraw(ctx, packet, body_words, packet_addr)) {
            CloseSpan(ctx, CloseReason::DrawReject);
        } else if (ctx.build.open) {
            const RecordProfScope bine_delta{ctx, RecordProf::DeltaCommit};
            for (const u32 word : ctx.packet_words) {
                ctx.build.delta.RecordWrite(word, stream.shadow.reg_array[word]);
            }
            if (op == BbCp::Op::DrawIndex2) {
                // The other two draw packets do not write VGT_DMA_BASE.
                ctx.build.delta.NoteIndexBase(stream.shadow.index_base_address.Address<u64>());
            }
            ctx.build.delta.CommitDraw();
            const u32 draw_dwords = 1u + body_words;
            if (ctx.build.committed_dwords == 0) {
                // This draw opened the span at packet_addr. BeginSpan reset the digest, so the
                // base seed is exactly what a full run over [start_addr, ...) hashes.
                ctx.build.committed_first_word = packet[0];
                ctx.build.pending_hash =
                    HashPacketDwordsStep(kPacketHashInit, packet, draw_dwords);
                ctx.build.pending_dwords = draw_dwords;
            } else {
                ctx.build.pending_hash = HashPacketDwordsStep(ctx.build.pending_hash, packet,
                                                              draw_dwords);
                ctx.build.pending_dwords += draw_dwords;
            }
            ctx.build.committed_hash = ctx.build.pending_hash;
            ctx.build.committed_dwords = ctx.build.pending_dwords;
            ctx.build.committed_last_word = packet[draw_dwords - 1];
        }
        return true;
    }
    if (ctx.build.open && BreaksSpanForStream(stream, op, packet + 1, body_words,
                                              tmask_dynamic, db_ctl_filter, tmask_in_pass,
                                              smask_in_pass)) {
        if (ctx.build.span.draws != 0) {
            g_count.breaks_op_opcode[u8(op)].fetch_add(1, std::memory_order_relaxed);
            if (op == BbCp::Op::SetContextReg) {
                const s32 bucket =
                    BreaksSpanPassRangeBucket(stream, op, packet + 1, body_words, tmask_dynamic,
                                              db_ctl_filter, tmask_in_pass, smask_in_pass);
                if (bucket >= 0 && bucket < 7) {
                    g_count.breaks_pass_bucket[u32(bucket)].fetch_add(1,
                                                                      std::memory_order_relaxed);
                }
            }
            if (op == BbCp::Op::DmaData) {
                // A copy other than the ignored 0x3022C dummy destination ends an open span;
                // name it so an unexpected split is diagnosed without a debugger.
                static const bool report = bb_env_on("BB_GAME_VK_DIRECT_REPORT");
                static std::atomic<u32> printed_dma{0};
                if (report && printed_dma.fetch_add(1, std::memory_order_relaxed) < 4) {
                    const BbCp::DmaData dma =
                        BbCp::DmaData::From(packet + 1, body_words);
                    std::printf("Game VK direct: DMA_DATA breaks a span: %u words, dst %u, "
                                "src %u, dst_register %d, dst 0x%llx, bytes %u\n",
                                body_words, u32(dma.Dst()), u32(dma.Src()),
                                int(dma.DstRegister()), (unsigned long long)dma.DstAddress(),
                                dma.Bytes());
                }
            }
        }
        CloseSpan(ctx, CloseReason::BreaksOp);
    } else if (ctx.build.open && ctx.build.span.draws != 0 && db_ctl_filter) {
        // BB_PASS_BREAK_TRACE: name the packet the ordinary rule would have split on, so a run
        // with the filter on still tells what it kept. The second walk runs only while the trace
        // is on; the counters are diagnostic and never read on the hot path. Counted per packet
        // (a packet that changes both tolerated words counts once), not per actual span boundary.
        static const bool trace = bb_env_on("BB_PASS_BREAK_TRACE");
        if (trace &&
            BreaksSpanForStream(stream, op, packet + 1, body_words, tmask_dynamic, false)) {
            const s32 bucket = BreaksSpanPassRangeBucket(stream, op, packet + 1, body_words,
                                                         tmask_dynamic, false);
            if (bucket == 0) {
                g_count.breaks_prevented_db_ctl.fetch_add(1, std::memory_order_relaxed);
            } else if (bucket == 4) {
                g_count.breaks_prevented_cb_smask.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }
    if (ctx.build.open) {
        // The packet is inside the span when it sits exactly at the span's next word; it is
        // folded into the digest here, while the guest still owns it. Anything else belongs to
        // the GPU thread's own walk: close up to the last accepted draw.
        if (packet_addr != ctx.build.span.start_addr + u64(ctx.build.pending_dwords) * 4) {
            CloseSpanOther(ctx, OtherClose::NonContig);
        } else {
            const u32 count = 1u + body_words;
            ctx.build.pending_hash =
                HashPacketDwordsStep(ctx.build.pending_hash, packet, count);
            ctx.build.pending_dwords += count;
            if (op == BbCp::Op::SetContextReg && body_words >= 1 &&
                IsTargetHintReg(BbCp::Bank::Context + (packet[1] & 0xFFFF))) {
                // The skipped-span replay must emit this hint even when it does not hash the
                // packets; the flag is committed with the next accepted draw.
                ctx.build.delta.NoteTargetHintReg();
            }
        }
    }
    ctx.packet_words.clear();
    ApplyToShadow(stream, packet, body_words, op, &ctx.packet_words);
    if (ctx.build.open) {
        for (const u32 word : ctx.packet_words) {
            ctx.build.delta.RecordWrite(word, stream.shadow.reg_array[word]);
        }
        if (op == BbCp::Op::SetContextReg) {
            // An explicit VGT_DMA_BASE/HI write inside the span moves the 40-bit index base even
            // when neither draw packet follows before the next draw.
            for (const u32 word : ctx.packet_words) {
                if (word == BbCp::Reg::VgtDmaBaseHi || word == BbCp::Reg::VgtDmaBase) {
                    ctx.build.delta.NoteIndexBase(
                        stream.shadow.index_base_address.Address<u64>());
                    break;
                }
            }
        }
        switch (op) {
        case BbCp::Op::IndexBase:
            ctx.build.delta.NoteIndexBase(stream.shadow.index_base_address.Address<u64>());
            break;
        case BbCp::Op::IndexType:
            ctx.build.delta.NoteIndexType(u32(stream.shadow.index_buffer_type.index_type));
            break;
        case BbCp::Op::NumInstances:
            ctx.build.delta.NoteNumInstances(stream.shadow.num_instances.NumInstances());
            break;
        default:
            break;
        }
    }
    return true;
}

void WalkToStream(GameThreadCtx& ctx, DcbStream& stream, u64 cmdptr) noexcept {
    const RecordProfScope bine_prof{ctx, RecordProf::WalkTo};
    if (cmdptr == 0) {
        return;
    }
    bool is_active = (&stream == ctx.streams.active);
    if (stream.walk_lost) {
        stream.walk_lost = false;
        stream.walk_cursor = cmdptr;
        return;
    }
    if (stream.walk_cursor == 0 || cmdptr < stream.walk_cursor) {
        if (is_active) {
            CloseSpan(ctx, CloseReason::Rollover);
        }
        stream.walk_cursor = cmdptr;
        return;
    }
    const u32* at = reinterpret_cast<const u32*>(stream.walk_cursor);
    const u32* stop = reinterpret_cast<const u32*>(cmdptr);
    while (at < stop) {
        u32 body_words = 0;
        switch (ClassifyPacket(at, stop, body_words)) {
        case PacketClass::Filler:
            if (is_active && ctx.build.open) {
                if (reinterpret_cast<u64>(at) ==
                    ctx.build.span.start_addr + u64(ctx.build.pending_dwords) * 4) {
                    ctx.build.pending_hash =
                        HashPacketDwordsStep(ctx.build.pending_hash, at, 1);
                    ++ctx.build.pending_dwords;
                } else {
                    CloseSpanOther(ctx, OtherClose::NonContig);
                }
            }
            ++at;
            continue;
        case PacketClass::Packet: {
            const u64 packet_addr = reinterpret_cast<u64>(at);
            const BbCp::Op pkt_op = BbCp::Header{at[0]}.Opcode();
            if (&stream != ctx.streams.active) {
                if (pkt_op == BbCp::Op::DrawIndex2 || pkt_op == BbCp::Op::DrawIndexOffset2 ||
                    pkt_op == BbCp::Op::DrawIndexAuto) {
                    CloseSpanOther(ctx, OtherClose::DcbSwitch);
                    ctx.streams.Select(stream.dcb);
                    is_active = true;
                } else {
                    ApplyToShadow(stream, at, body_words, pkt_op);
                    at += 1 + body_words;
                    continue;
                }
            }
            if (!HandlePacket(ctx, stream, packet_addr, at, body_words)) {
                stream.walk_lost = true;
                stream.walk_cursor = reinterpret_cast<u64>(at);
                return;
            }
            at += 1 + body_words;
            continue;
        }
        case PacketClass::Invalid: {
            if (&stream == ctx.streams.active) {
                CloseSpanOther(ctx, OtherClose::Invalid);
            }
            static const bool report = bb_env_on("BB_GAME_VK_DIRECT_REPORT");
            static std::atomic<u32> printed_invalid{0};
            if (report && printed_invalid.fetch_add(1, std::memory_order_relaxed) < 4) {
                const u64 addr = reinterpret_cast<u64>(at);
                const u64 offset = (stream.walk_begin != 0 && addr >= stream.walk_begin)
                                       ? addr - stream.walk_begin
                                       : 0;
                std::printf("Game VK direct: invalid packet word %#010x at dcb %#llx + %#llx "
                            "(%lld dwords to cmdptr)\n",
                            *at, (unsigned long long)stream.dcb,
                            (unsigned long long)offset,
                            (long long)(stop - at));
            }
            stream.walk_cursor = cmdptr;
            return;
        }
        case PacketClass::Stop:
            break;
        }
        break;
    }
    stream.walk_cursor = reinterpret_cast<u64>(at);
}

void WalkTo(GameThreadCtx& ctx, u64 cmdptr) noexcept {
    WalkToStream(ctx, ctx.streams.Active(), cmdptr);
}

/// Reads the DCB's pointers (beginptr, endptr, cmdptr) the way the shim's observer does.
bool ReadDcb(u64 dcb_ptr, u64& beginptr, u64& endptr, u64& cmdptr) noexcept {
    if (dcb_ptr == 0 || (dcb_ptr & 7u) != 0) {
        return false;
    }
    std::memcpy(&beginptr, reinterpret_cast<const void*>(dcb_ptr + 0x00), sizeof(u64));
    std::memcpy(&endptr, reinterpret_cast<const void*>(dcb_ptr + 0x08), sizeof(u64));
    std::memcpy(&cmdptr, reinterpret_cast<const void*>(dcb_ptr + 0x10), sizeof(u64));
    return cmdptr != 0;
}

const char* ModeName() noexcept {
    switch (GetMode()) {
    case Mode::Verify: return "verify";
    case Mode::On: return "on";
    case Mode::Off: break;
    }
    return "off";
}

} // namespace

Mode GetMode() noexcept {
    static const Mode mode = [] {
        const char* value = bb_env("BB_GAME_VK_DIRECT");
        if (value == nullptr) {
            return Mode::Off;
        }
        if (std::strcmp(value, "1") == 0 || std::strcmp(value, "on") == 0 ||
            std::strcmp(value, "true") == 0) {
            return Mode::On;
        }
        if (std::strcmp(value, "verify") == 0) {
            return Mode::Verify;
        }
        return Mode::Off;
    }();
    return mode;
}

bool Enabled() noexcept {
    return GetMode() != Mode::Off;
}

bool VerifyMode() noexcept {
    return GetMode() == Mode::Verify;
}

bool ShadowSkipEnabled() noexcept {
    static const bool enabled = Enabled() && !bb_env_off("BB_GAME_VK_DIRECT_SHADOW_SKIP");
    return enabled;
}

bool OnDemandAdmitEnabled() noexcept {
    static const bool enabled = Enabled() && !bb_env_off("BB_GAME_VK_DIRECT_ON_DEMAND_ADMIT");
    return enabled;
}

bool ConsumeRecordedDrawForShadow(u64 packet_addr) noexcept {
    return ConsumeRecordedDraw(packet_addr);
}

bool ReportEnabled() noexcept {
    static const bool on = bb_env_on("BB_GAME_VK_DIRECT_REPORT");
    return Enabled() && on;
}

bool ZeroIndexEnabled() noexcept {
    static const bool on = bb_env_on("BB_GAME_VK_DIRECT_ZERO_INDEX");
    return on;
}

bool HwVfetchEnabled() noexcept {
    static const bool on = Enabled() && !bb_env_off("BB_GAME_VK_DIRECT_HW_VFETCH");
    return on;
}

bool HwVfetchTwinEnabled() noexcept {
    static const bool on = HwVfetchEnabled() && bb_env_on("BB_GAME_VK_DIRECT_HW_VFETCH_TWIN");
    return on;
}

void RecorderInitialize(const Instance& instance, Scheduler& scheduler,
                        BbLayer::GpuMemory* gpu_memory,
                        VideoCore::BufferCache* buffer_cache) {
    if (!Enabled()) {
        return;
    }
    if (g_initialized.load(std::memory_order_acquire)) {
        return;
    }
    g_spans = std::make_unique<std::array<SpanBucket, kSpanStripes>>();
    g_unbound_pages = std::make_unique<std::array<UnboundStripe, kUnboundPageStripes>>();
    g_frame_index.store(0, std::memory_order_relaxed);
    Initialize();
    g_instance = &instance;
    g_scheduler = &scheduler;
    g_gpu_memory = gpu_memory;
    g_buffer_cache = buffer_cache;
    g_caps = {};
    g_caps.max_viewport_width = instance.GetMaxViewportWidth();
    g_caps.max_viewport_height = instance.GetMaxViewportHeight();
    g_caps.max_vertex_stride = instance.GetMaxVertexInputBindingStride();
    g_caps.depth_range_unrestricted = instance.IsDepthRangeUnrestrictedSupported();
    g_caps.depth_bounds = instance.IsDepthBoundsSupported();
    g_caps.color_write_mask = instance.IsDynamicColorWriteMaskSupported();
    SetTmaskInPassSupported(g_caps.color_write_mask);
    g_caps.dynamic_vertex_input = instance.IsVertexInputDynamicState();
    g_caps.list_restart = instance.IsListRestartSupported();
    g_caps.patch_list_restart = instance.IsPatchListRestartSupported();
    g_caps.inherited_queries =
        InheritedQueriesEnabled() && instance.IsInheritedQueriesSupported();
    g_caps.occlusion_query_precise = instance.IsOcclusionQueryPrecise();
    g_caps.dynamic_depth_clip_enable = instance.IsDynamicDepthClipEnableSupported();
    g_caps.dynamic_depth_clip_negative_one_to_one =
        instance.IsDynamicDepthClipNegativeOneToOneSupported();
    g_caps.dynamic_depth_clamp_enable = instance.IsDynamicDepthClampEnableSupported();
    g_caps.depth_clip_enable = instance.IsDepthClipEnableSupported();
    SetDynamicDeviceCaps(g_caps);
    if (!PrepArenaInitialize(instance)) {
        Shutdown();
        g_unbound_pages.reset();
        g_spans.reset();
        return;
    }
    PrepArenaSetBufferCache(buffer_cache);
    if (!V2Ready::GpuFlatPrepUsable() || !V2Ready::GpuPrepAvailable()) {
        std::printf("Game VK direct: warning - V2 GPU flat prep unavailable (usable=%d, "
                    "prep=%d; plan IDs will be unavailable)\n",
                    int(V2Ready::GpuFlatPrepUsable()), int(V2Ready::GpuPrepAvailable()));
    }
    g_recorder_shutting_down.store(false, std::memory_order_relaxed);
    g_session.fetch_add(1, std::memory_order_acq_rel);
    g_initialized.store(true, std::memory_order_release);
    std::printf("Game VK direct: %s, prep + directory ready\n", ModeName());
}

/// The caller must guarantee that no game's GX or draw/recording thread enters a recorder hook:
/// WaitIdle below only drains the Vulkan queue, and a context is destroyed as soon as the map is
/// cleared (the draw pipe/post threads stop when their members are destroyed, after this call).
void RecorderShutdown() noexcept {
    if (!g_initialized.load(std::memory_order_acquire)) {
        return;
    }
    g_recorder_shutting_down.store(true, std::memory_order_release);
    g_initialized.store(false, std::memory_order_release);
    // Invalidates every thread's cached `t_ctx` before its context is destroyed.
    g_session.fetch_add(1, std::memory_order_acq_rel);
    if (g_instance != nullptr) {
        // Device-wide wait (as on swapchain recreation): every queue call takes QueueMutex.
        SubmitLock bine_queue_lock{QueueMutex(), "recorder.waitIdle"};
        (void)g_instance->GetDevice().waitIdle();
    }
    Report();
    t_ctx_owner = nullptr;
    std::vector<std::shared_ptr<GameThreadCtx>> doomed;
    {
        std::scoped_lock lock{g_registry_mutex};
        if (g_spans) {
            // Every span still in the map was never submitted: the buffers go back to the pool.
            for (SpanBucket& bucket : *g_spans) {
                std::scoped_lock spans{bucket.mutex};
                bucket.spans.clear();
            }
        }
        doomed.swap(g_registry);
    }
    // One context at a time, its ctx_mutex only: this serializes with a hook that entered before
    // the session bump. The caller's contract (no new GX/draw thread enters a hook after this
    // call) is what keeps another thread's cached raw `t_ctx` from being dereferenced here.
    for (const std::shared_ptr<GameThreadCtx>& ctx : doomed) {
        std::scoped_lock ctx_lk{ctx->ctx_mutex};
        ctx->live.store(false, std::memory_order_release);
        if (ctx->build.cmdbuf) {
            (void)ctx->build.cmdbuf.reset();
        }
        ReleaseBuildChunks(ctx->build);
        ctx->build = {};
        // The return/free lists only hold command buffers of this pool; destroying the pool
        // frees them, and the context goes away with the registry entry just below.
        FlushHookDirectThreadCounters(*ctx);
        ctx->owned.clear();
        ctx->pool.reset();
    }
    doomed.clear();
    Shutdown();
    PrepArenaShutdown();
    g_unbound_pages.reset();
    g_spans.reset();
    SetDynamicDeviceCaps({});
    g_instance = nullptr;
    g_scheduler = nullptr;
    g_gpu_memory = nullptr;
    g_buffer_cache = nullptr;
}

bool TryTakeSpan(u64 start_addr, const u32* packets, u32 max_dwords,
                 RecordedSpan& out, u64 submit_stamp) noexcept {
    if (!g_initialized.load(std::memory_order_acquire) || g_spans == nullptr) {
        return false;
    }
    const DirectProfScope bine_prof{DirectProf::TryTakeSpan};
    SpanBucket& bucket = BucketOf(start_addr);
    std::scoped_lock lock{bucket.mutex};
    for (std::size_t i = 0; i < bucket.spans.size(); ++i) {
        RecordedSpan& span = bucket.spans[i];
        if (span.start_addr != start_addr || span.dwords == 0) {
            continue;
        }
        if (span.dwords > max_dwords) {
            ++g_count.spans_rejected_state;
            continue;
        }
        if (span.packets_hash == 0) {
            if (submit_stamp == 0 || span.bound_stamp != submit_stamp) {
                continue;
            }
            if (packets != nullptr && span.expected_first_header != 0 &&
                packets[0] != span.expected_first_header) {
                continue;
            }
        } else if (packets != nullptr &&
                   (packets[0] != span.first_word || packets[span.dwords - 1] != span.last_word ||
                    HashPacketDwords(packets, span.dwords) != span.packets_hash)) {
            // The ring buffer reuses this address with other packets: this span is another
            // frame's draw, not the one the command processor is about to walk.
            continue;
        }
        out = std::move(span);
        bucket.spans.erase(bucket.spans.begin() + std::ptrdiff_t(i));
        g_count.spans_taken.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    return false;
}

void ReleaseUnusedSpan(RecordedSpan& span) noexcept {
    for (const SlotChunk& chunk : span.slot_chunks) {
        DiscardChunk(chunk.first_slot, chunk.count);
    }
    span.slot_chunks.clear();
    if (span.owner != nullptr && span.secondary_cmdbuf) {
        RecycleSecondary(span.owner, span.secondary_cmdbuf, 0);
    }
    span.secondary_cmdbuf = nullptr;
    span.owner = nullptr;
}

void RecycleSecondary(GameThreadCtx* owner, vk::CommandBuffer cmd, u64 retire_tick) noexcept {
    if (owner == nullptr || !cmd) {
        return;
    }
    if (retire_tick != 0 && TickCheckEnabled() && g_scheduler != nullptr) {
        // The tick must name a submission that is already in the queue: a later tick than the
        // last handed to the queue cannot have covered this command buffer yet.
        const u64 submitted = g_scheduler->SubmittedTick();
        ASSERT_MSG(retire_tick <= submitted,
                   "Game VK direct: a secondary is retired at tick {} before its submission (last "
                   "submitted {})",
                   retire_tick, submitted);
    }
    PushReturned(*owner, ReturnedCmd{cmd, retire_tick});
}

void DeferSpanRetire(Scheduler& scheduler, GameThreadCtx* owner, vk::CommandBuffer cmd,
                     std::span<const SlotChunk> chunks, bool at_submission) noexcept {
    if (!at_submission && !SubmitTickEnabled()) {
        // Old behaviour (default): the tick of the recording, not of the submission.
        const u64 tick = scheduler.CurrentTick();
        for (const SlotChunk& chunk : chunks) {
            TrackSubmittedRange(chunk.first_slot, chunk.count, tick);
        }
        RecycleSecondary(owner, cmd, tick);
        return;
    }
    // The commands were just recorded; the submission that carries them takes its tick at its
    // own Flush. Holding a weak owner keeps the context (and its mutex) alive if the callback is
    // still pending when the session shuts down.
    std::weak_ptr<GameThreadCtx> weak;
    if (owner != nullptr) {
        weak = owner->self;
    }
    std::vector<SlotChunk> slots(chunks.begin(), chunks.end());
    scheduler.DeferToSubmission([weak, cmd, slots = std::move(slots)](u64 tick) {
        for (const SlotChunk& chunk : slots) {
            TrackSubmittedRange(chunk.first_slot, chunk.count, tick);
        }
        if (const std::shared_ptr<GameThreadCtx> alive = weak.lock()) {
            RecycleSecondary(alive.get(), cmd, tick);
        }
    });
}

void OnFrameBoundary(Scheduler& scheduler) noexcept {
    if (!g_initialized.load(std::memory_order_acquire) || g_spans == nullptr) {
        return;
    }
    const u64 frame = g_frame_index.fetch_add(1, std::memory_order_acq_rel) + 1;
    for (SpanBucket& bucket : *g_spans) {
        std::scoped_lock lock{bucket.mutex};
        for (auto it = bucket.spans.begin(); it != bucket.spans.end();) {
            // Five frames without a take: the game is no longer about to walk this address.
            if (frame <= it->publish_frame + 4) {
                ++it;
                continue;
            }
            if (ReportEnabled()) {
                NoteZeroAbSpanFate(it->draw_addrs, ZeroAbInlineReason::ExecEvicted);
            }
            if (it->bound_stamp == 0 && it->packets_hash == 0) {
                RemoveUnboundSpan(it->start_addr);
            }
            RecycleSecondary(it->owner, it->secondary_cmdbuf, 0);
            for (const SlotChunk& chunk : it->slot_chunks) {
                DiscardChunk(chunk.first_slot, chunk.count);
            }
            it = bucket.spans.erase(it);
            g_count.spans_evicted.fetch_add(1, std::memory_order_relaxed);
        }
    }
    RetireCompleted(scheduler, true);
}

/// Switches to the stream for `dcb_ptr` and applies the observer's pointers. A stream that is
/// simply continuing forward keeps its cursor and shadow; a new or restarted DCB closes the open
/// span first (its delta is read from the old stream's shadow) and starts self-contained.
DcbStream& PrepareDcbStream(GameThreadCtx& ctx, u64 dcb_ptr, u64 beginptr, u64 endptr,
                            u64 cmdptr) noexcept {
    // A stream that already has programs keeps them across a chunk rollover: the DCB moved to
    // another range, but its register context is the game's, not the buffer's.
    const bool carry = beginptr != 0;
    DcbStream* stream = ctx.streams.active;
    if (stream != nullptr && stream->dcb == dcb_ptr) {
        if (beginptr != 0 && stream->walk_begin != beginptr) {
            CloseSpan(ctx, CloseReason::Rollover);
            if (carry && stream->shadow.vs_program.Address<u64>() != 0) {
                AdvanceStreamChunk(*stream, beginptr, endptr, cmdptr);
            } else {
                ResetStreamCursor(*stream, beginptr, endptr, cmdptr);
            }
            if (stream->hook_direct) {
                ResetHookDirectFromStream(*stream->hook_direct, *stream, beginptr, endptr, cmdptr);
            }
            ctx.last_range_dcb = 0;
        } else {
            ExtendStreamEnd(*stream, endptr);
        }
        return *stream;
    }
    DcbStream* const prev = stream;
    CloseSpanOther(ctx, OtherClose::DcbSwitch);
    bool created = false;
    stream = ctx.streams.Select(dcb_ptr, &created);
    if (created && prev != nullptr && prev->shadow.vs_program.Address<u64>() != 0) {
        stream->shadow = prev->shadow;
        AdvanceStreamChunk(*stream, beginptr, endptr, cmdptr);
        stream->last_formats_hash = prev->last_formats_hash;
        stream->last_inherited_hash = prev->last_inherited_hash;
        if (stream->hook_direct) {
            ResetHookDirectFromStream(*stream->hook_direct, *stream, beginptr, endptr, cmdptr);
        }
        ctx.last_range_dcb = 0;
    } else if (!created && stream->shadow.vs_program.Address<u64>() != 0 &&
        ((beginptr != 0 && stream->walk_begin != beginptr) ||
         (beginptr == 0 && stream->walk_cursor == 0))) {
        AdvanceStreamChunk(*stream, beginptr, endptr, cmdptr);
        if (stream->hook_direct) {
            ResetHookDirectFromStream(*stream->hook_direct, *stream, beginptr, endptr, cmdptr);
        }
        ctx.last_range_dcb = 0;
    } else if (StreamCursorNeedsReset(*stream, beginptr, cmdptr, created)) {
        ResetStreamCursor(*stream, beginptr, endptr, cmdptr);
        if (stream->hook_direct) {
            ResetHookDirectFromStream(*stream->hook_direct, *stream, beginptr, endptr, cmdptr);
        }
        ctx.last_range_dcb = 0;
    } else {
        ExtendStreamEnd(*stream, endptr);
    }
    return *stream;
}

/// The stream an imported driver's write at `ptr` belongs to. A close (`is_close`) must never
/// move to an untracked buffer or interrupt another DCB's open span: a compute buffer's boundary
/// call would otherwise end a graphics span it has nothing to do with. Returns null for a close
/// with no matching stream.
DcbStream* ResolveAddrStream(GameThreadCtx& ctx, u64 ptr, bool is_close) noexcept {
    DcbStream* const active = ctx.streams.active;
    if (active != nullptr) {
        if (active->walk_begin != 0 && ptr >= active->walk_begin &&
            (active->walk_end == 0 || ptr < active->walk_end ||
             (is_close && ptr == active->walk_end))) {
            return active;
        }
        // A stream with no range and no cursor is fresh or just cleared: the anchor only sets
        // its starting point. A stream that already walked has a real cursor that must not be
        // dragged to an unrelated anchor.
        if (!is_close && active->walk_begin == 0 && active->walk_cursor == 0) {
            return active;
        }
    }
    // The packet may belong to another DCB the thread is juggling: keep that DCB's stream and
    // its shadow rather than clobbering the active one.
    for (const auto& owned : ctx.streams.streams) {
        DcbStream* const stream = owned.get();
        if (stream->walk_begin == 0 || stream->walk_end == 0) {
            continue;
        }
        if (ptr < stream->walk_begin ||
            (!is_close ? ptr >= stream->walk_end : ptr > stream->walk_end)) {
            continue;
        }
        if (stream != ctx.streams.active) {
            CloseSpanOther(ctx, OtherClose::DcbSwitch);
            ctx.streams.Select(stream->dcb);
        }
        return stream;
    }
    // An imported buffer walked earlier that plausibly continues: the driver reuses its own
    // ring, so a nearby address is its next packet, not another buffer's.
    for (const auto& owned : ctx.streams.streams) {
        DcbStream* const stream = owned.get();
        if (stream->dcb < kImportedStreamKeyBase) {
            continue;
        }
        if (stream->walk_cursor == 0 || ptr < stream->walk_cursor ||
            ptr > stream->walk_cursor + 0x10000) {
            continue;
        }
        if (stream != ctx.streams.active) {
            CloseSpanOther(ctx, OtherClose::ImportedSwitch);
            ctx.streams.Select(stream->dcb);
        }
        return stream;
    }
    if (is_close) {
        return nullptr;
    }
    // A new untracked imported buffer. Its draw state continues the thread's register context,
    // so carry the active stream's shadow (Select never evicts the active entry, and touching
    // its LRU keeps it from being the victim if it was not active). Imported buffers are keyed
    // by their 1 MiB window, so revisiting one keeps its shadow instead of resetting it; the
    // format hints describe a specific draw and never carry.
    DcbStream* const prev = ctx.streams.active;
    const bool carry_shadow = prev != nullptr && prev->shadow.vs_program.Address<u64>() != 0;
    if (carry_shadow) {
        prev->last_use = ++ctx.streams.use_seq;
    }
    CloseSpanOther(ctx, OtherClose::ImportedSwitch);
    bool created = false;
    const u64 imported_key = kImportedStreamKeyBase | ((ptr >> 20) & 0xFFFFFFFFFFFFull);
    DcbStream* const stream = ctx.streams.Select(imported_key, &created);
    if (stream == nullptr) {
        return nullptr;
    }
    if (carry_shadow && prev != stream &&
        (created || stream->walk_cursor == 0 || stream->shadow.vs_program.Address<u64>() == 0)) {
        stream->shadow = prev->shadow;
    }
    stream->last_formats_hash = 0;
    stream->last_inherited_hash = 0;
    stream->walk_begin = ptr;
    stream->walk_end = ptr;
    stream->walk_cursor = ptr;
    stream->walk_lost = false;
    stream->known.fill(0);
    stream->clear_state_seen = false;
    stream->written_snapshot_words.clear();
    ++stream->seed_version;
    ++stream->static_regs_version;
    ++stream->dynamic_version;
    if (stream->hook_direct) {
        ResetHookDirectFromStream(*stream->hook_direct, *stream, ptr, ptr, ptr);
    }
    return stream;
}

void ObserveDcbRange(u64 dcb_ptr, u64 beginptr, u64 endptr, u64 cmdptr) noexcept {
    if (!Enabled() || dcb_ptr == 0 || beginptr == 0 || endptr <= beginptr) {
        return;
    }
    GameThreadCtx* ctx = CtxForThread();
    if (ctx == nullptr) {
        return;
    }
    const RecordProfScope bine_prof{*ctx, RecordProf::ObserveRange};
    // BB_GAME_VK_DIRECT_RANGE_FAST: `streams`/`last_range_*` are owner-thread state (a submission
    // only closes the build, never the streams), so the repeated-call check does not need the
    // context lock. The slow path still does: it may close the open span another thread waits on.
    if (RangeFastEnabled()) {
        DcbStream* const active = ctx->streams.active;
        if (active != nullptr && active->dcb == dcb_ptr && active->walk_begin == beginptr &&
            active->walk_end == endptr) {
            return;
        }
        if (ctx->last_range_dcb == dcb_ptr && ctx->last_range_begin == beginptr &&
            ctx->last_range_end == endptr) {
            return;
        }
    }
    std::scoped_lock ctx_lk{ctx->ctx_mutex};
    if (!ctx->live.load(std::memory_order_relaxed)) {
        return; // RecorderShutdown already destroyed this context's pool under the same lock
    }
    DcbStream* const active = ctx->streams.active;
    // The same hooked method on the same buffer repeats many times per packet: no lookup, no
    // walk. The context lock is already held: a submission on another thread may close this
    // thread's open span at any time, so the fast path is not lock-free.
    if (active != nullptr && active->dcb == dcb_ptr && active->walk_begin == beginptr &&
        active->walk_end == endptr) {
        return;
    }
    if (ctx->last_range_dcb == dcb_ptr && ctx->last_range_begin == beginptr &&
        ctx->last_range_end == endptr) {
        return;
    }
    ctx->last_range_dcb = dcb_ptr;
    ctx->last_range_begin = beginptr;
    ctx->last_range_end = endptr;
    DcbStream* s = ctx->streams.Find(dcb_ptr);
    if (s == nullptr) {
        s = ctx->streams.FindOrCreateNoActivate(dcb_ptr);
        if (s == nullptr) {
            return;
        }
        s->walk_begin = beginptr;
        s->walk_end = endptr;
        s->walk_cursor = (beginptr <= cmdptr) ? beginptr : cmdptr;
        s->walk_lost = false;
        s->known.fill(0);
        s->clear_state_seen = false;
        s->written_snapshot_words.clear();
        // The thread's register context continues across a new DCB (a compute command buffer or
        // a second draw buffer in the same frame); without one, start from the defaults.
        if (active != nullptr && active->shadow.vs_program.Address<u64>() != 0) {
            s->shadow = active->shadow;
            s->last_formats_hash = active->last_formats_hash;
            s->last_inherited_hash = active->last_inherited_hash;
        } else {
            s->shadow.SetDefaults();
        }
        ++s->seed_version;
        ++s->static_regs_version;
        ++s->dynamic_version;
    } else if (s->walk_begin != beginptr || s->walk_cursor == 0) {
        // A chunk rollover or a jump into the buffer keeps the stream's shadow; only the walk
        // state restarts. Never switch `active` away from another DCB's open span.
        if (s == active) {
            CloseSpan(*ctx, CloseReason::Rollover);
        }
        AdvanceStreamChunk(*s, beginptr, endptr, cmdptr);
        if (s->hook_direct) {
            ResetHookDirectFromStream(*s->hook_direct, *s, beginptr, endptr, cmdptr);
        }
    } else {
        ExtendStreamEnd(*s, endptr);
    }
    s->last_use = ++ctx->streams.use_seq;
}

namespace {

[[nodiscard]] HookDirectStateView MakeStreamView(DcbStream& s, SpanDeltaTracker* delta) noexcept {
    return {
        s.shadow,
        s.known,
        s.written_snapshot_words,
        s.seed_version,
        s.static_regs_version,
        s.dynamic_version,
        s.clear_state_seen,
        s.predicated,
        delta,
    };
}

[[nodiscard]] constexpr bool IsPotentialSpanBreakReg(u32 reg_word) noexcept {
    return reg_word == 0xA000u || reg_word == 0xA08Eu || reg_word == 0xA201u ||
           reg_word == 0xA202u || reg_word == 0xA204u || reg_word == 0xA2AAu ||
           reg_word == 0xA2ABu || reg_word == 0xA2F8u || reg_word == 0xA2F9u;
}

template <typename Fn>
void WithHookDirectStream(u64 dcb_ptr, Fn&& fn) noexcept {
    if (!HookDirectEnabled() || dcb_ptr == 0 || (dcb_ptr & 7u) != 0) {
        return;
    }
    u64 beginptr = 0;
    u64 endptr = 0;
    u64 cmdptr = 0;
    if (!ReadDcb(dcb_ptr, beginptr, endptr, cmdptr)) {
        return;
    }
    ObserveDcbRange(dcb_ptr, beginptr, endptr, cmdptr);
    GameThreadCtx* ctx = CtxForThread();
    if (ctx == nullptr) {
        return;
    }
    std::scoped_lock ctx_lk{ctx->ctx_mutex};
    if (!ctx->live.load(std::memory_order_relaxed)) {
        return;
    }
    DcbStream* s = ctx->streams.Find(dcb_ptr);
    if (s == nullptr) {
        return;
    }
    if (!s->hook_direct) {
        s->hook_direct.reset(new HookDirectStream{});
    }
    fn(*s->hook_direct, *s, beginptr, endptr, cmdptr);
}

[[nodiscard]] inline bool ShouldBreakSpanOnReg(const DcbStream& stream, u32 reg_word,
                                                 u32 value) noexcept {
    if (!InPassRange(reg_word)) {
        return false;
    }
    if (stream.Has(reg_word) && stream.shadow.reg_array[reg_word] == value) {
        return false;
    }
    if (reg_word == 0xA08Eu && g_caps.color_write_mask && TmaskSpanEnabled() &&
        stream.Has(reg_word) &&
        NonZeroColorTargetMask(stream.shadow.reg_array[reg_word]) ==
            NonZeroColorTargetMask(value)) {
        return false;
    }
    if (reg_word == 0xA000u && stream.Has(reg_word)) {
        const u32 before = stream.shadow.reg_array[reg_word];
        if (DbCtlFilterEnabled() && DbRenderControlKeepsPass(before, value)) {
            return false;
        }
        if (!DbCtlFilterEnabled() &&
            (before & kDbRenderControlPassMask) == (value & kDbRenderControlPassMask)) {
            return false;
        }
    }
    if (reg_word == 0xA08Fu && (DbCtlFilterEnabled() || SmaskInPassEnabled())) {
        return false;
    }
    return true;
}

template <typename Fn>
void WithHookDirectOn(u64 dcb_ptr, u32 packet_bytes, u32 hook_id, bool potential_span_break,
                      Fn&& fn) noexcept {
    if (dcb_ptr == 0 || (dcb_ptr & 7u) != 0) {
        return;
    }
    GameThreadCtx* ctx = CtxForThread();
    if (ctx == nullptr || !ctx->live.load(std::memory_order_relaxed)) {
        return;
    }
    u64 beginptr = 0;
    u64 endptr = 0;
    u64 cmdptr = 0;
    if (!ReadDcb(dcb_ptr, beginptr, endptr, cmdptr) || cmdptr == 0) {
        return;
    }
    if (ctx->build.open && ctx->build.committed_hash != 0) {
        ObserveDcbRange(dcb_ptr, beginptr, endptr, cmdptr);
        return;
    }
    // Lock-free fast-path for non-span-breaking state setters on the owner thread.
    DcbStream* const active = ctx->streams.active;
    if (active == nullptr || active->dcb != dcb_ptr) {
        ObserveDcbRange(dcb_ptr, beginptr, endptr, cmdptr);
        return;
    }
    DcbStream* s_fast = active;
    if (s_fast != nullptr && s_fast->walk_begin == beginptr && s_fast->walk_cursor == cmdptr &&
        packet_bytes != 0 && (endptr == 0 || cmdptr + packet_bytes <= endptr) &&
        !(potential_span_break && ctx->build.open && s_fast == active)) {
        ExtendStreamEnd(*s_fast, endptr);
        SpanDeltaTracker* const delta =
            (ctx->build.open && s_fast == active) ? &ctx->build.delta : nullptr;
        HookDirectStateView view = MakeStreamView(*s_fast, delta);
        fn(view, *s_fast, *ctx, beginptr, endptr, cmdptr, false);
        if (delta != nullptr &&
            cmdptr == ctx->build.span.start_addr + u64(ctx->build.pending_dwords) * 4) {
            ctx->build.pending_dwords += packet_bytes / 4;
        }
        s_fast->walk_cursor = cmdptr + packet_bytes;
        s_fast->last_hook_id = hook_id;
        ctx->hd_covered_bytes += packet_bytes;
        return;
    }

    // Slow path: gap-fallback, chunk rollover, or potential span-break on the active Gfx DCB.
    std::scoped_lock ctx_lk{ctx->ctx_mutex};
    if (!ctx->live.load(std::memory_order_relaxed)) {
        return;
    }
    DcbStream& s = PrepareDcbStream(*ctx, dcb_ptr, beginptr, endptr, cmdptr);
    if (s.walk_cursor != cmdptr) {
        if (s.walk_cursor != 0 && cmdptr > s.walk_cursor) {
            ctx->hd_gap_bytes += (cmdptr - s.walk_cursor);
            ctx->hd_gap_packets += 1;
        }
        WalkToStream(*ctx, s, cmdptr);
    }
    if (packet_bytes == 0 || (endptr != 0 && cmdptr + packet_bytes > endptr)) {
        // Variable-size packet (e.g. setHsShader) or rollover: leave walk_cursor at cmdptr so
        // the next hook/draw/submit walks this 1 packet via WalkTo.
        s.last_hook_id = hook_id;
        return;
    }
    SpanDeltaTracker* const delta =
        (ctx->build.open && &s == ctx->streams.active) ? &ctx->build.delta : nullptr;
    HookDirectStateView view = MakeStreamView(s, delta);
    fn(view, s, *ctx, beginptr, endptr, cmdptr, true);
    if (ctx->build.open && &s == ctx->streams.active &&
        cmdptr == ctx->build.span.start_addr + u64(ctx->build.pending_dwords) * 4) {
        ctx->build.pending_dwords += packet_bytes / 4;
    }
    s.walk_cursor = cmdptr + packet_bytes;
    s.last_hook_id = hook_id;
    ctx->hd_covered_bytes += packet_bytes;
    if (ctx->hd_covered_bytes >= 65536) {
        FlushHookDirectThreadCounters(*ctx);
    }
}

} // namespace

void ObserveHookSetReg(u64 dcb_ptr, u32 packet_bytes, u32 reg_word, u32 value,
                       u32 hook_id) noexcept {
    if (HookDirectOn()) {
        const bool may_break = IsPotentialSpanBreakReg(reg_word);
        WithHookDirectOn(dcb_ptr, packet_bytes, hook_id, may_break,
                         [&](HookDirectStateView& view, DcbStream& s, GameThreadCtx& ctx, u64,
                             u64, u64, bool locked) {
                             if (locked && may_break && ctx.build.open &&
                                 &s == ctx.streams.active &&
                                 ShouldBreakSpanOnReg(s, reg_word, value)) {
                                 CloseSpan(ctx, CloseReason::BreaksOp);
                                 view.delta = nullptr;
                             }
                             ApplyHookWriteReg(view, reg_word, value);
                         });
        return;
    }
    WithHookDirectStream(dcb_ptr, [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e,
                                      u64 c) {
        HookDirectWriteReg(hd, b, e, c, packet_bytes, reg_word, value, &s, hook_id);
    });
}

void ObserveHookSetRegPair(u64 dcb_ptr, u32 packet_bytes, u32 first_word, u32 v0, u32 v1,
                           u32 hook_id) noexcept {
    const u32 vals[2] = {v0, v1};
    if (HookDirectOn()) {
        const bool may_break =
            IsPotentialSpanBreakReg(first_word) || IsPotentialSpanBreakReg(first_word + 1);
        WithHookDirectOn(dcb_ptr, packet_bytes, hook_id, may_break,
                         [&](HookDirectStateView& view, DcbStream& s, GameThreadCtx& ctx, u64,
                             u64, u64, bool locked) {
                             if (locked && may_break && ctx.build.open &&
                                 &s == ctx.streams.active &&
                                 (ShouldBreakSpanOnReg(s, first_word, v0) ||
                                  ShouldBreakSpanOnReg(s, first_word + 1, v1))) {
                                 CloseSpan(ctx, CloseReason::BreaksOp);
                                 view.delta = nullptr;
                             }
                             ApplyHookWriteRegRange(view, first_word, 2, vals);
                         });
        return;
    }
    WithHookDirectStream(dcb_ptr, [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e,
                                      u64 c) {
        HookDirectWriteRegRange(hd, b, e, c, packet_bytes, first_word, 2, vals, &s, hook_id);
    });
}

void ObserveHookSetBlendColor(u64 dcb_ptr, u32 r, u32 g, u32 b, u32 a) noexcept {
    const u32 vals[4] = {r, g, b, a};
    if (HookDirectOn()) {
        WithHookDirectOn(dcb_ptr, 24u, 0x1073100u, false,
                         [&](HookDirectStateView& view, DcbStream&, GameThreadCtx&, u64, u64, u64,
                             bool) { ApplyHookWriteRegRange(view, 0xA105u, 4, vals); });
        return;
    }
    WithHookDirectStream(dcb_ptr, [&](HookDirectStream& hd, const DcbStream& s, u64 beg, u64 end,
                                      u64 cmd) {
        HookDirectWriteRegRange(hd, beg, end, cmd, 24u, 0xA105u, 4, vals, &s, 0x1073100u);
    });
}

void ObserveHookSetUserData(u64 dcb_ptr, u32 packet_bytes, u32 stage, u32 start_slot, u32 count,
                            const u32* values, u32 hook_id) noexcept {
    if (HookDirectOn()) {
        WithHookDirectOn(dcb_ptr, packet_bytes, hook_id, false,
                         [&](HookDirectStateView& view, DcbStream&, GameThreadCtx&, u64, u64, u64,
                             bool) {
                             ApplyHookWriteUserData(view, stage, start_slot, count, values,
                                                    hook_id);
                         });
        return;
    }
    WithHookDirectStream(dcb_ptr, [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e,
                                      u64 c) {
        HookDirectWriteUserData(hd, b, e, c, packet_bytes, stage, start_slot, count, values, &s,
                                hook_id);
    });
}

void ObserveHookSetPointerInUserData(u64 dcb_ptr, u32 stage, u32 start_slot, u64 ptr) noexcept {
    const u32 vals[2] = {u32(ptr), u32(ptr >> 32)};
    if (HookDirectOn()) {
        WithHookDirectOn(dcb_ptr, 16u, 0x1076390u, false,
                         [&](HookDirectStateView& view, DcbStream&, GameThreadCtx&, u64, u64, u64,
                             bool) {
                             ApplyHookWriteUserData(view, stage, start_slot, 2, vals, 0x1076390u);
                         });
        return;
    }
    WithHookDirectStream(dcb_ptr, [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e,
                                      u64 c) {
        HookDirectWriteUserData(hd, b, e, c, 16u, stage, start_slot, 2, vals, &s, 0x1076390u);
    });
}

void ObserveHookSetVsShader(u64 dcb_ptr, const u32* vs_regs, u32 modifier, bool update) noexcept {
    if (HookDirectOn()) {
        WithHookDirectOn(dcb_ptr, 0u, 0x1075480u, false,
                         [&](HookDirectStateView& view, DcbStream&, GameThreadCtx&, u64, u64, u64,
                             bool) { ApplyHookSetVsShader(view, vs_regs, modifier); });
        return;
    }
    WithHookDirectStream(dcb_ptr, [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e,
                                      u64 c) {
        HookDirectSetVsShader(hd, b, e, c, vs_regs, modifier, update, &s);
    });
}

void ObserveHookSetPsShader(u64 dcb_ptr, const u32* ps_regs, bool update, bool sdk350,
                            u32 packet_bytes) noexcept {
    if (HookDirectOn()) {
        WithHookDirectOn(dcb_ptr, 0u, 0x10753C0u, false,
                         [&](HookDirectStateView& view, DcbStream&, GameThreadCtx&, u64, u64, u64,
                             bool) { ApplyHookSetPsShader(view, ps_regs, sdk350); });
        return;
    }
    WithHookDirectStream(dcb_ptr, [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e,
                                      u64 c) {
        HookDirectSetPsShader(hd, b, e, c, ps_regs, update, sdk350, packet_bytes, &s);
    });
}

void ObserveHookSetLsShader(u64 dcb_ptr, const u32* ls_regs, u32 modifier) noexcept {
    if (HookDirectOn()) {
        WithHookDirectOn(dcb_ptr, 0u, 0x10757D0u, false,
                         [&](HookDirectStateView& view, DcbStream&, GameThreadCtx&, u64, u64, u64,
                             bool) { ApplyHookSetLsShader(view, ls_regs, modifier); });
        return;
    }
    WithHookDirectStream(dcb_ptr, [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e,
                                      u64 c) {
        HookDirectSetLsShader(hd, b, e, c, ls_regs, modifier, &s);
    });
}

void ObserveHookSetEsShader(u64 dcb_ptr, const u32* es_regs, u32 modifier) noexcept {
    if (HookDirectOn()) {
        WithHookDirectOn(dcb_ptr, 0u, 0x1075560u, false,
                         [&](HookDirectStateView& view, DcbStream&, GameThreadCtx&, u64, u64, u64,
                             bool) { ApplyHookSetEsShader(view, es_regs, modifier); });
        return;
    }
    WithHookDirectStream(dcb_ptr, [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e,
                                      u64 c) {
        HookDirectSetEsShader(hd, b, e, c, es_regs, modifier, &s);
    });
}

void ObserveHookSetHsShader(u64 dcb_ptr, const u32* hs_regs, u32 ls_hs_config,
                            bool update) noexcept {
    if (HookDirectOn()) {
        WithHookDirectOn(dcb_ptr, 0u, 0x10755D0u, false,
                         [&](HookDirectStateView&, DcbStream&, GameThreadCtx&, u64, u64, u64,
                             bool) {});
        return;
    }
    WithHookDirectStream(dcb_ptr, [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e,
                                      u64 c) {
        HookDirectSetHsShader(hd, b, e, c, hs_regs, ls_hs_config, update, &s);
    });
}

void ObserveHookSetGsShader(u64 dcb_ptr, const u32* gs_regs, bool update) noexcept {
    if (HookDirectOn()) {
        WithHookDirectOn(dcb_ptr, 0u, 0x1075600u, false,
                         [&](HookDirectStateView& view, DcbStream&, GameThreadCtx&, u64, u64, u64,
                             bool) { ApplyHookSetGsShader(view, gs_regs); });
        return;
    }
    WithHookDirectStream(dcb_ptr, [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e,
                                      u64 c) {
        HookDirectSetGsShader(hd, b, e, c, gs_regs, update, &s);
    });
}

void ObserveHookSetIndexBuffer(u64 dcb_ptr, u64 index_addr) noexcept {
    if (HookDirectOn()) {
        WithHookDirectOn(dcb_ptr, 3u * 4u, 0x10752C0u, false,
                         [&](HookDirectStateView& view, DcbStream&, GameThreadCtx&, u64, u64, u64,
                             bool) { ApplyHookSetIndexBuffer(view, index_addr); });
        return;
    }
    WithHookDirectStream(dcb_ptr, [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e,
                                      u64 c) {
        HookDirectSetIndexBuffer(hd, b, e, c, index_addr, &s);
    });
}

void ObserveHookSetIndexSize(u64 dcb_ptr, u32 index_size) noexcept {
    if (HookDirectOn()) {
        WithHookDirectOn(dcb_ptr, 2u * 4u, 0x1075270u, false,
                         [&](HookDirectStateView& view, DcbStream&, GameThreadCtx&, u64, u64, u64,
                             bool) { ApplyHookSetIndexSize(view, index_size); });
        return;
    }
    WithHookDirectStream(dcb_ptr, [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e,
                                      u64 c) {
        HookDirectSetIndexSize(hd, b, e, c, index_size, &s);
    });
}

void ObserveHookSetNumInstances(u64 dcb_ptr, u32 count) noexcept {
    if (HookDirectOn()) {
        WithHookDirectOn(dcb_ptr, 2u * 4u, 0x1075370u, false,
                         [&](HookDirectStateView& view, DcbStream&, GameThreadCtx&, u64, u64, u64,
                             bool) { ApplyHookSetNumInstances(view, count); });
        return;
    }
    WithHookDirectStream(dcb_ptr, [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e,
                                      u64 c) {
        HookDirectSetNumInstances(hd, b, e, c, count, &s);
    });
}

void ObserveHookSetViewport(u64 dcb_ptr, u32 vp_id, u32 dmin_bits, u32 dmax_bits, const u32* scale,
                            const u32* offset) noexcept {
    if (HookDirectOn()) {
        WithHookDirectOn(dcb_ptr, 12u * 4u, 0x10765E0u, false,
                         [&](HookDirectStateView& view, DcbStream&, GameThreadCtx&, u64, u64, u64,
                             bool) {
                             ApplyHookSetViewport(view, vp_id, dmin_bits, dmax_bits, scale, offset);
                         });
        return;
    }
    WithHookDirectStream(dcb_ptr, [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e,
                                      u64 c) {
        HookDirectSetViewport(hd, b, e, c, vp_id, dmin_bits, dmax_bits, scale, offset, &s);
    });
}

void ObserveHookSetRenderTarget(u64 dcb_ptr, u32 slot, const u32* target, u32 sdk) noexcept {
    if (HookDirectOn()) {
        const u32 kBytes = RenderTargetPacketBytes(target, sdk);
        WithHookDirectOn(dcb_ptr, kBytes, 0x10738B0u, false,
                         [&](HookDirectStateView& view, DcbStream&, GameThreadCtx&, u64, u64, u64,
                             bool) { ApplyHookSetRenderTarget(view, slot, target, sdk); });
        return;
    }
    WithHookDirectStream(dcb_ptr, [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e,
                                      u64 c) {
        HookDirectSetRenderTarget(hd, b, e, c, slot, target, sdk, &s);
    });
}

void ObserveHookSetDepthRenderTarget(u64 dcb_ptr, const u32* target) noexcept {
    if (HookDirectOn()) {
        const bool present =
            target != nullptr && (target[3] != 0 || ((target[6] >> 11) & 0x7FFu) != 0);
        const u32 kBytes = present ? 96u : 24u;
        WithHookDirectOn(dcb_ptr, kBytes, 0x10739B0u, false,
                         [&](HookDirectStateView& view, DcbStream&, GameThreadCtx&, u64, u64, u64,
                             bool) { ApplyHookSetDepthRenderTarget(view, target); });
        return;
    }
    WithHookDirectStream(dcb_ptr, [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e,
                                      u64 c) {
        HookDirectSetDepthRenderTarget(hd, b, e, c, target, &s);
    });
}

void ObserveHookSetPredication(u64 dcb_ptr, u32 pred_op) noexcept {
    if (HookDirectOn()) {
        WithHookDirectOn(dcb_ptr, 12u, 0x1077570u, true,
                         [&](HookDirectStateView& view, DcbStream& s, GameThreadCtx& ctx, u64, u64,
                             u64, bool locked) {
                             if (locked && ctx.build.open && &s == ctx.streams.active) {
                                 CloseSpan(ctx, CloseReason::BreaksOp);
                                 view.delta = nullptr;
                             }
                             s.predicated = (pred_op != 0);
                         });
        return;
    }
    WithHookDirectStream(dcb_ptr, [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e,
                                      u64 c) {
        HookDirectSetPredication(hd, b, e, c, pred_op, &s);
    });
}

void ObserveHookClearState(u64 dcb_ptr, u32 packet_bytes) noexcept {
    if (HookDirectOn()) {
        WithHookDirectOn(dcb_ptr, packet_bytes, 0x10728D0u, true,
                         [&](HookDirectStateView& view, DcbStream& s, GameThreadCtx& ctx, u64, u64,
                             u64, bool locked) {
                             if (locked && ctx.build.open && &s == ctx.streams.active) {
                                 CloseSpan(ctx, CloseReason::ClearState);
                                 view.delta = nullptr;
                             }
                             ApplyHookClearState(view);
                         });
        return;
    }
    WithHookDirectStream(dcb_ptr, [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e,
                                      u64 c) {
        HookDirectClearState(hd, b, e, c, packet_bytes, &s);
    });
}

void ObserveHookAdvanceRaw(u64 dcb_ptr, u32 packet_bytes, u32 hook_id) noexcept {
    if (HookDirectOn()) {
        WithHookDirectOn(dcb_ptr, packet_bytes, hook_id, false,
                         [&](HookDirectStateView&, DcbStream&, GameThreadCtx&, u64, u64, u64,
                             bool) {});
        return;
    }
    WithHookDirectStream(dcb_ptr, [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e,
                                      u64 c) {
        HookDirectAdvanceRaw(hd, b, e, c, packet_bytes, &s, hook_id);
    });
}

void ObserveHookAllocate(u64 dcb_ptr, u32 bytes, u32 align_pow2) noexcept {
    if (HookDirectOn()) {
        if (bytes == 0 || align_pow2 >= 24) {
            WithHookDirectOn(dcb_ptr, 0u, 0x10760C0u, false,
                             [&](HookDirectStateView&, DcbStream&, GameThreadCtx&, u64, u64, u64,
                                 bool) {});
            return;
        }
        GameThreadCtx* ctx = CtxForThread();
        u64 b = 0, e = 0, c = 0;
        u32 total_bytes = 0;
        if (ctx != nullptr && ReadDcb(dcb_ptr, b, e, c) && c != 0 && e > c) {
            const u64 align = u64(1) << align_pow2;
            const u64 slice = (c + 8 + align - 1) & ~(align - 1);
            const u64 aligned_bytes = (u64(bytes) + 3u) & ~3ull;
            total_bytes = (slice + aligned_bytes <= e) ? u32(slice + aligned_bytes - c) : 0u;
        }
        WithHookDirectOn(dcb_ptr, total_bytes, 0x10760C0u, false,
                         [&](HookDirectStateView&, DcbStream&, GameThreadCtx&, u64, u64, u64,
                             bool) {});
        return;
    }
    WithHookDirectStream(dcb_ptr, [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e,
                                      u64 c) {
        if (bytes == 0 || align_pow2 >= 24 || c == 0 || e <= c) {
            HookDirectAdvanceRaw(hd, b, e, c, 0, &s, 0x10760C0u);
            return;
        }
        const u64 align = u64(1) << align_pow2;
        const u64 slice = (c + 8 + align - 1) & ~(align - 1);
        const u64 aligned_bytes = (u64(bytes) + 3u) & ~3ull;
        const u64 total_bytes = (slice + aligned_bytes <= e) ? (slice + aligned_bytes - c) : 0;
        HookDirectAdvanceRaw(hd, b, e, c, u32(total_bytes), &s, 0x10760C0u);
    });
}

void ObserveDcbDraw(u64 dcb_ptr, u32 method, u64 beginptr, u64 endptr, u64 cmdptr,
                    u64 index_addr, u32 index_count, u32 index_offset) {
    GameThreadCtx* ctx = CtxForThread();
    if (ctx == nullptr || cmdptr == 0) {
        return;
    }
    // Serializes this thread's walk with a submission on another thread that closes its span.
    std::scoped_lock ctx_lk{ctx->ctx_mutex};
    if (!ctx->live.load(std::memory_order_relaxed)) {
        return;
    }
    const RecordProfScope bine_prof{*ctx, RecordProf::Hook};
    DcbStream& s = PrepareDcbStream(*ctx, dcb_ptr, beginptr, endptr, cmdptr);
    if (HookDirectOn()) {
        // DcbMethod: 0=drawIndex (6 dw=24B), 1=drawIndexAuto (3 dw=12B), 2=drawIndexOffset (5 dw=20B).
        const BbCp::Op op = method == 0 ? BbCp::Op::DrawIndex2
                                        : (method == 1 ? BbCp::Op::DrawIndexAuto
                                                       : BbCp::Op::DrawIndexOffset2);
        const u32 draw_dwords = method == 0 ? 6u : (method == 1 ? 3u : 5u);
        const u32 draw_bytes = draw_dwords * 4u;
        if (endptr != 0 && cmdptr + draw_bytes > endptr) {
            // Rollover guard: libGnm is about to move this draw to a new chunk; walk any
            // preceding gap now and let the next chunk's WalkTo decode the rolled-over draw.
            if (s.walk_cursor != cmdptr) {
                if (s.walk_cursor != 0 && cmdptr > s.walk_cursor) {
                    ctx->hd_gap_bytes += (cmdptr - s.walk_cursor);
                    ctx->hd_gap_packets += 1;
                }
                WalkTo(*ctx, cmdptr);
            }
            ctx->hd_fallback_draws += 1;
            return;
        }
        const bool exact = (s.walk_cursor == cmdptr);
        if (!exact) {
            if (s.walk_cursor != 0 && cmdptr > s.walk_cursor) {
                ctx->hd_gap_bytes += (cmdptr - s.walk_cursor);
                ctx->hd_gap_packets += 1;
            }
            WalkTo(*ctx, cmdptr);
        }
        if (exact) {
            ctx->hd_direct_draws += 1;
        } else {
            ctx->hd_fallback_draws += 1;
        }
        ++ctx->observed_draws;
        s.shadow.num_indices = index_count;
        s.MarkKnown(BbCp::Reg::VgtNumIndices, 1, &s.written_snapshot_words);
        if (op == BbCp::Op::DrawIndex2) {
            const u32 lo = u32(index_addr);
            const u32 hi = (s.shadow.reg_array[BbCp::Reg::VgtDmaBaseHi] & ~0xFFu) |
                           (u32(index_addr >> 32) & 0xFFu);
            s.shadow.reg_array[BbCp::Reg::VgtDmaBase] = lo;
            s.shadow.reg_array[BbCp::Reg::VgtDmaBaseHi] = hi;
            s.MarkKnown(BbCp::Reg::VgtDmaBaseHi, 2, &s.written_snapshot_words);
        }
        if (s.predicated) {
            CloseSpan(*ctx, CloseReason::DrawReject);
            s.walk_cursor = cmdptr + draw_bytes;
            ctx->hd_covered_bytes += draw_bytes;
            return;
        }
        if (ctx->build.open &&
            cmdptr != ctx->build.span.start_addr + u64(ctx->build.pending_dwords) * 4) {
            CloseSpanOther(*ctx, OtherClose::NonContig);
        }
        if (!RecordDrawCore(*ctx, op, draw_dwords - 1u, cmdptr, index_offset)) {
            CloseSpan(*ctx, CloseReason::DrawReject);
        } else if (ctx->build.open) {
            const RecordProfScope bine_delta{*ctx, RecordProf::DeltaCommit};
            ctx->build.delta.RecordWrite(BbCp::Reg::VgtNumIndices, s.shadow.num_indices);
            if (op == BbCp::Op::DrawIndex2) {
                ctx->build.delta.RecordWrite(BbCp::Reg::VgtDmaBaseHi,
                                             s.shadow.reg_array[BbCp::Reg::VgtDmaBaseHi]);
                ctx->build.delta.RecordWrite(BbCp::Reg::VgtDmaBase,
                                             s.shadow.reg_array[BbCp::Reg::VgtDmaBase]);
                ctx->build.delta.NoteIndexBase(s.shadow.index_base_address.Address<u64>());
            }
            ctx->build.delta.CommitDraw();
            ctx->build.pending_dwords =
                u32((cmdptr + draw_bytes - ctx->build.span.start_addr) / 4);
            ctx->build.committed_dwords = ctx->build.pending_dwords;
        }
        s.walk_cursor = cmdptr + draw_bytes;
        ctx->hd_covered_bytes += draw_bytes;
        if (ctx->hd_direct_draws + ctx->hd_fallback_draws >= 64 ||
            ctx->hd_covered_bytes >= 65536) {
            FlushHookDirectThreadCounters(*ctx);
        }
        return;
    }
    WalkTo(*ctx, cmdptr);
    if (HookDirectEnabled()) {
        if (!s.hook_direct) {
            s.hook_direct.reset(new HookDirectStream{});
        }
        if (HookDirectVerify()) {
            VerifyHookDirectAgainstStream(*s.hook_direct, s, beginptr, endptr, cmdptr, true);
        }
        // DcbMethod: 0=drawIndex (6 dw=24B), 1=drawIndexAuto (3 dw=12B), 2=drawIndexOffset (5 dw=20B).
        const u32 draw_bytes = method == 0 ? 24u : (method == 1 ? 12u : 20u);
        HookDirectNoteDraw(*s.hook_direct, beginptr, endptr, cmdptr, method, index_count,
                           index_addr, draw_bytes, &s);
    }
}

void ObserveImportedDraw(const u32* cmdbuf, u32 op, u32 index_count, u64 index_arg, u32 flags) {
    (void)op;
    (void)index_count;
    (void)index_arg;
    (void)flags;
    GameThreadCtx* ctx = CtxForThread();
    if (ctx == nullptr || cmdbuf == nullptr) {
        return;
    }
    std::scoped_lock ctx_lk{ctx->ctx_mutex};
    const u64 ptr = reinterpret_cast<u64>(cmdbuf);
    if (!ctx->live.load(std::memory_order_relaxed)) {
        return;
    }
    const RecordProfScope bine_prof{*ctx, RecordProf::Hook};
    DcbStream* const s = ResolveAddrStream(*ctx, ptr, false);
    if (s == nullptr) {
        return;
    }
    if (HookDirectOn() && s->walk_begin != 0 && ptr >= s->walk_begin && ptr < s->walk_cursor) {
        return;
    }
    WalkTo(*ctx, ptr);
    if (HookDirectVerify() && s->dcb < kImportedStreamKeyBase) {
        if (!s->hook_direct) {
            s->hook_direct.reset(new HookDirectStream{});
        }
        VerifyHookDirectAgainstStream(*s->hook_direct, *s, s->walk_begin, s->walk_end, ptr, false);
    }
}

void ObserveRunAnchor(const u32* cmdbuf) {
    GameThreadCtx* ctx = CtxForThread();
    if (ctx == nullptr || cmdbuf == nullptr) {
        return;
    }
    std::scoped_lock ctx_lk{ctx->ctx_mutex};
    const u64 ptr = reinterpret_cast<u64>(cmdbuf);
    if (!ctx->live.load(std::memory_order_relaxed)) {
        return;
    }
    const RecordProfScope bine_prof{*ctx, RecordProf::Hook};
    DcbStream* const s = ResolveAddrStream(*ctx, ptr, false);
    if (s == nullptr) {
        return;
    }
    if (HookDirectOn() && s->walk_begin != 0 && ptr >= s->walk_begin && ptr < s->walk_cursor) {
        // libGnm entry hook already advanced walk_cursor past this packet; avoid a false Rollover.
        return;
    }
    WalkTo(*ctx, ptr);
}

void CloseDcbSpan(u64 dcb_ptr) {
    GameThreadCtx* ctx = CtxForThread();
    if (ctx == nullptr) {
        return;
    }
    std::scoped_lock ctx_lk{ctx->ctx_mutex};
    if (!ctx->live.load(std::memory_order_relaxed)) {
        return;
    }
    const RecordProfScope bine_prof{*ctx, RecordProf::Hook};
    u64 beginptr = 0, endptr = 0, cmdptr = 0;
    if (!ReadDcb(dcb_ptr, beginptr, endptr, cmdptr)) {
        if (ctx->streams.active != nullptr && ctx->streams.active->dcb == dcb_ptr) {
            CloseSpan(*ctx, CloseReason::CloseHook);
        }
        return;
    }
    DcbStream& s = PrepareDcbStream(*ctx, dcb_ptr, beginptr, endptr, cmdptr);
    WalkTo(*ctx, cmdptr);
    if (HookDirectEnabled()) {
        if (!s.hook_direct) {
            s.hook_direct.reset(new HookDirectStream{});
        }
        if (HookDirectVerify()) {
            VerifyHookDirectAgainstStream(*s.hook_direct, s, beginptr, endptr, cmdptr, false);
        }
    }
    CloseSpan(*ctx, CloseReason::CloseHook);
}

void CloseAddrSpan(const u32* cmdbuf) {
    GameThreadCtx* ctx = CtxForThread();
    if (ctx == nullptr || cmdbuf == nullptr) {
        return;
    }
    std::scoped_lock ctx_lk{ctx->ctx_mutex};
    if (!ctx->live.load(std::memory_order_relaxed)) {
        return;
    }
    const RecordProfScope bine_prof{*ctx, RecordProf::Hook};
    if (ResolveAddrStream(*ctx, reinterpret_cast<u64>(cmdbuf), true) == nullptr) {
        return;
    }
    WalkTo(*ctx, reinterpret_cast<u64>(cmdbuf));
    CloseSpan(*ctx, CloseReason::CloseHook);
}

SubmitCoverage OnSubmitGfx(u64 guest_dcb_addr, u32 dwords, const u32* words, u64 submit_stamp) {
    SubmitCoverage cov{};
    GameThreadCtx* ctx = CtxForThread();
    if (ctx == nullptr) {
        return cov;
    }
    // How often another thread's span is still open inside the range this submission covers — a
    // signal for CloseReason::Other spans that outlive their command buffer. The registry is
    // walked ~once per submission, never per draw, and the tracking stays on regardless of
    // BB_GAME_VK_DIRECT_REPORT so the report has the number. A span found here is closed by this
    // thread (BB_GAME_VK_DIRECT_SUBMIT_CLOSE): its worker may not reach the submission again, and
    // an open build would pin its secondary and prep chunks.
    if (guest_dcb_addr != 0 && dwords != 0) {
        const u64 end_addr = guest_dcb_addr + u64(dwords) * 4;
        // BB_GAME_VK_DIRECT_SUBMIT_INTERSECT: a span that started before the range and continues
        // into it is submitted in part now and must close too. The address hint names only the
        // start, so the wider candidate sweep keeps every span that starts before the range's
        // end; the authoritative intersection is checked under the context's lock.
        const bool intersect = SubmitIntersectEnabled();
        // Step 1: snapshot candidates under the registry lock only. g_registry_mutex and a
        // ctx_mutex are never held together, and never two ctx_mutexes (RecorderShutdown,
        // Report and this function share that order).
        std::vector<std::shared_ptr<GameThreadCtx>> candidates;
        {
            std::scoped_lock lock{g_registry_mutex};
            for (const std::shared_ptr<GameThreadCtx>& other : g_registry) {
                if (other.get() == ctx || !other->live.load(std::memory_order_acquire) ||
                    !other->has_open_span.load(std::memory_order_acquire)) {
                    continue;
                }
                const u64 addr = other->open_span_addr.load(std::memory_order_relaxed);
                if (intersect ? addr < end_addr : (addr >= guest_dcb_addr && addr < end_addr)) {
                    candidates.push_back(other);
                }
            }
        }
        if (!candidates.empty()) {
            g_count.other_ctx_open_at_submit.fetch_add(candidates.size(),
                                                       std::memory_order_relaxed);
        }
        if (!candidates.empty() && SubmitCloseOthersEnabled()) {
            for (const std::shared_ptr<GameThreadCtx>& other : candidates) {
                std::scoped_lock other_lk{other->ctx_mutex};
                if (g_recorder_shutting_down.load(std::memory_order_acquire) ||
                    !other->live.load(std::memory_order_acquire) || !other->build.open) {
                    continue;
                }
                // Re-check the authoritative span under the context's lock: the atomic hint may
                // be stale by a publication in between.
                const u64 start = other->build.span.start_addr;
                const u32 span_dwords = other->build.span.dwords;
                if (intersect ? !SpanIntersectsSubmitRange(start, span_dwords, guest_dcb_addr,
                                                           dwords)
                              : (start < guest_dcb_addr || start >= end_addr)) {
                    continue;
                }
                // No WalkTo on `other`: its worker walked every draw it emitted, and the trailing
                // packets in the DCB belong to this submission's context.
                CloseSpan(*other, CloseReason::Submit);
                g_count.other_ctx_closed_at_submit.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }
    std::scoped_lock self_lk{ctx->ctx_mutex};
    if (!ctx->live.load(std::memory_order_relaxed)) {
        return cov;
    }
    DcbStream* stream = nullptr;
    if (guest_dcb_addr != 0 && dwords != 0) {
        const u64 end_addr = guest_dcb_addr + u64(dwords) * 4;
        for (const auto& owned : ctx->streams.streams) {
            DcbStream* const s = owned.get();
            if (s->walk_begin == guest_dcb_addr ||
                (s->walk_cursor >= guest_dcb_addr && s->walk_cursor <= end_addr) ||
                (s->walk_begin >= guest_dcb_addr && s->walk_begin < end_addr)) {
                stream = s;
                break;
            }
        }
        if (stream == nullptr) {
            // No tracked stream names this buffer. Only a stream with neither a range nor a
            // cursor (fresh or just cleared) may be walked to it: walking another DCB's cursor
            // across an unrelated address would decode whatever guest memory lies in between.
            DcbStream* active = ctx->streams.active;
            if (active != nullptr && active->walk_begin == 0 && active->walk_cursor == 0) {
                stream = active;
            }
        }
    } else {
        stream = ctx->streams.active;
    }
    if (ctx->streams.active != nullptr && ctx->streams.active != stream) {
        CloseSpan(*ctx, CloseReason::Submit);
    }
    if (stream != nullptr) {
        ctx->streams.active = stream;
        stream->last_use = ++ctx->streams.use_seq;
    }
    if (guest_dcb_addr != 0 && dwords != 0 && stream != nullptr) {
        WalkTo(*ctx, guest_dcb_addr + u64(dwords) * 4);
    }
    CloseSpan(*ctx, CloseReason::Submit);
    if (stream != nullptr) {
        // A reused buffer starts over with a clean walk state; the register shadow persists
        // across submissions, but nothing of the old range or its known words survives.
        stream->walk_begin = 0;
        stream->walk_end = 0;
        stream->walk_cursor = 0;
        stream->walk_lost = false;
        stream->known.fill(0);
        stream->clear_state_seen = false;
        stream->last_formats_hash = 0;
        stream->last_inherited_hash = 0;
        stream->written_snapshot_words.clear();
        ++stream->seed_version;
        ++stream->static_regs_version;
        ++stream->dynamic_version;
        if (stream->hook_direct) {
            ResetHookDirectFromStream(*stream->hook_direct, *stream, 0, 0, 0);
        }
    }
    // The next frame's first hooked range must re-arm instead of hitting the fast path.
    ctx->last_range_dcb = 0;
    ctx->last_range_begin = 0;
    ctx->last_range_end = 0;
    if (ShadowSkipEnabled() && !VerifyMode() && words != nullptr && dwords != 0 &&
        guest_dcb_addr != 0) {
        static thread_local std::vector<u64> covered_addrs;
        covered_addrs.clear();
        bool has_uncovered = false;
        u32 i = 0;
        while (i < dwords) {
            const u32 hdr = words[i];
            const u32 type = hdr >> 30;
            if (type == 2) {
                ++i;
                continue;
            }
            if (type != 3) {
                has_uncovered = true;
                break;
            }
            const BbCp::Header h{hdr};
            const u32 body_words = h.BodyWords();
            if (i + 1 + body_words > dwords) {
                has_uncovered = true;
                break;
            }
            switch (h.Opcode()) {
            case BbCp::Op::DrawIndex2:
            case BbCp::Op::DrawIndexOffset2:
            case BbCp::Op::DrawIndexAuto: {
                ++cov.total_draws;
                const u64 pkt_addr = guest_dcb_addr + u64(i) * 4;
                if (HasRecordedDraw(pkt_addr)) {
                    ++cov.recorded_draws;
                    if (!has_uncovered) {
                        covered_addrs.push_back(pkt_addr);
                    }
                } else {
                    has_uncovered = true;
                }
                break;
            }
            case BbCp::Op::DrawIndirect:
            case BbCp::Op::DrawIndirectMulti:
            case BbCp::Op::DrawIndexIndirect:
            case BbCp::Op::DrawIndexIndirectMulti:
            case BbCp::Op::DrawIndexIndirectCountMulti:
                ++cov.total_draws;
                has_uncovered = true;
                break;
            case BbCp::Op::IndirectBuffer:
                has_uncovered = true;
                break;
            default:
                break;
            }
            i += 1 + body_words;
        }
        cov.all_covered = !has_uncovered && cov.total_draws == cov.recorded_draws;
        if (cov.all_covered) {
            for (const u64 addr : covered_addrs) {
                (void)ConsumeRecordedDraw(addr);
            }
        }
    }
    if (HookDirectOn() && submit_stamp != 0) {
        BindSpansForSubmit(guest_dcb_addr, dwords, submit_stamp);
    }
    return cov;
}

/// The static half of the fetch-shader witness: the attribute layout and typed formats. The draw
/// may name another V# table (per-draw words) but not another fetch shader at the same address.
u64 FetchWitnessSpec(const Shader::Gcn::FetchShaderData* fetch) noexcept {
    u64 hash = WitnessMix(0x4645544348574954ull, fetch != nullptr ? 1u : 0u); // "FETCHWIT"
    if (fetch == nullptr) {
        return hash;
    }
    hash = WitnessMix(hash, fetch->size);
    hash = WitnessMix(hash, u64(u8(fetch->vertex_offset_sgpr)) |
                               (u64(u8(fetch->instance_offset_sgpr)) << 8));
    for (const auto& attr : fetch->attributes) {
        hash = WitnessMix(hash, u64(attr.semantic) | (u64(attr.dest_vgpr) << 8) |
                                   (u64(attr.num_elements) << 16) |
                                   (u64(attr.sgpr_base) << 24) |
                                   (u64(attr.dword_offset) << 32) |
                                   (u64(attr.instance_data) << 40) |
                                   (u64(attr.inst_offset) << 48) |
                                   (u64(attr.data_format) << 56));
        hash = WitnessMix(hash, attr.num_format);
    }
    return hash;
}

/// The format-bearing V#s and the bindless sampled images/samplers of one stage's v2 plan, in
/// descriptor order. A stage without a v2 module cannot name them: the publication is then
/// ineligible rather than aliasing formats.
ProgramWitness MakeProgramWitness(const GraphicsPipeline& graphics, u32 sw_stage) noexcept {
    ProgramWitness witness;
    if ((graphics.V2Stages() & (1u << sw_stage)) == 0) {
        return witness;
    }
    witness.valid = true;
    const bool force_degamma = graphics.ReadyForceDegamma(sw_stage);
    if (sw_stage == u32(Shader::SwStage::Vertex)) {
        if (const auto* motion = graphics.V2MotionPlan(sw_stage); motion != nullptr) {
            witness.motion_instance_matrix = motion->has_instance_matrix;
        }
    }
    u32 image_ordinal = 0;
    u32 sampler_ordinal = 0;
    for (const ShaderV2::DescriptorBinding& descriptor : graphics.V2Descriptors(sw_stage)) {
        if (descriptor.kind == ShaderV2::DescriptorKind::StorageImage) {
            ++image_ordinal;
            witness.has_storage_image = true;
            continue;
        }
        if (descriptor.kind == ShaderV2::DescriptorKind::SampledImage ||
            descriptor.kind == ShaderV2::DescriptorKind::Sampler) {
            const bool is_image = descriptor.kind == ShaderV2::DescriptorKind::SampledImage;
            const u32 ord = is_image ? image_ordinal++ : sampler_ordinal++;
            // A stage that compiled a Ready module reads every sampled image and sampler through
            // the set-1 arrays (its translator runs with bindless off, so DescriptorBinding::
            // bindless describes the other module and says nothing here); each has the compile-
            // time key the module specialized. A stage without a Ready module has no key and
            // takes the old path, where its own module names the resource.
            if (!descriptor.has_ready_spec_key) {
                if (graphics.UsesReady()) {
                    witness.valid = false;
                    return witness;
                }
                continue;
            }
            WitnessResource resource{};
            resource.kind = u8(descriptor.kind);
            resource.dwords = descriptor.dwords;
            resource.usage = descriptor.usage;
            resource.sampler_edits = descriptor.sampler_edits;
            resource.table_mask = descriptor.table_mask;
            resource.bindless_kind =
                WitnessKeyEnabled() ? descriptor.bindless_kind
                                    : (descriptor.bindless ? descriptor.bindless_kind : u8{0});
            resource.ordinal = ord < 255u ? u8(ord) : u8(255u);
            resource.force_degamma = force_degamma;
            resource.apply_scene_mip_bias = descriptor.apply_scene_mip_bias;
            resource.expected_spec_key = descriptor.ready_spec_key;
            resource.source = descriptor.source;
            resource.table_offset = descriptor.table_offset;
            resource.immediate = descriptor.immediate;
            witness.ready_resources.push_back(resource);
            continue;
        }
        if (descriptor.kind != ShaderV2::DescriptorKind::StorageBuffer) {
            continue;
        }
        WitnessBuffer buffer{};
        buffer.kind = u8(descriptor.kind);
        buffer.dwords = descriptor.dwords;
        buffer.usage = descriptor.usage;
        buffer.table_mask = descriptor.table_mask;
        buffer.source = descriptor.source;
        buffer.table_offset = descriptor.table_offset;
        buffer.immediate = descriptor.immediate;
        // The motion class needs every V# the plan binds, not only the format-bearing ones:
        // a bone palette or an instance matrix is an unformatted buffer.
        witness.storage_buffers.push_back(buffer);
        if ((descriptor.usage & u16(GcnV2::Plan::UsageFormatted)) != 0) {
            witness.formatted_buffers.push_back(buffer);
        }
    }
    return witness;
}

/// A publication that is ineligible only because its formats could not be witnessed (a V# table
/// not yet mapped on the publication draw): a later draw may resolve them, so the early return
/// below lets it publish again. Other ineligible reasons are static and stop the retries.
inline constexpr u8 kIneligibleWitness = 32;

void NotePublishPipeline(const Pipeline& pipeline, const GraphicsPipeline& graphics,
                         const Gcn::Regs& regs, vk::Pipeline bine_sourceHandle) noexcept {
    if (!g_initialized.load(std::memory_order_acquire) || g_instance == nullptr) {
        return;
    }
    const bool is_multistage = graphics.IsMultiStageReady();
    if (!pipeline.UsesReady() || (is_multistage && !MultistageEnabled())) {
        return;
    }
    const StagePrograms progs = ResolveStagePrograms(regs);
    if (!progs.valid_mode || progs.vertex_pgm == 0) {
        return;
    }
    const GraphicsPipelineKey& key = graphics.GetGraphicsKey();
    bool any_vertex_format = false;
    for (const vk::Format format : key.vertex_buffer_formats) {
        if (format != vk::Format::eUndefined) {
            any_vertex_format = true;
            break;
        }
    }
    const bool hw_vertex_input = HwVfetchEnabled() && g_caps.dynamic_vertex_input &&
                                 !graphics.VertexPulled() &&
                                 graphics.GetFetchShader().has_value() &&
                                 !graphics.GetFetchShader()->attributes.empty();
    // A pipeline declares zero Vulkan vertex inputs when it pulls its attributes itself or has
    // no fetch shader at all; with dynamic vertex input the key's formats may be empty even when
    // the shader still expects vs_in_attr* inputs, so a non-pulled pipeline stays ineligible
    // unless BB_GAME_VK_DIRECT_HW_VFETCH is enabled.
    const bool no_vertex_input =
        graphics.VertexPulled() || (!graphics.GetFetchShader().has_value() && !any_vertex_format);
    const u32 prim = u32(regs.primitive_type);
    const u64 vs_pgm_addr = progs.vertex_pgm;
    const u64 ps_pgm_addr = progs.ps_pgm;
    const u64 hs_pgm_addr = progs.hs_pgm;
    const u64 ds_pgm_addr = progs.ds_pgm;
    const u64 gs_pgm_addr = progs.gs_pgm;
    // The exact key names the fetch shader this pipeline was selected for: one (vs, ps) pair is
    // used with several uber-shader fetch layouts, and the vertices a draw reads come from the
    // one its own user data points to now, not from whichever variant was published first.
    const Shader::Info& vs_info = graphics.GetStage(Shader::SwStage::Vertex);
    const s32 fetch_sgpr_base =
        vs_info.has_fetch_shader ? s32(vs_info.fetch_shader_sgpr_base) : -1;
    // The recording threads read this instead of the shader cache, which the GPU thread owns.
    PublishProgramFetch(vs_pgm_addr, fetch_sgpr_base);
    u64 fetch_addr = 0;
    if (fetch_sgpr_base >= 0 && u32(fetch_sgpr_base) + 1 < Gcn::NUM_USER_DATA) {
        const auto& ud = progs.vertex_prog->user_data;
        fetch_addr =
            (u64(ud[u32(fetch_sgpr_base)]) | (u64(ud[u32(fetch_sgpr_base) + 1]) << 32)) &
            kFetchAddressMask;
    }
    const u64 static_regs_hash = HashGamePipelineStaticState(regs, prim);
    const u64 dynamic_base_hash = HashDynamicBaseState(regs);
    const auto stage_ud = [](const Gcn::ShaderProgram* prog) -> std::span<const u32> {
        return prog != nullptr ? std::span<const u32>{prog->user_data} : std::span<const u32>{};
    };
    u64 pre_witness = 0;
    bool pre_witness_ok = !(WitnessEnabled() && WitnessKeyEnabled());
    if (!pre_witness_ok) {
        pre_witness_ok =
            TryComputeDrawWitness(vs_pgm_addr, ps_pgm_addr, hs_pgm_addr, ds_pgm_addr, gs_pgm_addr,
                                  fetch_addr, progs.vertex_prog->user_data,
                                  stage_ud(progs.ps_prog), stage_ud(progs.hs_prog),
                                  stage_ud(progs.ds_prog), stage_ud(progs.gs_prog), nullptr,
                                  pre_witness) == WitnessCheck::Match;
    }
    // The GPU thread calls this for every draw of the pipeline. While an eligible entry already
    // describes this draw's static state and either its dynamic state or the bounded refresh
    // budget is spent, a new copy would be dropped by PublishPipeline; skip `Handle()` (which
    // may compile) and the allocation instead of freezing the first snapshot forever.
    if (pre_witness_ok &&
        HasStableEntry(vs_pgm_addr, ps_pgm_addr, static_regs_hash, fetch_addr,
                       dynamic_base_hash, key.motion_vectors != 0, hs_pgm_addr, ds_pgm_addr,
                       gs_pgm_addr, pre_witness)) {
        return;
    }
    // An entry that is ineligible for a static reason (formats, no plan, ...) would be dropped
    // by PublishPipeline as well: the recording threads would otherwise allocate and lock on
    // every draw of such a pipeline for nothing. A witness-only refusal may be transient (a V#
    // table not yet mapped), so a later draw retries it.
    if (pre_witness_ok) {
        if (const PublishedPipeline* existing =
                FindPipeline(vs_pgm_addr, ps_pgm_addr, static_regs_hash, fetch_addr,
                             key.motion_vectors != 0, hs_pgm_addr, ds_pgm_addr, gs_pgm_addr,
                             pre_witness);
            existing != nullptr && !existing->eligible &&
            existing->ineligible_flags != kIneligibleWitness) {
            return;
        }
    }
    auto entry = std::make_unique<PublishedPipeline>();
    entry->handle = pipeline.Handle();
    if (!entry->handle) {
        return;
    }
    // BB_GAME_VK_DIRECT verify: the recording threads name the pipeline the catalog published
    // (the pulled twin), while the verify walk draws the pipeline the inline selection picked
    // (the hardware-fetch form). Both threads must still agree on the draw's selection, so the
    // entry carries the drawn pipeline's handle for VerifyPipeline to compare against.
    entry->source_handle = bine_sourceHandle ? bine_sourceHandle : entry->handle;
    entry->pipeline = &graphics;
    u32 plan_id = kInvalidPlanId;
    const bool has_plan =
        V2Ready::GpuFlatPrepUsable() && V2Ready::GpuPrepEnsurePlanId(pipeline, plan_id);
    entry->plan_id = has_plan ? plan_id : kInvalidPlanId;
    entry->multistage = is_multistage;
    // The pipeline's own rendering info (key-derived) is what the secondary's inheritance info
    // must repeat (VUID-vkCmdDraw-colorAttachmentCount-06179); deriving it from the register
    // file again is what could drift.
    FillPipelineRenderingFormats(*g_instance, key, entry->formats);
    const bool formats_ok =
        entry->formats.num_color_attachments != 0 ||
        entry->formats.depth_format != vk::Format::eUndefined ||
        entry->formats.stencil_format != vk::Format::eUndefined;
    entry->formats_hash = HashRenderingFormats(entry->formats);
    entry->static_regs_hash = static_regs_hash;
    entry->plain_static_hash = HashGamePipelineStaticStateNoFormats(regs, prim);
    entry->inherited_state_hash = HashInheritedPassState(regs);
    entry->dynamic_base_hash = dynamic_base_hash;
    entry->prim_topology = prim;
    entry->vgt_shader_stages_en = u8(regs.stage_enable.raw);
    entry->vs_pgm_addr = vs_pgm_addr;
    entry->ps_pgm_addr = ps_pgm_addr;
    entry->hs_pgm_addr = hs_pgm_addr;
    entry->ds_pgm_addr = ds_pgm_addr;
    entry->gs_pgm_addr = gs_pgm_addr;
    entry->fetch_addr = fetch_addr;
    entry->fetch_sgpr_base = fetch_sgpr_base;
    // The fetch attributes the witness resolves per draw (their V# word 3), plus the static
    // layout hash: the pair's own user data names the table each attribute reads.
    const auto& fetch = graphics.GetFetchShader();
    entry->fetch_spec_hash = FetchWitnessSpec(fetch.has_value() ? &*fetch : nullptr);
    entry->fetch_vertex_offset_sgpr =
        fetch.has_value() ? fetch->vertex_offset_sgpr : -1;
    entry->fetch_instance_offset_sgpr =
        fetch.has_value() ? fetch->instance_offset_sgpr : -1;
    if (fetch.has_value()) {
        entry->fetch_attributes.reserve(fetch->attributes.size());
        for (const Shader::Gcn::VertexAttribute& attr : fetch->attributes) {
            entry->fetch_attributes.push_back(WitnessAttribute{
                .sgpr_base = attr.sgpr_base,
                .dword_offset = attr.dword_offset,
                .data_format = attr.data_format,
                .num_format = attr.num_format,
                .inst_offset = attr.inst_offset,
                .semantic = attr.semantic,
                .instance_data = attr.instance_data,
            });
        }
    }
    entry->motion_vectors = key.motion_vectors != 0;
    entry->scene_mip_bias = graphics.UsesReadySceneMipBias();
    CaptureRegSnapshot(regs, entry->snapshot);
    entry->write_masks = key.write_masks;
    // The format witness: publish the programs' plans first (the recording threads find the
    // entry and then the plans; the entry's release store orders them), then hash this draw's
    // V# words. A plan that cannot name the stage's formats makes the entry ineligible.
    bool witness_ok = !WitnessEnabled();
    if (WitnessEnabled()) {
        const ProgramWitness vs_witness =
            MakeProgramWitness(graphics, u32(Shader::SwStage::Vertex));
        ProgramWitness ps_witness;
        ProgramWitness hs_witness;
        ProgramWitness ds_witness;
        ProgramWitness gs_witness;
        if (ps_pgm_addr != 0) {
            ps_witness = MakeProgramWitness(graphics, u32(Shader::SwStage::Fragment));
        }
        if (hs_pgm_addr != 0) {
            hs_witness = MakeProgramWitness(graphics, u32(Shader::SwStage::TessellationControl));
        }
        if (ds_pgm_addr != 0) {
            ds_witness = MakeProgramWitness(graphics, u32(Shader::SwStage::TessellationEval));
        }
        if (gs_pgm_addr != 0) {
            gs_witness = MakeProgramWitness(graphics, u32(Shader::SwStage::Geometry));
        }
        // A depth-only draw has no fragment stage to name.
        const bool plans_ok =
            vs_witness.valid && (ps_pgm_addr == 0 || ps_witness.valid) &&
            (hs_pgm_addr == 0 || hs_witness.valid) && (ds_pgm_addr == 0 || ds_witness.valid) &&
            (gs_pgm_addr == 0 || gs_witness.valid);
        if (plans_ok) {
            entry->vs_ready_spec_keys.reserve(vs_witness.ready_resources.size());
            for (const WitnessResource& res : vs_witness.ready_resources) {
                entry->vs_ready_spec_keys.push_back(res.expected_spec_key);
            }
            if (ps_pgm_addr != 0) {
                entry->ps_ready_spec_keys.reserve(ps_witness.ready_resources.size());
                for (const WitnessResource& res : ps_witness.ready_resources) {
                    entry->ps_ready_spec_keys.push_back(res.expected_spec_key);
                }
            }
            // The witness must be computed from the same data a recording thread will read: the
            // plans are local here (the publication's V# tables are live), so compute directly.
            const std::span<const u32> hs_ud =
                progs.hs_prog != nullptr ? std::span<const u32>{progs.hs_prog->user_data}
                                         : std::span<const u32>{};
            const std::span<const u32> ds_ud =
                progs.ds_prog != nullptr ? std::span<const u32>{progs.ds_prog->user_data}
                                         : std::span<const u32>{};
            const std::span<const u32> gs_ud =
                progs.gs_prog != nullptr ? std::span<const u32>{progs.gs_prog->user_data}
                                         : std::span<const u32>{};
            u64 witness = 0;
            witness_ok = ComputeDrawWitness(
                entry->fetch_spec_hash, entry->fetch_attributes, vs_witness,
                ps_pgm_addr != 0 ? &ps_witness : nullptr, hs_pgm_addr != 0 ? &hs_witness : nullptr,
                ds_pgm_addr != 0 ? &ds_witness : nullptr, gs_pgm_addr != 0 ? &gs_witness : nullptr,
                progs.vertex_prog->user_data, stage_ud(progs.ps_prog), hs_ud, ds_ud, gs_ud,
                nullptr, witness, /*use_expected_spec=*/true);
            entry->witness = witness;
        }
        entry->witness_valid = witness_ok;
        if (fetch_addr != 0) {
            FetchWitness fw;
            fw.fetch_spec_hash = entry->fetch_spec_hash;
            fw.attributes = entry->fetch_attributes;
            fw.valid = true;
            PublishFetchWitness(fetch_addr, std::move(fw));
        }
        PublishProgramWitness(vs_pgm_addr, vs_witness);
        if (ps_pgm_addr != 0) {
            PublishProgramWitness(ps_pgm_addr, ps_witness);
        }
        if (hs_pgm_addr != 0) {
            PublishProgramWitness(hs_pgm_addr, hs_witness);
        }
        if (ds_pgm_addr != 0) {
            PublishProgramWitness(ds_pgm_addr, ds_witness);
        }
        if (gs_pgm_addr != 0) {
            PublishProgramWitness(gs_pgm_addr, gs_witness);
        }
    }
    // A motion-vector pipeline is eligible like any other: the recording thread admits only its
    // gated static class (the directory key carries the bit, and a dynamic draw falls back). A
    // pipeline without the format witness cannot name that class, so it stays out.
    entry->hw_vertex_input = hw_vertex_input;
    entry->eligible = formats_ok && has_plan && (no_vertex_input || hw_vertex_input) &&
                      witness_ok && (WitnessEnabled() || !entry->motion_vectors);
    // What made the entry ineligible, bit by bit: 1 formats, 2 no plan, 4 a fixed-function
    // vertex input, 8 a Ready pipeline that does not pull its attributes, 16 a motion-vector
    // pipeline without a format witness (BB_GAME_VK_DIRECT_WITNESS=0), 32 a format witness that
    // could not be read (or a stage without a v2 plan).
    entry->ineligible_flags = entry->eligible
                                  ? u8{0}
                                  : u8((formats_ok ? 0 : 1) | (has_plan ? 0 : 2) |
                                       ((no_vertex_input || hw_vertex_input) ? 0 : 4) |
                                       ((graphics.VertexPulled() || hw_vertex_input) ? 0 : 8) |
                                       (entry->motion_vectors && !WitnessEnabled() ? 16 : 0) |
                                       (witness_ok ? 0 : kIneligibleWitness));
    PublishPipeline(std::move(entry));
}

namespace {

const PublishedPipeline* FindPublishedForGraphics(const GraphicsPipeline& graphics,
                                                  const Gcn::Regs& regs) noexcept {
    const StagePrograms progs = ResolveStagePrograms(regs);
    if (!progs.valid_mode || progs.vertex_pgm == 0) {
        return nullptr;
    }
    const u32 prim = u32(regs.primitive_type);
    const Shader::Info& vs_info = graphics.GetStage(Shader::SwStage::Vertex);
    const s32 fetch_sgpr_base =
        vs_info.has_fetch_shader ? s32(vs_info.fetch_shader_sgpr_base) : -1;
    u64 fetch_addr = 0;
    if (fetch_sgpr_base >= 0 && u32(fetch_sgpr_base) + 1 < Gcn::NUM_USER_DATA) {
        const auto& ud = progs.vertex_prog->user_data;
        fetch_addr =
            (u64(ud[u32(fetch_sgpr_base)]) | (u64(ud[u32(fetch_sgpr_base) + 1]) << 32)) &
            kFetchAddressMask;
    }
    const u64 static_regs_hash = HashGamePipelineStaticState(regs, prim);
    u64 witness = 0;
    if (WitnessEnabled() && WitnessKeyEnabled()) {
        const auto stage_ud = [](const Gcn::ShaderProgram* prog) -> std::span<const u32> {
            return prog != nullptr ? std::span<const u32>{prog->user_data}
                                   : std::span<const u32>{};
        };
        if (TryComputeDrawWitness(progs.vertex_pgm, progs.ps_pgm, progs.hs_pgm, progs.ds_pgm,
                                  progs.gs_pgm, fetch_addr, progs.vertex_prog->user_data,
                                  stage_ud(progs.ps_prog), stage_ud(progs.hs_prog),
                                  stage_ud(progs.ds_prog), stage_ud(progs.gs_prog), nullptr,
                                  witness) != WitnessCheck::Match) {
            return nullptr;
        }
    }
    return FindPipeline(progs.vertex_pgm, progs.ps_pgm, static_regs_hash, fetch_addr,
                        graphics.GetGraphicsKey().motion_vectors != 0, progs.hs_pgm, progs.ds_pgm,
                        progs.gs_pgm, witness);
}

} // namespace

bool NeedsPulledTwin(const GraphicsPipeline& graphics, const Gcn::Regs& regs) noexcept {
    if (!HwVfetchTwinEnabled() && !StaticsMaskEnabled() && !GpuVbIbEnabled()) {
        return false;
    }
    const PublishedPipeline* const existing = FindPublishedForGraphics(graphics, regs);
    if (existing == nullptr || !existing->eligible || !existing->hw_vertex_input ||
        existing->twin_ready.load(std::memory_order_relaxed) ||
        existing->twin_unavailable.load(std::memory_order_relaxed)) {
        return false;
    }
    return (HwVfetchTwinEnabled() && existing->gpu_vb_rejected.load(std::memory_order_acquire)) ||
           ((StaticsMaskEnabled() || GpuVbIbEnabled()) &&
            existing->vfetch_rejected.load(std::memory_order_acquire));
}

void AttachPulledTwin(const GraphicsPipeline& graphics, const GraphicsPipeline& twin,
                      const Gcn::Regs& regs) noexcept {
    const PublishedPipeline* const existing = FindPublishedForGraphics(graphics, regs);
    if (existing == nullptr || !existing->hw_vertex_input ||
        existing->twin_ready.load(std::memory_order_relaxed)) {
        return;
    }
    if (&twin == &graphics || !twin.UsesReady() || !twin.VertexPulled()) {
        existing->twin_unavailable.store(true, std::memory_order_relaxed);
        return;
    }
    const vk::Pipeline twin_handle = twin.Handle();
    u32 twin_plan_id = kInvalidPlanId;
    if (!twin_handle || !V2Ready::GpuFlatPrepUsable() ||
        !V2Ready::GpuPrepEnsurePlanId(twin, twin_plan_id) || twin_plan_id == kInvalidPlanId) {
        return;
    }
    existing->twin_pipeline = &twin;
    existing->twin_handle = twin_handle;
    existing->twin_plan_id = twin_plan_id;
    existing->twin_ready.store(true, std::memory_order_release);
    g_count.vfetch_twins_attached.fetch_add(1, std::memory_order_relaxed);
}

void PublishDrawEnv(const Instance& instance, Scheduler& scheduler, u32 page_shift,
                    u32 scene_size, u32 motion_param, const float target_scale[2],
                    bool jitter_zero, bool jitter_scene, const float jitter_ndc[2],
                    u64 ui_color_addr, u64 ui_depth_addr, u32 ui_guest_width, u32 ui_guest_height,
                    u32 ui_output_width, u32 ui_output_height, bool ui_native_ui) noexcept {
    (void)scheduler;
    if (!g_initialized.load(std::memory_order_acquire)) {
        return;
    }
    PassEnv env{};
    // PublishPassEnv compares the whole struct: every padding byte must be deterministic.
    std::memset(&env, 0, sizeof(env));
    env.ready_layout = V2Ready::PipelineLayout();
    env.bindless_set = Bindless::Available() ? Bindless::Set() : vk::DescriptorSet{};
    env.ready_set = V2Ready::Set();
    env.table_epoch = V2Ready::PublishedEpoch();
    env.table_masks = V2Ready::PublishedTableMasks();
    env.zero_bda = V2Ready::ZeroBda();
    env.single_rows_base = RowsBaseBda();
    env.page_shift = page_shift;
    env.scene_size = scene_size;
    env.ui_motion_param = motion_param;
    env.target_scale[0] = target_scale[0];
    env.target_scale[1] = target_scale[1];
    env.jitter_zero = jitter_zero;
    env.jitter_scene = jitter_scene;
    env.jitter_ndc[0] = jitter_ndc[0];
    env.jitter_ndc[1] = jitter_ndc[1];
    // The scene mip bias decides whether a G-buffer Ready module may draw at all (RecordAllowed);
    // the recording threads see it through the environment so they can fall back per draw.
    env.scene_mip_bias_active = V2Ready::SceneMipBiasActive();
    // The jitter buffer holds one frame's phase; RecordDraw refuses a scene span recorded against
    // another frame's value (the inline path republishes the live one).
    env.frame = BbStats::gpu_frames.load(std::memory_order_relaxed);
    env.invalidation_epoch = V2Ready::InvalidationEpoch();
    env.ui_color_addr = ui_color_addr;
    env.ui_depth_addr = ui_depth_addr;
    env.ui_guest_width = ui_guest_width;
    env.ui_guest_height = ui_guest_height;
    env.ui_output_width = ui_output_width;
    env.ui_output_height = ui_output_height;
    env.ui_native_ui = ui_native_ui ? 1u : 0u;
    env.caps = g_caps;
    env.caps.max_viewport_width = instance.GetMaxViewportWidth();
    env.caps.max_viewport_height = instance.GetMaxViewportHeight();
    PublishPassEnv(env);
}

static std::atomic<u32> g_scale_or_scene_report_budget{0};

namespace {
void ReportNonReadyGroups(u64 frames, u64 total) noexcept;
}

void Report() noexcept {
    if (!Enabled()) {
        return;
    }
    g_scale_or_scene_report_budget.store(0, std::memory_order_relaxed);
    ResetVerifyWindow();
    u64 observed_ctx = 0;
    u64 recorded_ctx = 0;
    u64 report_flushes = 0;
    u64 report_batched_spans = 0;
    u64 report_in_pass_spans = 0;
    {
        std::size_t contexts = 0;
        u64 owned = 0;
        u64 free_cmds = 0;
        u64 returned = 0;
        std::array<u64, kRecordProfCount> record_ns{};
        std::array<u64, kRecordProfCount> record_calls{};
        {
            // Snapshot the registry and drop its lock: a context's ctx_mutex is taken one at a
            // time afterwards (ctx_mutex -> return_mutex is the only nesting allowed here).
            std::vector<std::shared_ptr<GameThreadCtx>> registry;
            {
                std::scoped_lock lock{g_registry_mutex};
                registry = g_registry;
            }
            contexts = registry.size();
            for (const std::shared_ptr<GameThreadCtx>& ctx : registry) {
                std::scoped_lock ctx_lk{ctx->ctx_mutex};
                std::scoped_lock entries{ctx->return_mutex};
                owned += ctx->owned.size();
                free_cmds += ctx->free_cmds.size();
                returned += ctx->returned.size();
                observed_ctx += ctx->observed_draws;
                recorded_ctx += ctx->recorded_draws;
                ctx->observed_draws = 0;
                ctx->recorded_draws = 0;
                for (u32 i = 0; i < kRecordProfCount; ++i) {
                    record_ns[i] += ctx->prof_ns[i].exchange(0, std::memory_order_relaxed);
                    record_calls[i] += ctx->prof_calls[i].exchange(0, std::memory_order_relaxed);
                }
            }
        }
        if (ProfileEnabled()) {
            static constexpr std::array<const char*, kRecordProfCount> kRecordProfNames{{
                "hook",       "walk_to",      "record_draw", "read_env",      "state_decode",
                "path_a",     "path_b_lookup", "witness",    "seed_apply",    "hash_static",
                "register_res", "resolve_vb", "resolve_index", "span_begin",  "prep_row",
                "hash_dynamic", "vk_record",  "vk_calls",    "vk_begin_end",  "publish",
                "delta_commit", "observe_range",
            }};
            std::printf("Game VK direct record profile (report interval, game threads):");
            for (u32 i = 0; i < kRecordProfCount; ++i) {
                std::printf(" %s %.2fms/%llu=%.2fus", kRecordProfNames[i],
                            double(record_ns[i]) / 1.0e6, (unsigned long long)record_calls[i],
                            record_calls[i] != 0
                                ? double(record_ns[i]) / double(record_calls[i]) / 1.0e3
                                : 0.0);
            }
            std::printf("\n");
        }
        u64 buckets = 0;
        if (g_spans) {
            for (SpanBucket& bucket : *g_spans) {
                std::scoped_lock lock{bucket.mutex};
                buckets += bucket.spans.size();
            }
        }
        const u64 flushes = g_count.batch_flushes.exchange(0, std::memory_order_relaxed);
        const u64 batched_spans =
            g_count.batched_spans.exchange(0, std::memory_order_relaxed);
        const u64 batched_chunks =
            g_count.batched_chunks.exchange(0, std::memory_order_relaxed);
        const u64 batched_dispatches =
            g_count.batched_dispatches.exchange(0, std::memory_order_relaxed);
        const u64 predispatch_waves =
            g_count.predispatch_waves.exchange(0, std::memory_order_relaxed);
        const u64 predispatch_chunks =
            g_count.predispatch_chunks.exchange(0, std::memory_order_relaxed);
        const u64 predispatch_dispatches =
            g_count.predispatch_dispatches.exchange(0, std::memory_order_relaxed);
        const u64 in_pass_spans = g_count.in_pass_spans.exchange(0, std::memory_order_relaxed);
        report_flushes = flushes;
        report_batched_spans = batched_spans;
        report_in_pass_spans = in_pass_spans;
        std::printf("Game VK direct pool: contexts %zu, owned %llu, free %llu, returned %llu, "
                    "buckets %llu; batches %llu flushes, %llu spans (%.1f spans/batch), %llu "
                    "chunks -> %llu dispatches (%.1f dispatches/batch); predispatch %llu waves, "
                    "%llu chunks -> %llu dispatches, %llu in-pass spans\n",
                    contexts, (unsigned long long)owned, (unsigned long long)free_cmds,
                    (unsigned long long)returned, (unsigned long long)buckets,
                    (unsigned long long)flushes, (unsigned long long)batched_spans,
                    flushes != 0 ? double(batched_spans) / double(flushes) : 0.0,
                    (unsigned long long)batched_chunks,
                    (unsigned long long)batched_dispatches,
                    flushes != 0 ? double(batched_dispatches) / double(flushes) : 0.0,
                    (unsigned long long)predispatch_waves,
                    (unsigned long long)predispatch_chunks,
                    (unsigned long long)predispatch_dispatches,
                    (unsigned long long)in_pass_spans);
        if (HostPrepEnabled()) {
            const HostPrepStats hp = TakeHostPrepStats();
            const u64 f_multi = g_count.hp_fail_multi.exchange(0, std::memory_order_relaxed);
            const u64 f_stor = g_count.hp_fail_storage.exchange(0, std::memory_order_relaxed);
            const u64 f_pend = g_count.hp_fail_pending.exchange(0, std::memory_order_relaxed);
            const u64 f_ord8 = g_count.hp_fail_ord8.exchange(0, std::memory_order_relaxed);
            const u64 f_snap = g_count.hp_fail_snap.exchange(0, std::memory_order_relaxed);
            std::printf("Game VK direct host_prep: marked %llu, skipped %llu, not_hp %llu, "
                        "stale(table=%llu inv=%llu set=%llu snap=%llu) "
                        "fail(multi=%llu stor=%llu pend=%llu ord8=%llu snap=%llu)\n",
                        (unsigned long long)hp.chunks_marked,
                        (unsigned long long)hp.chunks_skipped,
                        (unsigned long long)hp.not_host_prepped,
                        (unsigned long long)hp.stale_table_epoch,
                        (unsigned long long)hp.stale_inv_epoch,
                        (unsigned long long)hp.stale_ready_set,
                        (unsigned long long)hp.stale_snapshot,
                        (unsigned long long)f_multi,
                        (unsigned long long)f_stor,
                        (unsigned long long)f_pend,
                        (unsigned long long)f_ord8,
                        (unsigned long long)f_snap);
        }
    }
    if (ProfileEnabled()) {
        static constexpr std::array<const char*, u32(DirectProf::Count)> kProfNames{{
            "try_take_span", "try_execute_span", "execute_span", "flush_batch",
            "apply_delta",   "inline_draw",      "compute_dispatch", "submit_signals",
        }};
        std::printf("Game VK direct profile (5 s):");
        for (u32 i = 0; i < u32(DirectProf::Count); ++i) {
            const u64 ns = g_count.prof_ns[i].exchange(0, std::memory_order_relaxed);
            const u64 calls = g_count.prof_calls[i].exchange(0, std::memory_order_relaxed);
            std::printf(" %s %.2fms/%llu=%.2fus", kProfNames[i], double(ns) / 1.0e6,
                        (unsigned long long)calls,
                        calls != 0 ? double(ns) / double(calls) / 1.0e3 : 0.0);
        }
        std::printf("\n");
    }
    const u64 published = g_count.spans_published.exchange(0, std::memory_order_relaxed);
    const u64 taken = g_count.spans_taken.exchange(0, std::memory_order_relaxed);
    const u64 executed = g_count.spans_executed.exchange(0, std::memory_order_relaxed);
    const u64 recorded = recorded_ctx;
    const u64 observed = observed_ctx;
    const ZeroAbCountersSnapshot zero_ab = TakeZeroAbSnapshot();
    if (published == 0 && taken == 0 && recorded == 0 && observed == 0) {
        ReportHookDirect();
        return;
    }
    const u64 zero_ab_executed = zero_ab.span_draws + zero_ab.inline_draws;
    const double zero_ab_per_frame =
        zero_ab.frames != 0 ? double(zero_ab_executed) / double(zero_ab.frames) : 0.0;
    const double no_ab_pct =
        zero_ab_executed != 0 ? (100.0 * double(zero_ab.span_draws) / double(zero_ab_executed))
                              : 0.0;
    const double ab_inline_pct =
        zero_ab_executed != 0 ? (100.0 * double(zero_ab.inline_draws) / double(zero_ab_executed))
                              : 0.0;
    std::printf("Zero-AB: executed %llu (%.1f/f) | no_ab %llu (%.1f%%) | ab_inline %llu (%.1f%%) "
                "| special_filter %llu\n",
                (unsigned long long)zero_ab_executed, zero_ab_per_frame,
                (unsigned long long)zero_ab.span_draws, no_ab_pct,
                (unsigned long long)zero_ab.inline_draws, ab_inline_pct,
                (unsigned long long)zero_ab.special_filter);
    std::printf("Zero-AB inline breakdown: rec_witness %llu, rec_ce %llu, rec_statics %llu, "
                "rec_fetch %llu, rec_nocand_multistage %llu, rec_nocand_nonready %llu, "
                "rec_nocand_ready %llu, rec_vfetch %llu, rec_index %llu, rec_indirect %llu, "
                "rec_multistage_row %llu, rec_other %llu, exec_mem_vb %llu, exec_mem_ib %llu, "
                "exec_other %llu, exec_evicted %llu, span_not_taken %llu, not_recorded %llu\n",
                (unsigned long long)zero_ab.rec_witness,
                (unsigned long long)zero_ab.rec_ce,
                (unsigned long long)zero_ab.rec_statics,
                (unsigned long long)zero_ab.rec_fetch,
                (unsigned long long)zero_ab.rec_nocand_multistage,
                (unsigned long long)zero_ab.rec_nocand_nonready,
                (unsigned long long)zero_ab.rec_nocand_ready,
                (unsigned long long)zero_ab.rec_vfetch,
                (unsigned long long)zero_ab.rec_index,
                (unsigned long long)zero_ab.rec_indirect,
                (unsigned long long)zero_ab.rec_multistage_row,
                (unsigned long long)zero_ab.rec_other,
                (unsigned long long)zero_ab.exec_mem_vb,
                (unsigned long long)zero_ab.exec_mem_ib,
                (unsigned long long)zero_ab.exec_other,
                (unsigned long long)zero_ab.exec_evicted,
                (unsigned long long)zero_ab.span_not_taken,
                (unsigned long long)zero_ab.not_recorded);
    {
        const double no_a_pct = zero_ab_executed != 0
                                    ? (100.0 * double(zero_ab.no_a_draws) / double(zero_ab_executed))
                                    : 0.0;
        const u64 total_dwords = zero_ab.dcb_dwords_skipped + zero_ab.dcb_dwords_fast_packets +
                                 zero_ab.dcb_dwords_non_draw;
        const auto dwords_pct = [total_dwords](u64 n) {
            return total_dwords != 0 ? (100.0 * double(n) / double(total_dwords)) : 0.0;
        };
        const u64 total_submits = zero_ab.shadow_skipped_submits + zero_ab.shadow_run_submits;
        const double shadow_skip_pct =
            total_submits != 0
                ? (100.0 * double(zero_ab.shadow_skipped_submits) / double(total_submits))
                : 0.0;
        const double flushes_per_frame =
            zero_ab.frames != 0 ? double(report_flushes) / double(zero_ab.frames) : 0.0;
        const double spans_per_batch =
            report_flushes != 0 ? double(report_batched_spans) / double(report_flushes) : 0.0;
        const double in_pass_pct =
            executed != 0 ? (100.0 * double(report_in_pass_spans) / double(executed)) : 0.0;
        std::printf(
            "Zero-AB Stage-A: no_a %llu/%llu (%.1f%%) | dcb_dwords skipped %.1f%% "
            "(fast_packets %.1f%%, non_draw %.1f%%) | shadow_skipped %.1f%% (%llu/%llu submits) | "
            "span_flushes %.1f/f (%.1f spans/batch, %.1f%% in-pass)\n",
            (unsigned long long)zero_ab.no_a_draws, (unsigned long long)zero_ab_executed, no_a_pct,
            dwords_pct(zero_ab.dcb_dwords_skipped), dwords_pct(zero_ab.dcb_dwords_fast_packets),
            dwords_pct(zero_ab.dcb_dwords_non_draw), shadow_skip_pct,
            (unsigned long long)zero_ab.shadow_skipped_submits, (unsigned long long)total_submits,
            flushes_per_frame, spans_per_batch, in_pass_pct);
    }
    if ((zero_ab.exec_mem_src_vb | zero_ab.exec_mem_src_ib | zero_ab.exec_mem_false_col |
         zero_ab.exec_mem_true_vb | zero_ab.exec_mem_true_ib | zero_ab.gpu_vb_twin_draws |
         zero_ab.gpu_vb_hw_draws | zero_ab.gpu_ib_mirror_draws) != 0) {
        std::printf("Zero-AB exec_mem detail: src_vb %llu, src_ib %llu, false_col %llu, "
                    "true_vb %llu, true_ib %llu, per_va_twin %llu, gpu_vb_hw %llu, mirror_ib %llu\n",
                    (unsigned long long)zero_ab.exec_mem_src_vb,
                    (unsigned long long)zero_ab.exec_mem_src_ib,
                    (unsigned long long)zero_ab.exec_mem_false_col,
                    (unsigned long long)zero_ab.exec_mem_true_vb,
                    (unsigned long long)zero_ab.exec_mem_true_ib,
                    (unsigned long long)zero_ab.gpu_vb_twin_draws,
                    (unsigned long long)zero_ab.gpu_vb_hw_draws,
                    (unsigned long long)zero_ab.gpu_ib_mirror_draws);
    }
    if (V2ReadyCensus::Enabled() && zero_ab.rec_nocand_nonready != 0) {
        ReportNonReadyGroups(zero_ab.frames, zero_ab.rec_nocand_nonready);
    }
    const DirectoryCounters dir = GetDirectoryCounters();
    std::printf("Game VK direct (%s): %llu spans published, %llu taken, %llu executed, "
                "%llu/%llu draws recorded, %.1f draws/span, directory %llu pipelines, %llu "
                "templates, %llu ambiguous, %llu full\n",
                ModeName(), (unsigned long long)published, (unsigned long long)taken,
                (unsigned long long)executed, (unsigned long long)recorded,
                (unsigned long long)observed,
                published != 0 ? double(recorded) / double(published) : 0.0,
                (unsigned long long)dir.published, (unsigned long long)dir.templates,
                (unsigned long long)dir.ambiguous, (unsigned long long)dir.full);
    std::printf("Game VK direct base offsets: %llu draws with a fetch base vertex, %llu with a "
                "base instance\n",
                (unsigned long long)g_count.draw_base_vertex.exchange(0, std::memory_order_relaxed),
                (unsigned long long)g_count.draw_base_instance.exchange(0,
                                                                        std::memory_order_relaxed));
    const u64 pipe_total =
        g_count.spans_rejected_pipeline.exchange(0, std::memory_order_relaxed);
    const u64 exec_total = g_count.spans_rejected_execute.exchange(0, std::memory_order_relaxed);
    std::printf("Game VK direct rejects: env %llu, pipeline %llu, index %llu, vfetch %llu, "
                "limit %llu, state %llu, execute %llu, evicted %llu; verify %llu checked, "
                "%llu mismatch\n",
                (unsigned long long)g_count.spans_rejected_env.exchange(0),
                (unsigned long long)pipe_total,
                (unsigned long long)g_count.spans_rejected_index.exchange(0),
                (unsigned long long)g_count.spans_rejected_vfetch.exchange(0),
                (unsigned long long)g_count.spans_rejected_limit.exchange(0),
                (unsigned long long)g_count.spans_rejected_state.exchange(0),
                (unsigned long long)exec_total,
                (unsigned long long)g_count.spans_evicted.exchange(0),
                (unsigned long long)g_count.verify_checked.exchange(0),
                (unsigned long long)g_count.verify_mismatch.exchange(0));
    if (HwVfetchTwinEnabled() || StaticsMaskEnabled()) {
        std::printf("Game VK direct hw-vfetch twin: %llu attached, %llu draws\n",
                    (unsigned long long)g_count.vfetch_twins_attached.exchange(0),
                    (unsigned long long)g_count.vfetch_twin_draws.exchange(0));
    }
    if (DrawCacheEnabled()) {
        std::printf("Game VK direct DrawCache: %llu hits, %llu tag_refresh, %llu misses "
                    "(wmemo %llu, mat_hash %llu, key %llu, dir_gen %llu, epoch %llu, "
                    "tag_full %llu, indirect %llu, self_ver %llu)\n",
                    (unsigned long long)g_count.draw_cache_hits.exchange(0),
                    (unsigned long long)g_count.draw_cache_tag_refresh.exchange(0),
                    (unsigned long long)g_count.draw_cache_misses.exchange(0),
                    (unsigned long long)g_count.draw_cache_miss_wmemo.exchange(0),
                    (unsigned long long)g_count.draw_cache_miss_mat_hash.exchange(0),
                    (unsigned long long)g_count.draw_cache_miss_key.exchange(0),
                    (unsigned long long)g_count.draw_cache_miss_dir_gen.exchange(0),
                    (unsigned long long)g_count.draw_cache_miss_epoch.exchange(0),
                    (unsigned long long)g_count.draw_cache_miss_tag.exchange(0),
                    (unsigned long long)g_count.draw_cache_miss_indirect.exchange(0),
                    (unsigned long long)g_count.draw_cache_miss_self_ver.exchange(0));
    }
    if (VerifyMode()) {
        std::printf("Game VK direct verify pipeline: %llu checked, %llu mismatch, %llu recorded "
                    "draws not reached\n",
                    (unsigned long long)g_count.verify_pipeline_checked.exchange(0),
                    (unsigned long long)g_count.verify_pipeline_mismatch.exchange(0),
                    (unsigned long long)g_count.verify_pipeline_missing.exchange(0));
    }
    ReportHookDirect();
    std::printf("Game VK direct env rejects: no_env %llu, jitter %llu, sets %llu, "
                "jitter_stale %llu\n",
                (unsigned long long)g_count.env_no_env.exchange(0),
                (unsigned long long)g_count.env_jitter.exchange(0),
                (unsigned long long)g_count.env_sets.exchange(0),
                (unsigned long long)g_count.env_jitter_stale.exchange(0));
    std::printf("Game VK direct pipeline rejects: miss %llu, ineligible %llu, no-plan %llu, "
                "formats %llu (total %llu); miss: no_candidate %llu, statics %llu, fetch_addr %llu, "
                "seed %llu, witness %llu, motion %llu, register %llu\n",
                (unsigned long long)g_count.pipe_miss.exchange(0),
                (unsigned long long)g_count.pipe_ineligible.exchange(0),
                (unsigned long long)g_count.pipe_no_plan.exchange(0),
                (unsigned long long)g_count.pipe_fmt_mismatch.exchange(0),
                (unsigned long long)pipe_total,
                (unsigned long long)g_count.pipe_miss_nocand.exchange(0),
                (unsigned long long)g_count.pipe_miss_statics.exchange(0),
                (unsigned long long)g_count.pipe_miss_fetch_addr.exchange(0),
                (unsigned long long)g_count.pipe_miss_seed.exchange(0),
                (unsigned long long)g_count.pipe_miss_witness.exchange(0),
                (unsigned long long)g_count.pipe_miss_motion.exchange(0),
                (unsigned long long)g_count.pipe_miss_register.exchange(0));
    {
        bool any_statics = false;
        for (std::size_t i = 1; i < g_count.statics_mismatch.size(); ++i) {
            const u64 n = g_count.statics_mismatch[i].exchange(0, std::memory_order_relaxed);
            if (n != 0) {
                if (!any_statics) {
                    std::printf("Game VK direct statics mismatch:");
                    any_statics = true;
                }
                std::printf(" %s=%llu", StaticsMismatchName(StaticsMismatchKind(i)),
                            (unsigned long long)n);
            }
        }
        if (any_statics) {
            std::printf("\n");
        }
    }
    std::printf("Game VK direct no-candidate pairs: ps_zero %llu, vs_zero %llu, pair_unknown "
                "%llu\n",
                (unsigned long long)g_count.pipe_miss_ps_zero.exchange(0),
                (unsigned long long)g_count.pipe_miss_vs_zero.exchange(0),
                (unsigned long long)g_count.pipe_miss_pair_unknown.exchange(0));
    std::printf("Game VK direct motion class: static %llu, dynamic %llu, plain %llu, unknown "
                "%llu\n",
                (unsigned long long)g_count.motion_static.exchange(0),
                (unsigned long long)g_count.motion_dynamic.exchange(0),
                (unsigned long long)g_count.motion_plain.exchange(0),
                (unsigned long long)g_count.motion_unknown.exchange(0));
    if (GateCheckEnabled()) {
        std::printf("Game VK direct gate check: ce %llu, unbacked %llu, admit %llu, unready "
                    "%llu (filter %d)\n",
                    (unsigned long long)g_count.gate_ce.exchange(0, std::memory_order_relaxed),
                    (unsigned long long)g_count.gate_unbacked.exchange(0,
                                                                       std::memory_order_relaxed),
                    (unsigned long long)g_count.gate_admit.exchange(0, std::memory_order_relaxed),
                    (unsigned long long)g_count.gate_unready.exchange(0,
                                                                      std::memory_order_relaxed),
                    int(GateFilterEnabled()));
    }
    std::printf("Game VK direct no-candidate pair kinds: unknown %llu, known %llu, ambiguous "
                "%llu, overflowed %llu\n",
                (unsigned long long)g_count.pipe_miss_pair_kind[u32(TemplatePair::Unknown)]
                    .exchange(0),
                (unsigned long long)g_count.pipe_miss_pair_kind[u32(TemplatePair::Known)].exchange(0),
                (unsigned long long)g_count.pipe_miss_pair_kind[u32(TemplatePair::Ambiguous)]
                    .exchange(0),
                (unsigned long long)g_count.pipe_miss_pair_kind[u32(TemplatePair::Overflowed)]
                    .exchange(0));
    {
        // The distinct (vs, ps) pairs the latest no_candidate rejects named, with what the
        // template table knows about each: a level that misses forever either never published
        // the pair or overflowed its variants.
        const DirectoryCounters dir_now = GetDirectoryCounters();
        std::printf("Game VK direct directory: %llu pipelines, %llu templates, %llu ambiguous, "
                    "%llu full, %llu template overflowed, witness miss %llu unresolved %llu\n",
                    (unsigned long long)dir_now.published, (unsigned long long)dir_now.templates,
                    (unsigned long long)dir_now.ambiguous, (unsigned long long)dir_now.full,
                    (unsigned long long)dir_now.template_overflowed,
                    (unsigned long long)dir_now.witness_miss,
                    (unsigned long long)dir_now.witness_unresolved);
        struct TopPair {
            u64 vs = 0;
            u64 ps = 0;
            u64 count = 0;
        };
        std::array<TopPair, 8> top{};
        std::size_t top_n = 0;
        for (MissPair& pair : g_count.pipe_miss_pair) {
            const u64 count = pair.count.exchange(0, std::memory_order_relaxed);
            if (count == 0) {
                continue;
            }
            const TopPair now{pair.vs.load(std::memory_order_relaxed),
                              pair.ps.load(std::memory_order_relaxed), count};
            if (now.vs == 0 && now.ps == 0) {
                // A slot whose key landed before its vs/ps: the count is not attributable yet.
                continue;
            }
            std::size_t at = top_n;
            while (at > 0 && top[at - 1].count < now.count) {
                --at;
            }
            if (at >= top.size()) {
                continue;
            }
            const std::size_t last = std::min(top_n, top.size() - 1);
            for (std::size_t i = last; i > at; --i) {
                top[i] = top[i - 1];
            }
            top[at] = now;
            top_n = std::min(top_n + 1, top.size());
        }
        for (std::size_t i = 0; i < top_n; ++i) {
            u32 variants = 0;
            const TemplatePair kind = LookupTemplatePair(top[i].vs, top[i].ps, variants);
            const char* name = kind == TemplatePair::Known      ? "known"
                               : kind == TemplatePair::Ambiguous  ? "ambiguous"
                               : kind == TemplatePair::Overflowed ? "OVERFLOWED"
                                                                  : "unknown";
            std::printf("Game VK direct miss pair: vs %#llx ps %#llx, %llu rejects, template %s "
                        "(%u variants)\n",
                        (unsigned long long)top[i].vs, (unsigned long long)top[i].ps,
                        (unsigned long long)top[i].count, name, variants);
        }
    }
    std::printf("Game VK direct execute rejects: hash_static %llu, hash_dynamic %llu, "
                "mem %llu, epoch %llu, ready_seq %llu, formats %llu, other %llu (total %llu); "
                "flush ready-uncovered %llu\n",
                (unsigned long long)g_count.exec_hash_static.exchange(0),
                (unsigned long long)g_count.exec_hash_dynamic.exchange(0),
                (unsigned long long)g_count.exec_mem.exchange(0),
                (unsigned long long)g_count.exec_epoch.exchange(0),
                (unsigned long long)g_count.exec_ready_seq.exchange(0),
                (unsigned long long)g_count.exec_formats.exchange(0),
                (unsigned long long)g_count.exec_other.exchange(0),
                (unsigned long long)exec_total,
                (unsigned long long)g_count.flush_ready_uncovered.exchange(0));
    std::printf("Game VK direct span closes: breaks_op %llu, breaks_reg %llu, draw_reject %llu, "
                "env %llu, submit %llu, close_hook %llu, rollover %llu, clear_state %llu, "
                "other %llu\n",
                (unsigned long long)g_count.close_reasons[u32(CloseReason::BreaksOp)].exchange(0),
                (unsigned long long)g_count.close_reasons[u32(CloseReason::BreaksReg)].exchange(0),
                (unsigned long long)g_count.close_reasons[u32(CloseReason::DrawReject)].exchange(0),
                (unsigned long long)g_count.close_reasons[u32(CloseReason::EnvChange)].exchange(0),
                (unsigned long long)g_count.close_reasons[u32(CloseReason::Submit)].exchange(0),
                (unsigned long long)g_count.close_reasons[u32(CloseReason::CloseHook)].exchange(0),
                (unsigned long long)g_count.close_reasons[u32(CloseReason::Rollover)].exchange(0),
                (unsigned long long)g_count.close_reasons[u32(CloseReason::ClearState)].exchange(0),
                (unsigned long long)g_count.close_reasons[u32(CloseReason::Other)].exchange(0));
    std::printf("Game VK direct span closes (other): non_contig %llu, invalid %llu, dcb_switch "
                "%llu, imported_switch %llu, other_ctx_open_at_submit %llu, "
                "other_ctx_closed_at_submit %llu\n",
                (unsigned long long)g_count.other_non_contig.exchange(0),
                (unsigned long long)g_count.other_invalid.exchange(0),
                (unsigned long long)g_count.other_dcb_switch.exchange(0),
                (unsigned long long)g_count.other_imported_switch.exchange(0),
                (unsigned long long)g_count.other_ctx_open_at_submit.exchange(0),
                (unsigned long long)g_count.other_ctx_closed_at_submit.exchange(0));
    std::printf("Game VK direct in-pass misses: not_rendering %llu, diff_state %llu, not_sec "
                "%llu, clear %llu, ctx_bar %llu, rt_bar %llu, not_predisp %llu, bad_set1 %llu, "
                "not_ready %llu\n",
                (unsigned long long)g_count.in_pass_miss[u32(InPassMiss::NotRendering)].exchange(0),
                (unsigned long long)g_count.in_pass_miss[u32(InPassMiss::DiffState)].exchange(0),
                (unsigned long long)g_count.in_pass_miss[u32(InPassMiss::NotSecondary)].exchange(0),
                (unsigned long long)g_count.in_pass_miss[u32(InPassMiss::HasClear)].exchange(0),
                (unsigned long long)g_count.in_pass_miss[u32(InPassMiss::CtxBarrier)].exchange(0),
                (unsigned long long)g_count.in_pass_miss[u32(InPassMiss::RuntimeBarrier)].exchange(0),
                (unsigned long long)g_count.in_pass_miss[u32(InPassMiss::NotPreDispatched)].exchange(0),
                (unsigned long long)g_count.in_pass_miss[u32(InPassMiss::BadSet1)].exchange(0),
                (unsigned long long)g_count.in_pass_miss[u32(InPassMiss::NotReady)].exchange(0));
    std::array<u64, 256> op_breaks{};
    u64 break_total = 0;
    for (u32 i = 0; i < op_breaks.size(); ++i) {
        op_breaks[i] = g_count.breaks_op_opcode[i].exchange(0, std::memory_order_relaxed);
        break_total += op_breaks[i];
    }
    const u64 context_breaks = op_breaks[u32(BbCp::Op::SetContextReg)];
    std::array<u64, 7> bucket_breaks{};
    for (u32 i = 0; i < bucket_breaks.size(); ++i) {
        bucket_breaks[i] = g_count.breaks_pass_bucket[i].exchange(0, std::memory_order_relaxed);
    }
    if (break_total != 0) {
        std::printf("Game VK direct breaks_op top:");
        for (u32 n = 0; n < 5; ++n) {
            u32 best = 0;
            u64 best_count = 0;
            for (u32 i = 0; i < op_breaks.size(); ++i) {
                if (op_breaks[i] > best_count) {
                    best = i;
                    best_count = op_breaks[i];
                }
            }
            if (best_count == 0) {
                break;
            }
            std::printf(" %#x: %llu", best, (unsigned long long)best_count);
            op_breaks[best] = 0;
        }
        std::printf("\n");
        if (context_breaks != 0) {
            std::printf("Game VK direct breaks_op SetContextReg: db_ctl %llu, db_htile %llu, "
                        "db_info %llu, cb_tmask %llu, cb_smask %llu, cb_ctl %llu, cb_rt %llu\n",
                        (unsigned long long)bucket_breaks[0], (unsigned long long)bucket_breaks[1],
                        (unsigned long long)bucket_breaks[2], (unsigned long long)bucket_breaks[3],
                        (unsigned long long)bucket_breaks[4], (unsigned long long)bucket_breaks[5],
                        (unsigned long long)bucket_breaks[6]);
        }
    }
    static const bool break_trace = bb_env_on("BB_PASS_BREAK_TRACE");
    if (break_trace) {
        std::printf("Game VK direct breaks prevented: db_ctl %llu, cb_smask %llu\n",
                    (unsigned long long)g_count.breaks_prevented_db_ctl.exchange(
                        0, std::memory_order_relaxed),
                    (unsigned long long)g_count.breaks_prevented_cb_smask.exchange(
                        0, std::memory_order_relaxed));
    }
}

void NoteExecuteReject(ExecuteReject reason) noexcept {
    g_count.spans_rejected_execute.fetch_add(1, std::memory_order_relaxed);
    switch (reason) {
    case ExecuteReject::HashStatic:
        g_count.exec_hash_static.fetch_add(1, std::memory_order_relaxed);
        break;
    case ExecuteReject::HashDynamic:
        g_count.exec_hash_dynamic.fetch_add(1, std::memory_order_relaxed);
        break;
    case ExecuteReject::Mem: g_count.exec_mem.fetch_add(1, std::memory_order_relaxed); break;
    case ExecuteReject::Epoch: g_count.exec_epoch.fetch_add(1, std::memory_order_relaxed); break;
    case ExecuteReject::ReadySeq:
        g_count.exec_ready_seq.fetch_add(1, std::memory_order_relaxed);
        break;
    case ExecuteReject::Formats:
        g_count.exec_formats.fetch_add(1, std::memory_order_relaxed);
        break;
    case ExecuteReject::Other: g_count.exec_other.fetch_add(1, std::memory_order_relaxed); break;
    }
}

void ReportScaleOrSceneReject(const RecordedSpan& span, u32 live_scene_size, u32 live_motion_param,
                              const float live_target_scale[2], bool ui_phase,
                              bool scene_started) noexcept {
    static const bool report = bb_env_on("BB_GAME_VK_DIRECT_REPORT");
    if (!report) {
        return;
    }
    if (g_scale_or_scene_report_budget.fetch_add(1, std::memory_order_relaxed) >= 6) {
        return;
    }
    const u64 vs = span.published != nullptr ? span.published->vs_pgm_addr : 0;
    const u64 ps = span.published != nullptr ? span.published->ps_pgm_addr : 0;
    const bool mv = span.published != nullptr && span.published->motion_vectors;
    std::printf(
        "Game VK direct report: execute reject other (scale_or_scene): draws %u, "
        "scene rec=%#x live=%#x, scale rec=(%.3f,%.3f) live=(%.3f,%.3f), "
        "mv=%d mp rec=%u live=%u, ui=%d scene=%d, vs=%#llx ps=%#llx\n",
        span.draws, span.recorded_cpass.scene_size, live_scene_size, span.recorded_target_scale[0],
        span.recorded_target_scale[1], live_target_scale[0], live_target_scale[1], mv ? 1 : 0,
        span.recorded_cpass.motion_param, live_motion_param, ui_phase ? 1 : 0,
        scene_started ? 1 : 0, (unsigned long long)vs, (unsigned long long)ps);
}

void ReportExecuteReject(ExecuteReject reason, const RecordedSpan& span, u64 expected_hash,
                         u64 live_hash, const char* detail) noexcept {
    static const bool report = bb_env_on("BB_GAME_VK_DIRECT_REPORT");
    if (!report) {
        return;
    }
    // Per class: the early formats/mem rejects must not starve the bridge's hash/other samples.
    static std::array<std::atomic<u32>, 7> printed{};
    const u32 index = std::min<u32>(u32(reason), u32(printed.size() - 1));
    if (printed[index].fetch_add(1, std::memory_order_relaxed) >= 4) {
        return;
    }
    const char* name = "other";
    switch (reason) {
    case ExecuteReject::HashStatic: name = "hash_static"; break;
    case ExecuteReject::HashDynamic: name = "hash_dynamic"; break;
    case ExecuteReject::Mem: name = "mem"; break;
    case ExecuteReject::Epoch: name = "epoch"; break;
    case ExecuteReject::ReadySeq: name = "ready_seq"; break;
    case ExecuteReject::Formats: name = "formats"; break;
    case ExecuteReject::Other: break;
    }
    const bool hashes =
        reason == ExecuteReject::HashStatic || reason == ExecuteReject::HashDynamic ||
        reason == ExecuteReject::Formats || expected_hash != 0 || live_hash != 0;
    if (detail != nullptr && hashes) {
        std::printf("Game VK direct report: execute reject %s (%s): draws %u, expected %#llx "
                    "live %#llx\n",
                    name, detail, span.draws, (unsigned long long)expected_hash,
                    (unsigned long long)live_hash);
    } else if (detail != nullptr) {
        std::printf("Game VK direct report: execute reject %s (%s): draws %u\n", name, detail,
                    span.draws);
    } else if (hashes) {
        std::printf("Game VK direct report: execute reject %s: draws %u, expected %#llx "
                    "live %#llx\n",
                    name, span.draws, (unsigned long long)expected_hash,
                    (unsigned long long)live_hash);
    } else {
        std::printf("Game VK direct report: execute reject %s: draws %u\n", name, span.draws);
    }
}

void ReportExecuteFormats(const RecordedSpan& span, const PipelineRenderingFormats& live,
                          bool span_fits_key, bool live_fits_key, u64 live_hash) noexcept {
    static const bool report = bb_env_on("BB_GAME_VK_DIRECT_REPORT");
    if (!report) {
        return;
    }
    static std::atomic<u32> printed_single{0};
    static std::atomic<u32> printed_multi{0};
    std::atomic<u32>& printed = span.draws >= 2 ? printed_multi : printed_single;
    const u32 budget = span.draws >= 2 ? 6u : 4u;
    if (printed.fetch_add(1, std::memory_order_relaxed) >= budget) {
        return;
    }
    const auto& span_formats = span.formats;
    const u64 vs = span.published != nullptr ? span.published->vs_pgm_addr : 0;
    const u64 ps = span.published != nullptr ? span.published->ps_pgm_addr : 0;
    std::printf("Game VK direct report: execute reject formats: draws %u, "
                "span(c=%u d=%s s=%s ms=%d) live(c=%u d=%s s=%s ms=%d), vs %#llx ps %#llx, "
                "fits span %d live %d, hash %#llx/%#llx\n",
                span.draws, span_formats.num_color_attachments,
                vk::to_string(span_formats.depth_format).c_str(),
                vk::to_string(span_formats.stencil_format).c_str(),
                u32(span_formats.rasterization_samples), live.num_color_attachments,
                vk::to_string(live.depth_format).c_str(),
                vk::to_string(live.stencil_format).c_str(),
                u32(live.rasterization_samples), (unsigned long long)vs,
                (unsigned long long)ps, int(span_fits_key), int(live_fits_key),
                (unsigned long long)span.formats_hash, (unsigned long long)live_hash);
}

void ReportExecuteHashDiff(const char* kind, const RecordedSpan& span, const Gcn::Regs& live_regs,
                           u64 expected_hash, u64 live_hash) noexcept {
    static const bool report = bb_env_on("BB_GAME_VK_DIRECT_REPORT");
    if (!report) {
        return;
    }
    const bool is_static = std::strcmp(kind, "static") == 0;
    // Single-draw boot rejects and the bridge's multi-draw rejects must not share a budget: the
    // early ones would otherwise hide why a large span was refused.
    static std::atomic<u32> printed_static_single{0};
    static std::atomic<u32> printed_static_multi{0};
    static std::atomic<u32> printed_dynamic_single{0};
    static std::atomic<u32> printed_dynamic_multi{0};
    std::atomic<u32>& printed =
        span.draws >= 2
            ? (is_static ? printed_static_multi : printed_dynamic_multi)
            : (is_static ? printed_static_single : printed_dynamic_single);
    if (printed.fetch_add(1, std::memory_order_relaxed) >= 4) {
        return;
    }
    // The published snapshot holds no SH program registers: check the two program addresses it
    // does name first, then rebuild the rest of the register file from the snapshot. The
    // diagnostic runs at most 16 times, so the heap copy costs nothing measurable.
    char reason[160] = "no_published_snapshot";
    if (span.published != nullptr) {
        const u64 expected_vs = span.published->vs_pgm_addr;
        const u64 expected_ps = span.published->ps_pgm_addr;
        const u64 live_vs = live_regs.vs_program.Address<u64>();
        const u64 live_ps = live_regs.ps_program.Address<u64>();
        if (expected_vs != live_vs) {
            std::snprintf(reason, sizeof(reason), "vs_program expected 0x%llx live 0x%llx",
                          (unsigned long long)expected_vs, (unsigned long long)live_vs);
        } else if (expected_ps != live_ps) {
            std::snprintf(reason, sizeof(reason), "ps_program expected 0x%llx live 0x%llx",
                          (unsigned long long)expected_ps, (unsigned long long)live_ps);
        } else {
            std::unique_ptr<Gcn::Regs> snap_regs = std::make_unique<Gcn::Regs>();
            snap_regs->SetDefaults();
            ApplyRegSnapshot(span.published->snapshot, *snap_regs);
            // Name the programs the published entry declared, so DescribeHashDiff does not report
            // a program the live draw actually agrees with.
            snap_regs->vs_program.address = expected_vs >> 8;
            snap_regs->ps_program.address = expected_ps >> 8;
            DescribeHashDiff(is_static, *snap_regs, live_regs, span.published->prim_topology,
                             u32(live_regs.primitive_type), reason, sizeof(reason));
        }
    }
    std::printf("Game VK direct report: execute reject %s hash: draws %u, vs %#llx ps %#llx "
                "prim %#x, %s, expected hash %#llx live %#llx\n",
                kind, span.draws, (unsigned long long)live_regs.vs_program.Address<u64>(),
                (unsigned long long)live_regs.ps_program.Address<u64>(),
                u32(live_regs.primitive_type), reason, (unsigned long long)expected_hash,
                (unsigned long long)live_hash);
}

void NoteSpanFailed(bool execute_side) noexcept {
    if (execute_side) {
        NoteExecuteReject(ExecuteReject::Other);
    } else {
        g_count.spans_rejected_state.fetch_add(1, std::memory_order_relaxed);
    }
}

void NoteSpanExecuted() noexcept {
    g_count.spans_executed.fetch_add(1, std::memory_order_relaxed);
}

bool BatchEnabled() noexcept {
    static const bool enabled = !bb_env_off("BB_GAME_VK_DIRECT_BATCH");
    return enabled;
}

bool BatchAcrossReadyWork() noexcept {
    static const bool enabled = bb_env_on("BB_GAME_VK_DIRECT_BATCH_READY");
    return enabled;
}

bool PreDispatchEnabled() noexcept {
    static const bool enabled = !bb_env_off("BB_GAME_VK_DIRECT_PREDISPATCH");
    return enabled;
}

void CollectPublishedPrepChunks(const PrepChunkPool& pool,
                                std::vector<PendingPrepChunk>& out) noexcept {
    if (!g_spans || !pool.Initialized()) {
        return;
    }
    for (SpanBucket& bucket : *g_spans) {
        std::scoped_lock lock{bucket.mutex};
        for (const RecordedSpan& span : bucket.spans) {
            if (span.slot_chunks.empty() || !span.dynamic_motion.empty() ||
                !span.ce_draws.empty()) {
                continue;
            }
            for (const SlotChunk& chunk : span.slot_chunks) {
                if (chunk.count == 0 || chunk.first_slot >= kPrepCapacity) {
                    continue;
                }
                const u32 c = chunk.first_slot / kPrepChunkSlots;
                const u32 gen = pool.chunks[c].gen.load(std::memory_order_acquire);
                out.push_back(PendingPrepChunk{chunk, gen, span.table_epoch,
                                               span.invalidation_epoch, span.set2});
            }
        }
    }
}

bool MixedPassEnabled() noexcept {
    static const bool enabled = !bb_env_off("BB_GAME_VK_DIRECT_MIXED_PASS");
    return enabled;
}

bool TmaskSpanEnabled() noexcept {
    static const bool enabled = !bb_env_off("BB_GAME_VK_DIRECT_TMASK_SPAN");
    return enabled;
}

bool TmaskInPassEnabled() noexcept {
    static const bool enabled = Enabled() && !bb_env_off("BB_GAME_VK_DIRECT_TMASK_IN_PASS");
    return enabled;
}

bool SmaskInPassEnabled() noexcept {
    static const bool enabled = Enabled() && !bb_env_off("BB_GAME_VK_DIRECT_SMASK_IN_PASS");
    return enabled;
}

bool DbCtlFilterEnabled() noexcept {
    static const bool enabled = bb_env_on("BB_PASS_DB_CTL_FILTER");
    // =exp:N: the same decision while experiment bit N is set, so one run with
    // BB_EXPERIMENT_CYCLE gives an A/B on the same scene. The mode is read per packet: a toggle
    // changes the decision from the next packet on (each packet's break decision is independent,
    // so an open span simply ends or continues at that packet).
    static const std::uint64_t experiment = [] {
        const char* value = bb_env("BB_PASS_DB_CTL_FILTER");
        if (value == nullptr || std::strncmp(value, "exp:", 4) != 0) {
            return std::uint64_t{0};
        }
        char* end = nullptr;
        const unsigned long bit = strtoul(value + 4, &end, 10);
        if (end == value + 4 || end == nullptr || *end != '\0') {
            return std::uint64_t{0};
        }
        return bit < 64 ? std::uint64_t{1} << bit : std::uint64_t{0};
    }();
    return enabled || (experiment != 0 && BbToggle::Experiment(experiment));
}

bool MotionKeyEnabled() noexcept {
    static const bool enabled = bb_env_on("BB_GAME_VK_DIRECT_MOTION_KEY");
    return enabled;
}

bool MotionDynamicEnabled() noexcept {
    static const bool enabled = Enabled() && !bb_env_off("BB_GAME_VK_DIRECT_MOTION_DYNAMIC");
    return enabled;
}

bool MultistageEnabled() noexcept {
    static const bool enabled = Enabled() && !bb_env_off("BB_GAME_VK_DIRECT_MULTISTAGE");
    return enabled;
}

bool UpscalerEnabled() noexcept {
    static const bool enabled = Enabled() && !bb_env_off("BB_GAME_VK_DIRECT_UPSCALER");
    return enabled;
}

bool OcclusionBatchEnabled() noexcept {
    static const bool enabled = Enabled() && !bb_env_off("BB_GAME_VK_DIRECT_OCCLUSION_BATCH");
    return enabled;
}

void FillReadyPrepInputFromRegs(const Gcn::Regs& regs, u32 plan_id, u32 slot, u32 table_epoch,
                                u32 table_masks, u32 page_shift, bool zero_input,
                                Shader::AbiV2::ReadyGpuPrepInput& out) noexcept {
    if (zero_input) {
        std::memset(&out, 0, sizeof(out));
    }
    out.plan_id = plan_id;
    out.table_epoch = table_epoch;
    out.table_masks = table_masks;
    out.page_shift = page_shift;
    out.row_id = slot;
    out.aux_stage_mask = 0;
    out.ce_override_bda_lo = 0;
    out.ce_override_bda_hi = 0;
    const StagePrograms progs = ResolveStagePrograms(regs);
    out.flags = (progs.hs_prog != nullptr || progs.ds_prog != nullptr || progs.gs_prog != nullptr)
                    ? kInputMultistageFlag
                    : 0u;
    const auto copy_ud = [](const Gcn::ShaderProgram* prog, std::array<u32, 16>& dst) {
        if (prog != nullptr) {
            std::copy_n(prog->user_data.begin(),
                        std::min<std::size_t>(prog->user_data.size(), dst.size()),
                        dst.begin());
        } else {
            dst.fill(0);
        }
    };
    copy_ud(progs.vertex_prog, out.vs_ud);
    copy_ud(progs.ps_prog, out.ps_ud);
    copy_ud(progs.hs_prog, out.aux_ud[Shader::AbiV2::ReadyAuxSlotHull]);
    copy_ud(progs.ds_prog, out.aux_ud[Shader::AbiV2::ReadyAuxSlotDomain]);
    copy_ud(progs.gs_prog, out.aux_ud[Shader::AbiV2::ReadyAuxSlotGeometry]);
}

bool ScaleKeyEnabled() noexcept {
    static const bool enabled = !bb_env_off("BB_GAME_VK_DIRECT_SCALE_KEY");
    return enabled;
}

bool ClearKeepEnabled() noexcept {
    static const bool enabled = bb_env_on("BB_GAME_VK_DIRECT_CLEAR_KEEP");
    return enabled;
}

bool ProfileEnabled() noexcept {
    static const bool enabled = bb_env_on("BB_GAME_VK_DIRECT_PROFILE");
    return enabled;
}

void NoteProfSample(DirectProf bucket, u64 ns) noexcept {
    const u32 index = u32(bucket);
    if (index >= u32(DirectProf::Count)) {
        return;
    }
    g_count.prof_ns[index].fetch_add(ns, std::memory_order_relaxed);
    g_count.prof_calls[index].fetch_add(1, std::memory_order_relaxed);
}

void NotePreDispatch(u32 waves, u32 chunks, u32 dispatches) noexcept {
    g_count.predispatch_waves.fetch_add(waves, std::memory_order_relaxed);
    g_count.predispatch_chunks.fetch_add(chunks, std::memory_order_relaxed);
    g_count.predispatch_dispatches.fetch_add(dispatches, std::memory_order_relaxed);
}

void NoteSpanInPass() noexcept {
    g_count.in_pass_spans.fetch_add(1, std::memory_order_relaxed);
}

void NoteInPassMiss(InPassMiss reason) noexcept {
    const u32 index = u32(reason);
    if (index < g_count.in_pass_miss.size()) {
        g_count.in_pass_miss[index].fetch_add(1, std::memory_order_relaxed);
    }
}

void NoteBatchFlushed(u32 spans, u32 chunks, u32 dispatches) noexcept {
    g_count.batch_flushes.fetch_add(1, std::memory_order_relaxed);
    g_count.batched_spans.fetch_add(spans, std::memory_order_relaxed);
    g_count.batched_chunks.fetch_add(chunks, std::memory_order_relaxed);
    g_count.batched_dispatches.fetch_add(dispatches, std::memory_order_relaxed);
}

void NoteVerify(bool mismatch) noexcept {
    g_count.verify_checked.fetch_add(1, std::memory_order_relaxed);
    if (mismatch) {
        g_count.verify_mismatch.fetch_add(1, std::memory_order_relaxed);
    }
}

void NoteVerifyPipeline(bool mismatch) noexcept {
    g_count.verify_pipeline_checked.fetch_add(1, std::memory_order_relaxed);
    if (mismatch) {
        g_count.verify_pipeline_mismatch.fetch_add(1, std::memory_order_relaxed);
    }
}

void NoteVerifyPipelineMissing(u32 missing) noexcept {
    if (missing != 0) {
        g_count.verify_pipeline_missing.fetch_add(missing, std::memory_order_relaxed);
    }
}

void NoteFlushReadyUncovered() noexcept {
    g_count.flush_ready_uncovered.fetch_add(1, std::memory_order_relaxed);
}

void NoteZeroAbFrame() noexcept {
    g_count.zero_ab_frames.fetch_add(1, std::memory_order_relaxed);
}

void NoteZeroAbSpanDraws(u32 draws) noexcept {
    if (draws != 0) {
        g_count.zero_ab_span_draws.fetch_add(draws, std::memory_order_relaxed);
    }
}

void NoteZeroAbNoADraws(u32 draws) noexcept {
    if (draws != 0) {
        g_count.zero_ab_no_a_draws.fetch_add(draws, std::memory_order_relaxed);
    }
}

void NoteZeroAbInlineDraw() noexcept {
    g_count.zero_ab_inline_draws.fetch_add(1, std::memory_order_relaxed);
}

void NoteDcbDwordsSkipped(u32 dwords) noexcept {
    if (dwords != 0) {
        g_count.dcb_dwords_skipped.fetch_add(dwords, std::memory_order_relaxed);
    }
}

void NoteDcbDwordsFastPackets(u32 dwords) noexcept {
    if (dwords != 0) {
        g_count.dcb_dwords_fast_packets.fetch_add(dwords, std::memory_order_relaxed);
    }
}

void NoteDcbDwordsNonDraw(u32 dwords) noexcept {
    if (dwords != 0) {
        g_count.dcb_dwords_non_draw.fetch_add(dwords, std::memory_order_relaxed);
    }
}

void NoteShadowSubmit(bool skipped) noexcept {
    if (skipped) {
        g_count.shadow_skipped_submits.fetch_add(1, std::memory_order_relaxed);
    } else {
        g_count.shadow_run_submits.fetch_add(1, std::memory_order_relaxed);
    }
}

void NoteZeroAbSpecialFilter() noexcept {
    g_count.zero_ab_special_filter.fetch_add(1, std::memory_order_relaxed);
}

void NoteZeroAbIndirectDraw() noexcept {
    g_count.zero_ab_reasons[std::size_t(ZeroAbInlineReason::RecIndirect)].fetch_add(
        1, std::memory_order_relaxed);
}

void NoteZeroAbInlineReason(ZeroAbInlineReason reason) noexcept {
    g_count.zero_ab_reasons[std::size_t(reason)].fetch_add(1, std::memory_order_relaxed);
}

ZeroAbInlineReason ResolveZeroAbInlineReason(u64 guest_draw_addr,
                                             const GraphicsPipeline* pipeline) noexcept {
    if (guest_draw_addr != 0) {
        std::atomic<u64>& slot = ZeroAbFateTable()[ZeroAbFateSlot(guest_draw_addr)];
        const u64 expected_addr = guest_draw_addr & kZeroAbFateAddrMask;
        u64 val = slot.load(std::memory_order_acquire);
        while ((val & kZeroAbFateAddrMask) == expected_addr) {
            if (slot.compare_exchange_weak(val, 0, std::memory_order_acq_rel,
                                           std::memory_order_acquire)) {
                const auto reason = ZeroAbInlineReason(val >> 56);
                if (reason == ZeroAbInlineReason::RecNocandReady && pipeline != nullptr) {
                    if (!pipeline->UsesReady()) {
                        return ZeroAbInlineReason::RecNocandNonready;
                    }
                    if (pipeline->IsMultiStageReady()) {
                        return ZeroAbInlineReason::RecNocandMultistage;
                    }
                }
                return reason;
            }
        }
    }
    if (pipeline != nullptr) {
        if (!pipeline->UsesReady()) {
            return ZeroAbInlineReason::RecNocandNonready;
        }
        if (pipeline->IsMultiStageReady() && !MultistageEnabled()) {
            return ZeroAbInlineReason::RecNocandMultistage;
        }
    }
    return ZeroAbInlineReason::NotRecorded;
}

void NoteZeroAbSpanFate(std::span<const u64> draw_addrs, ZeroAbInlineReason reason) noexcept {
    for (const u64 addr : draw_addrs) {
        NoteDrawFate(addr, reason);
    }
}

namespace {
struct NonReadyGroup {
    u64 vs_hash = 0;
    u64 ps_hash = 0;
    u32 refusal = 0;
    u8 stage = 0xFF;
    u8 detail = 0;
    u8 prim = 0;
    u8 z_fmt = 0;
    u16 mrt_mask = 0;
    u8 bindless = 0;
    u64 count = 0;
};
std::mutex g_nonready_mutex;
std::vector<NonReadyGroup> g_nonready_groups;

void ReportNonReadyGroups(u64 frames, u64 total) noexcept {
    std::vector<NonReadyGroup> snap;
    {
        std::scoped_lock lock{g_nonready_mutex};
        snap.swap(g_nonready_groups);
    }
    if (snap.empty()) {
        return;
    }
    std::ranges::sort(snap, [](const NonReadyGroup& a, const NonReadyGroup& b) {
        return a.count > b.count;
    });
    const double div = frames != 0 ? double(frames) : 1.0;
    std::printf("Zero-AB nonready top (%zu groups, total %llu, %.1f/f):\n", snap.size(),
                (unsigned long long)total, double(total) / div);
    for (std::size_t i = 0; i < std::min<std::size_t>(25, snap.size()); ++i) {
        const NonReadyGroup& g = snap[i];
        const char* rname = V2ReadyCensus::ReadyRefusalName(ShaderV2::ReadyRefusal(g.refusal));
        const char* dname =
            g.detail != 0
                ? ShaderV2::ReadyResourceDetailName(ShaderV2::ReadyResourceDetail(g.detail))
                : "";
        std::printf("  #%zu vs=%016llx ps=%016llx n=%llu (%.2f/f) reason=%s%s%s st=%u prim=%u "
                    "mrt=0x%x z=%u bindless=%u\n",
                    i + 1, (unsigned long long)g.vs_hash, (unsigned long long)g.ps_hash,
                    (unsigned long long)g.count, double(g.count) / div, rname,
                    dname[0] != '\0' ? ":" : "", dname, unsigned(g.stage), unsigned(g.prim),
                    unsigned(g.mrt_mask), unsigned(g.z_fmt), unsigned(g.bindless));
    }
}
} // namespace

void NoteNonReadyDetail(const GraphicsPipeline& pipeline, u32 prim) noexcept {
    const auto stages = pipeline.GetStages();
    const u64 vs_hash = stages[u32(Shader::SwStage::Vertex)] != nullptr
                            ? stages[u32(Shader::SwStage::Vertex)]->pgm_hash
                            : 0;
    const u64 ps_hash = stages[u32(Shader::SwStage::Fragment)] != nullptr
                            ? stages[u32(Shader::SwStage::Fragment)]->pgm_hash
                            : 0;
    const u32 refusal = u32(pipeline.ReadyRefusal());
    const u8 stage = u8(pipeline.ReadyRefusalStage());
    const u8 detail = pipeline.ReadyRefusalDetail();
    const GraphicsPipelineKey& gk = pipeline.GetGraphicsKey();
    const u16 mrt = u16(gk.mrt_mask & 0xFFFFu);
    const u8 z_fmt = u8(gk.z_format);
    const u8 bindless = pipeline.HasBindless() ? 1u : 0u;
    std::scoped_lock lock{g_nonready_mutex};
    for (auto& g : g_nonready_groups) {
        if (g.vs_hash == vs_hash && g.ps_hash == ps_hash && g.refusal == refusal &&
            g.stage == stage && g.detail == detail && g.prim == u8(prim) && g.mrt_mask == mrt) {
            ++g.count;
            return;
        }
    }
    if (g_nonready_groups.size() < 256) {
        g_nonready_groups.push_back({vs_hash, ps_hash, refusal, stage, detail, u8(prim), z_fmt,
                                     mrt, bindless, 1});
    }
}

bool GpuVbIbEnabled() noexcept {
    static const bool on = Enabled() && !bb_env_off("BB_GAME_VK_DIRECT_GPU_VB_IB");
    return on;
}

bool GpuVbHwEnabled() noexcept {
    static const bool on = GpuVbIbEnabled() && !bb_env_off("BB_GAME_VK_DIRECT_GPU_VB_HW");
    return on;
}

bool TryResolveMirrorBufferForTest(u64 va, u64 size, vk::Buffer& out_buffer, u64& out_offset,
                                   u64& out_valid_version) noexcept {
    vk::DeviceSize offset = 0;
    const bool ok = TryResolveMirrorBufferFrom(&BbLayer::GpuMemory::Get(), va, size, out_buffer,
                                               offset, out_valid_version);
    out_offset = offset;
    return ok;
}

void NoteGpuWrittenVbRange(u64 begin, u64 end) noexcept {
    g_gpu_vb_table.NoteRange(begin, end);
}

bool IsGpuWrittenVbRange(u64 va, u64 size) noexcept {
    if (VbIbFastEnabled() && (g_gpu_vb_table.Version() & 1ull) == 0) {
        return false;
    }
    return g_gpu_vb_table.ContainsRange(va, size);
}

void NoteGpuWrittenIbRange(u64 begin, u64 end) noexcept {
    g_gpu_ib_table.NoteRange(begin, end);
}

bool IsGpuWrittenIbRange(u64 va, u64 size) noexcept {
    if (VbIbFastEnabled() && (g_gpu_ib_table.Version() & 1ull) == 0) {
        return false;
    }
    return g_gpu_ib_table.ContainsRange(va, size);
}

void ResetGpuWrittenTablesForTest() noexcept {
    g_gpu_vb_table.Reset();
    g_gpu_ib_table.Reset();
}

void NoteZeroAbExecMemDetail(ZeroAbExecMemDetail detail, u32 draws) noexcept {
    if (draws == 0) {
        return;
    }
    switch (detail) {
    case ZeroAbExecMemDetail::SrcVb:
        g_count.zero_ab_exec_mem_src_vb.fetch_add(draws, std::memory_order_relaxed);
        break;
    case ZeroAbExecMemDetail::SrcIb:
        g_count.zero_ab_exec_mem_src_ib.fetch_add(draws, std::memory_order_relaxed);
        break;
    case ZeroAbExecMemDetail::FalseCollision:
        g_count.zero_ab_exec_mem_false_col.fetch_add(draws, std::memory_order_relaxed);
        break;
    case ZeroAbExecMemDetail::TrueVb:
        g_count.zero_ab_exec_mem_true_vb.fetch_add(draws, std::memory_order_relaxed);
        break;
    case ZeroAbExecMemDetail::TrueIb:
        g_count.zero_ab_exec_mem_true_ib.fetch_add(draws, std::memory_order_relaxed);
        break;
    }
}

void NoteZeroAbGpuVbTwinDraw() noexcept {
    g_count.zero_ab_gpu_vb_twin_draws.fetch_add(1, std::memory_order_relaxed);
}

void NoteZeroAbGpuVbHwDraw() noexcept {
    g_count.zero_ab_gpu_vb_hw_draws.fetch_add(1, std::memory_order_relaxed);
}

void NoteZeroAbGpuIbMirrorDraw() noexcept {
    g_count.zero_ab_gpu_ib_mirror_draws.fetch_add(1, std::memory_order_relaxed);
}

ZeroAbCountersSnapshot TakeZeroAbSnapshot() noexcept {
    ZeroAbCountersSnapshot out;
    out.frames = g_count.zero_ab_frames.exchange(0, std::memory_order_relaxed);
    out.span_draws = g_count.zero_ab_span_draws.exchange(0, std::memory_order_relaxed);
    out.inline_draws = g_count.zero_ab_inline_draws.exchange(0, std::memory_order_relaxed);
    out.special_filter = g_count.zero_ab_special_filter.exchange(0, std::memory_order_relaxed);
    const auto take_reason = [](ZeroAbInlineReason r) {
        return g_count.zero_ab_reasons[std::size_t(r)].exchange(0, std::memory_order_relaxed);
    };
    out.rec_witness = take_reason(ZeroAbInlineReason::RecWitness);
    out.rec_ce = take_reason(ZeroAbInlineReason::RecCe);
    out.rec_statics = take_reason(ZeroAbInlineReason::RecStatics);
    out.rec_fetch = take_reason(ZeroAbInlineReason::RecFetch);
    out.rec_nocand_multistage = take_reason(ZeroAbInlineReason::RecNocandMultistage);
    out.rec_nocand_nonready = take_reason(ZeroAbInlineReason::RecNocandNonready);
    out.rec_nocand_ready = take_reason(ZeroAbInlineReason::RecNocandReady);
    out.rec_vfetch = take_reason(ZeroAbInlineReason::RecVfetch);
    out.rec_index = take_reason(ZeroAbInlineReason::RecIndex);
    out.rec_indirect = take_reason(ZeroAbInlineReason::RecIndirect);
    out.rec_multistage_row = take_reason(ZeroAbInlineReason::RecMultistageRow);
    out.rec_other = take_reason(ZeroAbInlineReason::RecOther);
    out.exec_mem_vb = take_reason(ZeroAbInlineReason::ExecMemVb);
    out.exec_mem_ib = take_reason(ZeroAbInlineReason::ExecMemIb);
    out.exec_other = take_reason(ZeroAbInlineReason::ExecOther);
    out.exec_evicted = take_reason(ZeroAbInlineReason::ExecEvicted);
    out.span_not_taken = take_reason(ZeroAbInlineReason::SpanNotTaken);
    out.not_recorded = take_reason(ZeroAbInlineReason::NotRecorded);
    out.exec_mem_src_vb = g_count.zero_ab_exec_mem_src_vb.exchange(0, std::memory_order_relaxed);
    out.exec_mem_src_ib = g_count.zero_ab_exec_mem_src_ib.exchange(0, std::memory_order_relaxed);
    out.exec_mem_false_col =
        g_count.zero_ab_exec_mem_false_col.exchange(0, std::memory_order_relaxed);
    out.exec_mem_true_vb = g_count.zero_ab_exec_mem_true_vb.exchange(0, std::memory_order_relaxed);
    out.exec_mem_true_ib = g_count.zero_ab_exec_mem_true_ib.exchange(0, std::memory_order_relaxed);
    out.gpu_vb_twin_draws =
        g_count.zero_ab_gpu_vb_twin_draws.exchange(0, std::memory_order_relaxed);
    out.gpu_vb_hw_draws =
        g_count.zero_ab_gpu_vb_hw_draws.exchange(0, std::memory_order_relaxed);
    out.gpu_ib_mirror_draws =
        g_count.zero_ab_gpu_ib_mirror_draws.exchange(0, std::memory_order_relaxed);
    out.no_a_draws = g_count.zero_ab_no_a_draws.exchange(0, std::memory_order_relaxed);
    out.dcb_dwords_skipped = g_count.dcb_dwords_skipped.exchange(0, std::memory_order_relaxed);
    out.dcb_dwords_fast_packets =
        g_count.dcb_dwords_fast_packets.exchange(0, std::memory_order_relaxed);
    out.dcb_dwords_non_draw = g_count.dcb_dwords_non_draw.exchange(0, std::memory_order_relaxed);
    out.shadow_skipped_submits =
        g_count.shadow_skipped_submits.exchange(0, std::memory_order_relaxed);
    out.shadow_run_submits = g_count.shadow_run_submits.exchange(0, std::memory_order_relaxed);
    return out;
}

bool WitnessExtEnabled() noexcept {
    return WitnessExtEnabledImpl();
}

void SetWitnessExtOverrideForTest(int mode) noexcept {
    g_witness_ext_override.store(mode, std::memory_order_relaxed);
}

u64 NullFetchWitnessSpecForTest() noexcept {
    return FetchWitnessSpec(nullptr);
}

bool TryComputeDrawWitnessForTest(u64 vs_pgm_addr, u64 ps_pgm_addr, u64 fetch_addr,
                                  std::span<const u32> vs_ud, std::span<const u32> ps_ud,
                                  u64& out_witness) noexcept {
    return TryComputeDrawWitness(vs_pgm_addr, ps_pgm_addr, 0, 0, 0, fetch_addr, vs_ud, ps_ud, {},
                                 {}, {}, nullptr, out_witness) == WitnessCheck::Match;
}

} // namespace Vulkan::GameVkDirect
