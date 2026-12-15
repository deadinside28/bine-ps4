// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/game_vk_recorder_internal.h"

#include "common/logging/log.h"
#include "gnm_lib/bbport_gnm_lib.h"
#include "platform/game_vk_pm4_profile.h"
#include "shim/bbport_toggles.h"

#include <chrono>
#include <cstdio>
#include <ctime>

namespace Vulkan::GameVkDirect {
namespace {
struct FrameFatesPrevState {
    bool initialized = false;
    std::chrono::steady_clock::time_point last_time{};
    std::chrono::steady_clock::time_point last_log{};
    u64 gpu_ns = 0;
    u64 span_draws = 0;
    u64 non_span_draws = 0;
    u64 rec_env = 0;
    u64 rec_pipe = 0;
    u64 rec_index = 0;
    u64 rec_vfetch = 0;
    u64 rec_limit = 0;
    u64 rec_state = 0;
    std::array<u64, 9> close_reasons{};
    u64 exec_hash_static = 0;
    u64 exec_hash_dynamic = 0;
    u64 exec_mem = 0;
    u64 exec_epoch = 0;
    u64 exec_ready_seq = 0;
    u64 exec_formats = 0;
    u64 exec_other = 0;
    u64 spans_evicted = 0;
};

FrameFatesPrevState g_frame_fates_prev{};

void ResetFrameFatesPrevGCounts() noexcept {
    g_frame_fates_prev.rec_env = 0;
    g_frame_fates_prev.rec_pipe = 0;
    g_frame_fates_prev.rec_index = 0;
    g_frame_fates_prev.rec_vfetch = 0;
    g_frame_fates_prev.rec_limit = 0;
    g_frame_fates_prev.rec_state = 0;
    g_frame_fates_prev.close_reasons.fill(0);
    g_frame_fates_prev.exec_hash_static = 0;
    g_frame_fates_prev.exec_hash_dynamic = 0;
    g_frame_fates_prev.exec_mem = 0;
    g_frame_fates_prev.exec_epoch = 0;
    g_frame_fates_prev.exec_ready_seq = 0;
    g_frame_fates_prev.exec_formats = 0;
    g_frame_fates_prev.exec_other = 0;
    g_frame_fates_prev.spans_evicted = 0;
}
} // namespace

namespace Detail {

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
                      const PublishedPipeline* pub, u32 candidates) noexcept {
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


} // namespace
void NoteDrawFate(u64 addr, ZeroAbInlineReason reason) noexcept {
    if (addr == 0) {
        return;
    }
    const u64 packed = (addr & kZeroAbFateAddrMask) | (u64(reason) << 56);
    ZeroAbFateTable()[ZeroAbFateSlot(addr)].store(packed, std::memory_order_release);
}

} // namespace Detail

using namespace Detail;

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
        std::array<u64, kRecordProfCount> record_draw_self{};
        const bool record_cpu = RecordCpuProfileEnabled();
        std::array<u64, 2> seed_lookups{}, res_lookups{}, pipe_lookups{};
        const auto take_lookups = [](std::array<u64, 2>& total, LookupProfile& profile) {
            for (u32 i = 0; i < total.size(); ++i) {
                total[i] += std::exchange(profile.counts[i], 0);
            }
        };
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
                if (record_cpu) {
                    take_lookups(seed_lookups, ctx->seed_lookup);
                    take_lookups(pipe_lookups, ctx->pipe_memo.pipe_lookup);
                    if (ctx->res_cache) {
                        take_lookups(res_lookups, ctx->res_cache->res_lookup);
                    }
                }
                for (u32 i = 0; i < kRecordProfCount; ++i) {
                    record_ns[i] += ctx->prof_ns[i].exchange(0, std::memory_order_relaxed);
                    record_calls[i] += ctx->prof_calls[i].exchange(0, std::memory_order_relaxed);
                    if (record_cpu) {
                        record_draw_self[i] += ctx->prof_draw_self_ns[i].exchange(0, std::memory_order_relaxed);
                    }
                }
            }
        }
        if (ProfileEnabled()) {
            static constexpr std::array<const char*, kRecordProfCount> kRecordProfNames{{
                "hook",       "walk_to",      "record_draw", "read_env",      "state_decode",
                "path_a",     "path_b_lookup", "witness",    "seed_apply",    "hash_static",
                "register_res", "resolve_vb", "resolve_index", "span_begin",  "prep_row",
                "hash_dynamic", "vk_record",  "vk_calls",    "vk_begin_end",  "publish",
                "delta_commit", "observe_range", "draw_cache_lookup", "secondary_begin",
            }};
            std::printf("Game VK direct record profile (report interval, game threads%s):",
                        record_cpu ? ", thread CPU" : "");
            const u32 count = record_cpu ? kRecordProfCount : u32(RecordProf::DrawCacheLookup);
            for (u32 i = 0; i < count; ++i) {
                std::printf(" %s %.2fms/%llu=%.2fus", kRecordProfNames[i],
                            double(record_ns[i]) / 1.0e6, (unsigned long long)record_calls[i],
                            record_calls[i] != 0
                                ? double(record_ns[i]) / double(record_calls[i]) / 1.0e3
                                : 0.0);
            }
            std::printf("\n");
            if (record_cpu) {
                std::printf("Game VK direct record-draw CPU self:");
                for (u32 i = 0; i < count; ++i) {
                    std::printf(" %s %.2fms", kRecordProfNames[i],
                                double(record_draw_self[i]) / 1.0e6);
                }
                std::printf("\n");
                std::printf("Game VK direct cache lookups: SeedCache %llu hits/%llu misses, "
                            "ResCache %llu hits/%llu misses, PipeMemo %llu hits/%llu misses\n",
                            (unsigned long long)seed_lookups[1], (unsigned long long)seed_lookups[0],
                            (unsigned long long)res_lookups[1], (unsigned long long)res_lookups[0],
                            (unsigned long long)pipe_lookups[1], (unsigned long long)pipe_lookups[0]);
            }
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
            "fast_packets",  "packet_switch",    "begin_graphics", "run_commands",
            "end_retire",    "end_prep",         "end_submit",     "end_ce",
            "sched_flush",   "queue_submit",     "wait_fence",     "wait_label",
            "wait_regmem",   "wait_ready",       "wait_ce",        "event_barrier",
            "dma_copy",      "exec_targets",     "exec_ready_prep","flush_note_draw",
            "flush_exec_sec",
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
    if (ProfileEnabled()) {
        BineVkProf::ReportPm4(zero_ab.frames);
        BbGnmLib::ReportGameVkHooks();
    }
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
    if (const u64 draws = g_count.read_vb_mirror_draws.exchange(0, std::memory_order_relaxed)) {
        std::printf("Game VK direct: %llu draws recorded with read-only vertex mirrors\n",
                    static_cast<unsigned long long>(draws));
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
    {
        const u64 md_batches = g_count.multidraw_batches.exchange(0, std::memory_order_relaxed);
        const u64 md_draws = g_count.multidraw_draws.exchange(0, std::memory_order_relaxed);
        const u64 md_saved = g_count.multidraw_saved_cmds.exchange(0, std::memory_order_relaxed);
        if (MultiDrawEnabled() || md_batches != 0u) {
            std::printf("Game VK direct multidraw: %llu batches, %llu draws (%.1f draws/batch), "
                        "%llu draw cmds saved\n",
                        (unsigned long long)md_batches, (unsigned long long)md_draws,
                        md_batches != 0u ? double(md_draws) / double(md_batches) : 0.0,
                        (unsigned long long)md_saved);
        }
    }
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
    if (DirtyFastPathEnabled()) {
        const u64 fp_total = g_count.dirty_fp_total.exchange(0);
        const u64 fp_pipe = g_count.dirty_fp_pipe.exchange(0);
        const u64 fp_mat = g_count.dirty_fp_mat.exchange(0);
        const u64 fp_mru = g_count.dirty_fp_mru.exchange(0);
        const u64 fp_dyn = g_count.dirty_fp_dyn.exchange(0);
        const u64 fp_vb = g_count.dirty_fp_vb.exchange(0);
        const u64 fp_ud = g_count.dirty_fp_ud.exchange(0);
        const u64 fp_miss_inv =
            g_count.dirty_fp_miss[u32(DirtyFastPathMiss::InvalidOrAux)].exchange(0);
        const u64 fp_miss_env =
            g_count.dirty_fp_miss[u32(DirtyFastPathMiss::StreamOrEnvOrDir)].exchange(0);
        const u64 fp_miss_sver =
            g_count.dirty_fp_miss[u32(DirtyFastPathMiss::StaticVer)].exchange(0);
        const u64 fp_miss_dmat =
            g_count.dirty_fp_miss[u32(DirtyFastPathMiss::DirtyMaterialMask)].exchange(0);
        const u64 fp_miss_pgm =
            g_count.dirty_fp_miss[u32(DirtyFastPathMiss::ProgramOrFetch)].exchange(0);
        const u64 fp_miss_amb =
            g_count.dirty_fp_miss[u32(DirtyFastPathMiss::AmbiguousMat)].exchange(0);
        if (fp_total != 0) {
            std::printf("Game VK direct dirty_fastpath: hits pipe=%llu (mat=%llu mru=%llu) "
                        "dyn=%llu vb=%llu ud=%llu / total=%llu "
                        "miss[inv=%llu env=%llu sver=%llu dmat=%llu pgm=%llu amb=%llu]\n",
                        (unsigned long long)fp_pipe, (unsigned long long)fp_mat,
                        (unsigned long long)fp_mru, (unsigned long long)fp_dyn,
                        (unsigned long long)fp_vb, (unsigned long long)fp_ud,
                        (unsigned long long)fp_total,
                        (unsigned long long)fp_miss_inv, (unsigned long long)fp_miss_env,
                        (unsigned long long)fp_miss_sver, (unsigned long long)fp_miss_dmat,
                        (unsigned long long)fp_miss_pgm, (unsigned long long)fp_miss_amb);
        }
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
    ResetFrameFatesPrevGCounts();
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
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return !bb_env_off("BB_GAME_VK_DIRECT_BATCH");
    });
}

bool BatchAcrossReadyWork() noexcept {
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return bb_env_on("BB_GAME_VK_DIRECT_BATCH_READY") != 0;
    });
}

bool PreDispatchEnabled() noexcept {
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return bb_env_on("BB_GAME_VK_DIRECT_PREDISPATCH") ||
               (!bb_env_on("BB_GAME_VK_DIRECT_SAFE_PASS_END") &&
                !bb_env_off("BB_GAME_VK_DIRECT_PREDISPATCH"));
    });
}

bool ExecOptEnabled() noexcept {
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return !bb_env_off("BB_GAME_VK_DIRECT_EXEC_OPT");
    });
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
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return !bb_env_off("BB_GAME_VK_DIRECT_MIXED_PASS");
    });
}

bool TmaskSpanEnabled() noexcept {
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return !bb_env_off("BB_GAME_VK_DIRECT_TMASK_SPAN");
    });
}

bool TmaskInPassEnabled() noexcept {
    static std::atomic<uint64_t> cache{0};
    return Enabled() && bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return !bb_env_off("BB_GAME_VK_DIRECT_TMASK_IN_PASS");
    });
}

bool SmaskInPassEnabled() noexcept {
    static std::atomic<uint64_t> cache{0};
    return Enabled() && bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return !bb_env_off("BB_GAME_VK_DIRECT_SMASK_IN_PASS");
    });
}

bool DbCtlFilterEnabled() noexcept {
    static std::atomic<uint64_t> cache{0};
    const bool enabled = bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return (Enabled() && !bb_env_off("BB_PASS_DB_CTL_FILTER")) ||
               bb_env_on("BB_PASS_DB_CTL_FILTER");
    });
    if (enabled) {
        return true;
    }
    // =exp:N: the same decision while experiment bit N is set, so one run with
    // BB_EXPERIMENT_CYCLE gives an A/B on the same scene. The mode is read per packet: a toggle
    // changes the decision from the next packet on (each packet's break decision is independent,
    // so an open span simply ends or continues at that packet).
    static std::atomic<uint64_t> exp_bit_cache{0};
    const uint32_t exp_bit = bb_env_detail::cached_epoch_value<uint32_t>(exp_bit_cache, []() noexcept {
        const char* value = bb_env("BB_PASS_DB_CTL_FILTER");
        if (value == nullptr || std::strncmp(value, "exp:", 4) != 0) {
            return uint32_t{0xFFFFFFFFu};
        }
        char* end = nullptr;
        const unsigned long bit = strtoul(value + 4, &end, 10);
        if (end == value + 4 || end == nullptr || *end != '\0' || bit >= 64) {
            return uint32_t{0xFFFFFFFFu};
        }
        return static_cast<uint32_t>(bit);
    });
    return exp_bit < 64u && BbToggle::Experiment(std::uint64_t{1} << exp_bit);
}

bool MotionKeyEnabled() noexcept {
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return bb_env_on("BB_GAME_VK_DIRECT_MOTION_KEY") != 0;
    });
}

bool MotionDynamicEnabled() noexcept {
    static std::atomic<uint64_t> cache{0};
    return Enabled() && bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return !bb_env_off("BB_GAME_VK_DIRECT_MOTION_DYNAMIC");
    });
}

bool MultistageEnabled() noexcept {
    static std::atomic<uint64_t> cache{0};
    return Enabled() && bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return !bb_env_off("BB_GAME_VK_DIRECT_MULTISTAGE");
    });
}

bool UpscalerEnabled() noexcept {
    static std::atomic<uint64_t> cache{0};
    return Enabled() && bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return !bb_env_off("BB_GAME_VK_DIRECT_UPSCALER");
    });
}

bool OcclusionBatchEnabled() noexcept {
    static std::atomic<uint64_t> cache{0};
    return Enabled() && bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return !bb_env_off("BB_GAME_VK_DIRECT_OCCLUSION_BATCH");
    });
}

bool SpanOcclusionEnabled() noexcept {
    static std::atomic<uint64_t> cache{0};
    return Enabled() && bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return !bb_env_off("BB_GAME_VK_DIRECT_SPAN_OCCLUSION");
    });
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
    static const bool clear_motion_param =
        !bb_env_off("BB_GAME_VK_DIRECT_PREP_CLEAR_MOTION_PARAM");
    if (clear_motion_param) {
        out.motion_param = 0;
    }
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

std::atomic<int> g_profile_enabled_cache{-1};

bool ProfileEnabledSlow() noexcept {
    const bool enabled = bb_env_on("BB_GAME_VK_DIRECT_PROFILE");
    g_profile_enabled_cache.store(enabled ? 1 : 0, std::memory_order_relaxed);
    return enabled;
}

bool Detail::RecordCpuProfileEnabled() noexcept {
#if defined(__linux__)
    static const bool enabled = ProfileEnabled() && bb_env_on("BB_GAME_VK_DIRECT_PROFILE_CPU");
    return enabled;
#else
    return false;
#endif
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
    static std::atomic<uint64_t> cache{0};
    return Enabled() && bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return !bb_env_off("BB_GAME_VK_DIRECT_GPU_VB_IB");
    });
}

bool GpuVbHwEnabled() noexcept {
    static std::atomic<uint64_t> cache{0};
    return GpuVbIbEnabled() && bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return !bb_env_off("BB_GAME_VK_DIRECT_GPU_VB_HW");
    });
}

bool ReadVbMirrorsEnabled() noexcept {
    const bool has_inst = Detail::g_instance != nullptr;
    const bool integrated = has_inst && Detail::g_instance->IsIntegrated();
    const bool gvh = GpuVbHwEnabled();
    static std::atomic<u64> cache{0};
    const u32 ep = bb_env_cache_epoch();
    const u64 tag = (u64(ep) << 4) | (u64(has_inst) << 3) | (u64(integrated) << 2) | (u64(gvh) << 1) | 1ull;
    const u64 cur = cache.load(std::memory_order_relaxed);
    if ((cur & ~0x8000000000000000ull) == tag) {
        return (cur & 0x8000000000000000ull) != 0;
    }
    const bool on = (!gvh || !has_inst)
                        ? (bb_env_on("BB_GAME_VK_DIRECT_READ_VB_MIRRORS") != 0)
                        : VideoCore::DeviceClassEnvOn("BB_GAME_VK_DIRECT_READ_VB_MIRRORS",
                                                      integrated);
    cache.store((tag & ~0x8000000000000000ull) | (on ? 0x8000000000000000ull : 0ull),
                std::memory_order_relaxed);
    return on;
}

bool ReadIbMirrorsEnabled() noexcept {
    const bool has_inst = Detail::g_instance != nullptr;
    const bool integrated = has_inst && Detail::g_instance->IsIntegrated();
    const bool gvi = GpuVbIbEnabled();
    static std::atomic<u64> cache{0};
    const u32 ep = bb_env_cache_epoch();
    const u64 tag = (u64(ep) << 4) | (u64(has_inst) << 3) | (u64(integrated) << 2) | (u64(gvi) << 1) | 1ull;
    const u64 cur = cache.load(std::memory_order_relaxed);
    if ((cur & ~0x8000000000000000ull) == tag) {
        return (cur & 0x8000000000000000ull) != 0;
    }
    const bool on = (!gvi || !has_inst)
                        ? (bb_env_on("BB_GAME_VK_DIRECT_READ_IB_MIRRORS") != 0)
                        : VideoCore::DeviceClassEnvOn("BB_GAME_VK_DIRECT_READ_IB_MIRRORS",
                                                      integrated);
    cache.store((tag & ~0x8000000000000000ull) | (on ? 0x8000000000000000ull : 0ull),
                std::memory_order_relaxed);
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

bool FrameFatesEnabled() noexcept {
    static const bool enabled = bb_env_on("BB_GAME_VK_FRAME_FATES");
    return enabled;
}

u64 FrameFatesMinNonSpan() noexcept {
    static const u64 min_nonspan = []() -> u64 {
        const char* raw = bb_env("BB_GAME_VK_FRAME_FATES_MIN_NONSPAN");
        if (raw == nullptr || raw[0] < '0' || raw[0] > '9') {
            return 150;
        }
        char* end = nullptr;
        const unsigned long long parsed = std::strtoull(raw, &end, 10);
        if (end == raw || *end != '\0') {
            return 150;
        }
        return u64(parsed);
    }();
    return min_nonspan;
}

std::string FormatFrameFatesLine(const FrameFatesSnapshot& s) {
    std::string out;
    char hdr[192];
    std::snprintf(hdr, sizeof(hdr),
                  "frame=%llu frame_ms=%.2f gpucomm_ms=%.2f span=%llu non_span=%llu",
                  static_cast<unsigned long long>(s.frame), s.frame_ms, s.gpucomm_ms,
                  static_cast<unsigned long long>(s.span_draws),
                  static_cast<unsigned long long>(s.non_span_draws));
    out = hdr;

    const auto append_kv = [&out](const char* key, u64 val) {
        if (val == 0) {
            return;
        }
        char buf[64];
        std::snprintf(buf, sizeof(buf), " %s=%llu", key, static_cast<unsigned long long>(val));
        out += buf;
    };

    append_kv("rec_env", s.rec_env);
    append_kv("rec_pipe", s.rec_pipe);
    append_kv("rec_idx", s.rec_index);
    append_kv("rec_vfetch", s.rec_vfetch);
    append_kv("rec_limit", s.rec_limit);
    append_kv("rec_state", s.rec_state);

    static constexpr const char* kCloseNames[9] = {
        "close_BreaksOp", "close_BreaksReg", "close_DrawReject",
        "close_EnvChange", "close_Submit",   "close_CloseHook",
        "close_Rollover",  "close_ClearState", "close_Other"};
    for (std::size_t i = 0; i < 9; ++i) {
        append_kv(kCloseNames[i], s.close_reasons[i]);
    }

    append_kv("exec_static", s.exec_hash_static);
    append_kv("exec_dyn", s.exec_hash_dynamic);
    append_kv("exec_mem", s.exec_mem);
    append_kv("exec_epoch", s.exec_epoch);
    append_kv("exec_rseq", s.exec_ready_seq);
    append_kv("exec_fmt", s.exec_formats);
    append_kv("exec_other", s.exec_other);
    append_kv("evicted", s.spans_evicted);
    return out;
}

FrameFatesSnapshot ComputeFrameFatesSnapshot(u64 frame,
                                                 std::chrono::steady_clock::time_point now,
                                                 bool& out_initialized) noexcept {
    FrameFatesPrevState& prev = g_frame_fates_prev;

    u64 now_gpu_ns = 0;
#ifndef _WIN32
    if (timespec ts{}; clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) == 0) {
        now_gpu_ns = u64(ts.tv_sec) * 1'000'000'000ull + u64(ts.tv_nsec);
    }
#endif

    const auto delta = [](u64 cur, u64& last) noexcept -> u64 {
        const u64 d = cur >= last ? cur - last : cur;
        last = cur;
        return d;
    };

    const u64 cur_span = BbStats::span_draws.load(std::memory_order_relaxed);
    const u64 cur_non_span = BbStats::draws.load(std::memory_order_relaxed);
    const u64 cur_rec_env = g_count.spans_rejected_env.load(std::memory_order_relaxed);
    const u64 cur_rec_pipe = g_count.spans_rejected_pipeline.load(std::memory_order_relaxed);
    const u64 cur_rec_index = g_count.spans_rejected_index.load(std::memory_order_relaxed);
    const u64 cur_rec_vfetch = g_count.spans_rejected_vfetch.load(std::memory_order_relaxed);
    const u64 cur_rec_limit = g_count.spans_rejected_limit.load(std::memory_order_relaxed);
    const u64 cur_rec_state = g_count.spans_rejected_state.load(std::memory_order_relaxed);
    std::array<u64, 9> cur_close{};
    for (std::size_t i = 0; i < 9; ++i) {
        cur_close[i] = g_count.close_reasons[i].load(std::memory_order_relaxed);
    }
    const u64 cur_exec_static = g_count.exec_hash_static.load(std::memory_order_relaxed);
    const u64 cur_exec_dyn = g_count.exec_hash_dynamic.load(std::memory_order_relaxed);
    const u64 cur_exec_mem = g_count.exec_mem.load(std::memory_order_relaxed);
    const u64 cur_exec_epoch = g_count.exec_epoch.load(std::memory_order_relaxed);
    const u64 cur_exec_rseq = g_count.exec_ready_seq.load(std::memory_order_relaxed);
    const u64 cur_exec_fmt = g_count.exec_formats.load(std::memory_order_relaxed);
    const u64 cur_exec_other = g_count.exec_other.load(std::memory_order_relaxed);
    const u64 cur_evicted = g_count.spans_evicted.load(std::memory_order_relaxed);

    if (!prev.initialized) {
        prev.initialized = true;
        prev.last_time = now;
        prev.last_log = now - std::chrono::seconds(1);
        prev.gpu_ns = now_gpu_ns;
        prev.span_draws = cur_span;
        prev.non_span_draws = cur_non_span;
        prev.rec_env = cur_rec_env;
        prev.rec_pipe = cur_rec_pipe;
        prev.rec_index = cur_rec_index;
        prev.rec_vfetch = cur_rec_vfetch;
        prev.rec_limit = cur_rec_limit;
        prev.rec_state = cur_rec_state;
        prev.close_reasons = cur_close;
        prev.exec_hash_static = cur_exec_static;
        prev.exec_hash_dynamic = cur_exec_dyn;
        prev.exec_mem = cur_exec_mem;
        prev.exec_epoch = cur_exec_epoch;
        prev.exec_ready_seq = cur_exec_rseq;
        prev.exec_formats = cur_exec_fmt;
        prev.exec_other = cur_exec_other;
        prev.spans_evicted = cur_evicted;
        out_initialized = false;
        return FrameFatesSnapshot{};
    }

    FrameFatesSnapshot snap{};
    snap.frame = frame;
    snap.frame_ms = std::chrono::duration<double, std::milli>(now - prev.last_time).count();
    prev.last_time = now;
    snap.gpucomm_ms = double(delta(now_gpu_ns, prev.gpu_ns)) / 1e6;
    snap.span_draws = delta(cur_span, prev.span_draws);
    snap.non_span_draws = delta(cur_non_span, prev.non_span_draws);
    snap.rec_env = delta(cur_rec_env, prev.rec_env);
    snap.rec_pipe = delta(cur_rec_pipe, prev.rec_pipe);
    snap.rec_index = delta(cur_rec_index, prev.rec_index);
    snap.rec_vfetch = delta(cur_rec_vfetch, prev.rec_vfetch);
    snap.rec_limit = delta(cur_rec_limit, prev.rec_limit);
    snap.rec_state = delta(cur_rec_state, prev.rec_state);
    for (std::size_t i = 0; i < 9; ++i) {
        snap.close_reasons[i] = delta(cur_close[i], prev.close_reasons[i]);
    }
    snap.exec_hash_static = delta(cur_exec_static, prev.exec_hash_static);
    snap.exec_hash_dynamic = delta(cur_exec_dyn, prev.exec_hash_dynamic);
    snap.exec_mem = delta(cur_exec_mem, prev.exec_mem);
    snap.exec_epoch = delta(cur_exec_epoch, prev.exec_epoch);
    snap.exec_ready_seq = delta(cur_exec_rseq, prev.exec_ready_seq);
    snap.exec_formats = delta(cur_exec_fmt, prev.exec_formats);
    snap.exec_other = delta(cur_exec_other, prev.exec_other);
    snap.spans_evicted = delta(cur_evicted, prev.spans_evicted);
    out_initialized = true;
    return snap;
}

void OnFrameFatesBoundary(u64 frame) noexcept {
    using Clock = std::chrono::steady_clock;
    const auto now = Clock::now();
    bool initialized = false;
    const FrameFatesSnapshot snap = ComputeFrameFatesSnapshot(frame, now, initialized);
    if (!initialized) {
        return;
    }

    const u64 min_nonspan = FrameFatesMinNonSpan();
    if (snap.non_span_draws < min_nonspan && snap.frame_ms < 11.0) {
        return;
    }
    if (std::chrono::duration_cast<std::chrono::milliseconds>(now - g_frame_fates_prev.last_log)
            .count() < 50) {
        return;
    }
    g_frame_fates_prev.last_log = now;
    LOG_INFO(Render, "GameVK frame_fates: {}", FormatFrameFatesLine(snap));
}

FrameFatesSnapshot StepFrameFatesForTest(u64 frame, u64 add_exec_epoch, u64 add_rec_pipe,
                                         u64 add_evicted, bool simulate_report_reset) noexcept {
    if (add_exec_epoch != 0) {
        g_count.exec_epoch.fetch_add(add_exec_epoch, std::memory_order_relaxed);
    }
    if (add_rec_pipe != 0) {
        g_count.spans_rejected_pipeline.fetch_add(add_rec_pipe, std::memory_order_relaxed);
    }
    if (add_evicted != 0) {
        g_count.spans_evicted.fetch_add(add_evicted, std::memory_order_relaxed);
    }
    if (simulate_report_reset) {
        (void)g_count.exec_epoch.exchange(0, std::memory_order_relaxed);
        (void)g_count.spans_rejected_pipeline.exchange(0, std::memory_order_relaxed);
        (void)g_count.spans_evicted.exchange(0, std::memory_order_relaxed);
        ResetFrameFatesPrevGCounts();
        return FrameFatesSnapshot{};
    }
    bool initialized = false;
    return ComputeFrameFatesSnapshot(frame, std::chrono::steady_clock::now(), initialized);
}

} // namespace Vulkan::GameVkDirect

