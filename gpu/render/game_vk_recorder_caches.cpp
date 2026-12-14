// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/game_vk_pass_scale.h"
#include "render/game_vk_recorder_internal.h"
#include "gnm_lib/gnm_hle_direct_state.h"
#include "render/v2_direct_bindless_row.h"
#include "upscale/ui_composition.h"

namespace Vulkan::GameVkDirect {
namespace Detail {

void Counters::Reset() {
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
        dirty_fp_total.store(0, std::memory_order_relaxed);
        dirty_fp_pipe.store(0, std::memory_order_relaxed);
        dirty_fp_mat.store(0, std::memory_order_relaxed);
        dirty_fp_mru.store(0, std::memory_order_relaxed);
        dirty_fp_dyn.store(0, std::memory_order_relaxed);
        dirty_fp_vb.store(0, std::memory_order_relaxed);
        dirty_fp_ud.store(0, std::memory_order_relaxed);
        for (std::atomic<u64>& c : dirty_fp_miss) {
            c.store(0, std::memory_order_relaxed);
        }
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

} // namespace Detail

void GameThreadCtx::FlushLocalCounters() noexcept {
        using Detail::g_count;
        using Detail::kCloseReasonCount;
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
        flush_one(local_count.dirty_fp_total, g_count.dirty_fp_total);
        flush_one(local_count.dirty_fp_pipe, g_count.dirty_fp_pipe);
        flush_one(local_count.dirty_fp_mat, g_count.dirty_fp_mat);
        flush_one(local_count.dirty_fp_mru, g_count.dirty_fp_mru);
        flush_one(local_count.dirty_fp_dyn, g_count.dirty_fp_dyn);
        flush_one(local_count.dirty_fp_vb, g_count.dirty_fp_vb);
        flush_one(local_count.dirty_fp_ud, g_count.dirty_fp_ud);
        for (u32 i = 0; i < u32(DirtyFastPathMiss::Count); ++i) {
            flush_one(local_count.dirty_fp_miss[i], g_count.dirty_fp_miss[i]);
        }
        local_count.pending = 0;
}

namespace Detail {


void NoteUnboundSpan(u64 start_addr, u32 dwords, u64 publish_seq) noexcept {
    if (g_unbound_pages == nullptr || start_addr == 0 || dwords == 0) {
        return;
    }
    UnboundStripe& stripe = UnboundStripeOf(start_addr >> 16);
    std::scoped_lock lock{stripe.mutex};
    if (!SpanNoUnboundEvictEnabled()) {
        for (UnboundEntry& e : stripe.entries) {
            if (e.start_addr == start_addr) {
                e.dwords = dwords;
                e.publish_seq = publish_seq;
                return;
            }
        }
    }
    stripe.entries.push_back(UnboundEntry{start_addr, dwords, publish_seq});
    stripe.approx_count.store(u32(stripe.entries.size()), std::memory_order_release);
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
            stripe.approx_count.store(u32(stripe.entries.size()), std::memory_order_release);
            return;
        }
    }
}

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
        if (stripe.approx_count.load(std::memory_order_acquire) == 0) {
            continue;
        }
        std::scoped_lock lock{stripe.mutex};
        for (auto it = stripe.entries.begin(); it != stripe.entries.end();) {
            if (it->start_addr >= guest_dcb_addr &&
                it->start_addr + u64(it->dwords) * 4 <= end_addr) {
                const bool dup_addr = SpanNoUnboundEvictEnabled() &&
                                      std::any_of(matched.begin(), matched.end(),
                                                  [&](const UnboundEntry& m) {
                                                      return m.start_addr == it->start_addr;
                                                  });
                if (!dup_addr) {
                    matched.push_back(*it);
                    it = stripe.entries.erase(it);
                    continue;
                }
            }
            ++it;
        }
        stripe.approx_count.store(u32(stripe.entries.size()), std::memory_order_release);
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

} // namespace Detail

bool SpanPoolOptEnabled() noexcept {
    static const bool enabled = !bb_env_off("BB_GAME_VK_DIRECT_SPAN_POOL_OPT");
    return enabled;
}

bool SpanNegCacheEnabled() noexcept {
    static const bool enabled = !bb_env_off("BB_GAME_VK_DIRECT_SPAN_NEGCACHE");
    return enabled;
}

bool Shadow1PassEnabled() noexcept {
    static const bool enabled = !bb_env_off("BB_GAME_VK_DIRECT_SHADOW_1PASS");
    return enabled;
}

bool TemplateExtEnabled() noexcept {
    static const bool enabled = !bb_env_off("BB_GAME_VK_DIRECT_TEMPLATE_EXT");
    return enabled;
}

bool PassScaleSlicedFixEnabled() noexcept {
    static std::atomic<u64> cached_epoch{0};
    static std::atomic<bool> cached_val{true};
    const u64 ep = bb_env_cache_epoch();
    if (cached_epoch.load(std::memory_order_relaxed) != ep) {
        const bool val = !bb_env_off("BB_PASS_SCALE_SLICED_FIX");
        cached_val.store(val, std::memory_order_relaxed);
        cached_epoch.store(ep, std::memory_order_release);
        return val;
    }
    return cached_val.load(std::memory_order_relaxed);
}

bool SpanNoUnboundEvictEnabled() noexcept {
    static const bool enabled = !bb_env_off("BB_SPAN_NO_UNBOUND_EVICT");
    return enabled;
}

bool BatchExecuteCommandsEnabled() noexcept {
    static const bool enabled = !bb_env_off("BB_BATCH_EXECUTE_COMMANDS");
    return enabled;
}

bool SkipUnusedPrepInputEnabled() noexcept {
    static const bool enabled = !bb_env_off("BB_SKIP_UNUSED_PREP_INPUT");
    return enabled;
}

bool RecordDrawDeltaEnabled() noexcept {
    static const bool enabled = !bb_env_off("BB_RECORD_DRAW_DELTA");
    return enabled;
}

bool SrtMaterialCacheEnabled() noexcept {
    static const bool enabled = !bb_env_off("BB_SRT_MATERIAL_CACHE");
    return enabled;
}

namespace {
struct ScenePassEnvSnapshot {
    bool valid = false;
    u32 scene_guest_width = 0;
    u32 scene_guest_height = 0;
    u32 configured_scene_size = 0;
    std::array<float, 2> configured_scene_scale{1.0f, 1.0f};
    std::array<u64, Gcn::NUM_COLOR_BUFFERS> color_addrs{};
    u64 depth_addr = 0;
};
std::atomic<u64> g_scene_env_seq{0};
ScenePassEnvSnapshot g_scene_env_data{};

bool ReadScenePassEnv(ScenePassEnvSnapshot& out) noexcept {
    for (u32 spin = 0; spin < 4u; ++spin) {
        const u64 s0 = g_scene_env_seq.load(std::memory_order_acquire);
        if ((s0 & 1ull) != 0ull || s0 == 0ull) {
            return false;
        }
        out = g_scene_env_data;
        std::atomic_thread_fence(std::memory_order_acquire);
        if (g_scene_env_seq.load(std::memory_order_relaxed) == s0) {
            return out.valid;
        }
    }
    return false;
}

bool ReadScenePassEnvCached(GameThreadCtx& ctx, ScenePassEnvSnapshot& out,
                            u64& out_seq) noexcept {
    const u64 s0 = g_scene_env_seq.load(std::memory_order_acquire);
    if (s0 != 0ull && (s0 & 1ull) == 0ull && ctx.scene_env_cache.seq == s0) {
        out_seq = s0;
        if (!ctx.scene_env_cache.valid) {
            return false;
        }
        out.valid = true;
        out.scene_guest_width = ctx.scene_env_cache.scene_guest_width;
        out.scene_guest_height = ctx.scene_env_cache.scene_guest_height;
        out.configured_scene_size = ctx.scene_env_cache.configured_scene_size;
        out.configured_scene_scale = ctx.scene_env_cache.configured_scene_scale;
        out.color_addrs = ctx.scene_env_cache.color_addrs;
        out.depth_addr = ctx.scene_env_cache.depth_addr;
        return true;
    }
    for (u32 spin = 0; spin < 4u; ++spin) {
        const u64 seq = g_scene_env_seq.load(std::memory_order_acquire);
        if ((seq & 1ull) != 0ull || seq == 0ull) {
            out_seq = 0ull;
            return false;
        }
        out = g_scene_env_data;
        std::atomic_thread_fence(std::memory_order_acquire);
        if (g_scene_env_seq.load(std::memory_order_relaxed) == seq) {
            ctx.scene_env_cache.seq = seq;
            ctx.scene_env_cache.valid = out.valid;
            ctx.scene_env_cache.scene_guest_width = out.scene_guest_width;
            ctx.scene_env_cache.scene_guest_height = out.scene_guest_height;
            ctx.scene_env_cache.configured_scene_size = out.configured_scene_size;
            ctx.scene_env_cache.configured_scene_scale = out.configured_scene_scale;
            ctx.scene_env_cache.color_addrs = out.color_addrs;
            ctx.scene_env_cache.depth_addr = out.depth_addr;
            out_seq = seq;
            return out.valid;
        }
    }
    out_seq = 0ull;
    return false;
}
} // namespace

void PublishScenePassEnv(u32 scene_size, const float target_scale[2],
                         const Gcn::Regs& regs, u32 guest_scene_size) noexcept {
    if (scene_size == 0 || target_scale == nullptr) {
        return;
    }
    const u32 sw = scene_size & 0xFFFFu;
    const u32 sh = scene_size >> 16;
    if (sw == 0 || sh == 0) {
        return;
    }
    const u32 gw = (guest_scene_size & 0xFFFFu) != 0 ? (guest_scene_size & 0xFFFFu) : sw;
    const u32 gh = (guest_scene_size >> 16) != 0 ? (guest_scene_size >> 16) : sh;
    ScenePassEnvSnapshot next{};
    next.valid = true;
    next.scene_guest_width = gw;
    next.scene_guest_height = gh;
    next.configured_scene_size = scene_size;
    next.configured_scene_scale = {target_scale[0], target_scale[1]};
    const bool color_dis =
        regs.color_control.mode == Gcn::ColorControl::OperationMode::Disable;
    if (!color_dis) {
        for (u32 i = 0; i < Gcn::NUM_COLOR_BUFFERS; ++i) {
            if (regs.color_target_mask.GetMask(i) != 0 && regs.color_buffers[i]) {
                next.color_addrs[i] = regs.color_buffers[i].Address();
            }
        }
    }
    next.depth_addr =
        regs.depth_buffer.DepthValid()
            ? regs.depth_buffer.DepthAddress()
            : (regs.depth_buffer.StencilValid() ? regs.depth_buffer.StencilAddress() : 0);

    const u64 prev = g_scene_env_seq.load(std::memory_order_relaxed);
    g_scene_env_seq.store(prev + 1ull, std::memory_order_release);
    g_scene_env_data = next;
    g_scene_env_seq.store(prev + 2ull, std::memory_order_release);
}

void PublishConfiguredScenePassEnv(u32 scene_size, const float target_scale[2],
                                   u32 guest_scene_size) noexcept {
    if (scene_size == 0 || target_scale == nullptr) {
        return;
    }
    const u32 sw = scene_size & 0xFFFFu;
    const u32 sh = scene_size >> 16;
    if (sw == 0 || sh == 0) {
        return;
    }
    const u32 gw = (guest_scene_size & 0xFFFFu) != 0 ? (guest_scene_size & 0xFFFFu) : sw;
    const u32 gh = (guest_scene_size >> 16) != 0 ? (guest_scene_size >> 16) : sh;
    ScenePassEnvSnapshot next{};
    next.valid = true;
    next.scene_guest_width = gw;
    next.scene_guest_height = gh;
    next.configured_scene_size = scene_size;
    next.configured_scene_scale = {target_scale[0], target_scale[1]};
    if (g_scene_env_data.valid && g_scene_env_data.scene_guest_width == gw &&
        g_scene_env_data.scene_guest_height == gh) {
        next.color_addrs = g_scene_env_data.color_addrs;
        next.depth_addr = g_scene_env_data.depth_addr;
    }
    const u64 prev = g_scene_env_seq.load(std::memory_order_relaxed);
    g_scene_env_seq.store(prev + 1ull, std::memory_order_release);
    g_scene_env_data = next;
    g_scene_env_seq.store(prev + 2ull, std::memory_order_release);
}

void InvalidateScenePassEnv(bool reset_last_scale) noexcept {
    const u64 prev = g_scene_env_seq.load(std::memory_order_relaxed);
    g_scene_env_seq.store(prev + 1ull, std::memory_order_release);
    g_scene_env_data = ScenePassEnvSnapshot{};
    g_scene_env_seq.store(prev + 2ull, std::memory_order_release);
    if (reset_last_scale) {
        Detail::ResetLastSceneScale();
    }
    Detail::BumpScaleSceneEpoch();
}

void PatchSpanPassParams(RecordedSpan& span, u32 live_scene_size, u32 live_motion_param,
                         u32 live_table_epoch, u32 live_table_masks) noexcept {
    if (!V2Ready::PassParamsBdaUsable() || span.pass_param_slots.empty()) {
        return;
    }
    const u64 zero_bda = V2Ready::ZeroBda();
    for (SpanPassParamSlot& entry : span.pass_param_slots) {
        Shader::AbiV2::ReadyCompactPassPush updated = entry.cpass;
        updated.scene_size = live_scene_size;
        if (entry.motion_vectors) {
            updated.motion_param = live_motion_param;
        }
        updated.table_epoch = live_table_epoch;
        updated.table_masks = live_table_masks;
        if (zero_bda != 0) {
            updated.zero_bda_lo = u32(zero_bda);
            updated.zero_bda_hi = u32(zero_bda >> 32);
        }
        if (std::memcmp(&updated, &entry.cpass, sizeof(updated)) != 0) {
            entry.cpass = updated;
            V2Ready::UpdatePassParamsSlot(entry.ring_slot, updated);
        }
    }
    span.recorded_cpass.scene_size = live_scene_size;
    if (span.published != nullptr && span.published->motion_vectors) {
        span.recorded_cpass.motion_param = live_motion_param;
    }
    span.recorded_cpass.table_epoch = live_table_epoch;
    span.recorded_cpass.table_masks = live_table_masks;
}

namespace Detail {

namespace {

constexpr std::size_t kMaxPooledSpans = 256;
constexpr std::size_t kMaxHeapSpans = 64;
constexpr std::size_t kMaxPooledSubmitLists = 32;

std::mutex g_span_pool_mutex;
std::vector<RecordedSpan> g_span_pool;
std::vector<RecordedSpan*> g_heap_span_pool;
std::vector<SubmitSpanList*> g_submit_list_pool;
std::atomic<u64> g_publish_seq{0};

[[nodiscard]] bool HasPooledCapacity(const RecordedSpan& sp) noexcept {
    return sp.slot_chunks.capacity() != 0 || sp.final_regs_delta.capacity() != 0 ||
           sp.ready_reads.capacity() != 0 || sp.upscaler_draws.capacity() != 0 ||
           sp.in_place_ranges.capacity() != 0 || sp.zero_cp_summary.reg_deltas.capacity() != 0 || sp.pass_param_slots.capacity() != 0;
}

constexpr u32 kNegCacheSets = 128;
constexpr u32 kNegCacheWays = 2;
constexpr u32 kNegCacheStrikeThreshold = 3;
constexpr u64 kNegCacheProbeIntervalFrames = 64;

struct SpanNegCacheSlot {
    std::atomic<u64> sig{0};
    std::atomic<u64> epoch{0};
    std::atomic<u32> strikes{0};
    std::atomic<u64> last_probe_frame{0};
};

std::array<SpanNegCacheSlot, kNegCacheSets * kNegCacheWays> g_span_negcache{};
std::atomic<u64> g_scale_scene_epoch{1};

[[nodiscard]] inline u32 NegCacheSetIdx(u64 sig) noexcept {
    u64 h = sig * 0x9E3779B97F4A7C15ull;
    h ^= h >> 32;
    return u32(h) & (kNegCacheSets - 1u);
}

} // namespace

void AcquirePooledSpan(RecordedSpan& dst) noexcept {
    if (!SpanPoolOptEnabled()) {
        dst = RecordedSpan{};
        return;
    }
    if (HasPooledCapacity(dst)) {
        dst.ResetForReuse();
        return;
    }
    std::scoped_lock lk{g_span_pool_mutex};
    if (!g_span_pool.empty()) {
        dst = std::move(g_span_pool.back());
        g_span_pool.pop_back();
        dst.ResetForReuse();
        return;
    }
    dst.ResetForReuse();
}

void RecyclePooledSpan(RecordedSpan&& src) noexcept {
    if (!SpanPoolOptEnabled() || !HasPooledCapacity(src)) {
        return;
    }
    src.ResetForReuse();
    std::scoped_lock lk{g_span_pool_mutex};
    if (g_span_pool.size() < kMaxPooledSpans) {
        g_span_pool.push_back(std::move(src));
    }
}

RecordedSpan* AcquireHeapSpanImpl() noexcept {
    if (SpanPoolOptEnabled()) {
        std::scoped_lock lk{g_span_pool_mutex};
        if (!g_heap_span_pool.empty()) {
            RecordedSpan* sp = g_heap_span_pool.back();
            g_heap_span_pool.pop_back();
            sp->ResetForReuse();
            return sp;
        }
    }
    return new RecordedSpan();
}

void RecycleHeapSpanImpl(RecordedSpan* span) noexcept {
    if (span == nullptr) {
        return;
    }
    if (SpanPoolOptEnabled()) {
        span->ResetForReuse();
        std::scoped_lock lk{g_span_pool_mutex};
        if (g_heap_span_pool.size() < kMaxHeapSpans) {
            g_heap_span_pool.push_back(span);
            return;
        }
    }
    delete span;
}

SubmitSpanList* AcquireSubmitSpanList() noexcept {
    if (SpanPoolOptEnabled()) {
        std::scoped_lock lk{g_span_pool_mutex};
        if (!g_submit_list_pool.empty()) {
            SubmitSpanList* list = g_submit_list_pool.back();
            g_submit_list_pool.pop_back();
            list->entries.clear();
            return list;
        }
    }
    return new SubmitSpanList();
}

void RecycleSubmitSpanList(SubmitSpanList* list) noexcept {
    if (list == nullptr) {
        return;
    }
    if (SpanPoolOptEnabled() && g_initialized.load(std::memory_order_acquire)) {
        for (SubmitSpanEntry& entry : list->entries) {
            if (!entry.consumed) {
                ReleaseUnusedSpan(entry.span);
                entry.consumed = true;
            }
            RecyclePooledSpan(std::move(entry.span));
        }
        list->entries.clear();
        std::scoped_lock lk{g_span_pool_mutex};
        if (g_submit_list_pool.size() < kMaxPooledSubmitLists) {
            g_submit_list_pool.push_back(list);
            return;
        }
    }
    delete list;
}

void ClearSpanPools() noexcept {
    std::vector<RecordedSpan> spans;
    std::vector<RecordedSpan*> heap_spans;
    std::vector<SubmitSpanList*> lists;
    {
        std::scoped_lock lk{g_span_pool_mutex};
        spans.swap(g_span_pool);
        heap_spans.swap(g_heap_span_pool);
        lists.swap(g_submit_list_pool);
    }
    for (RecordedSpan* sp : heap_spans) {
        delete sp;
    }
    for (SubmitSpanList* l : lists) {
        l->entries.clear();
        delete l;
    }
    for (auto& slot : g_span_negcache) {
        slot.sig.store(0, std::memory_order_relaxed);
        slot.strikes.store(0, std::memory_order_relaxed);
    }
}

void BumpScaleSceneEpoch() noexcept {
    g_scale_scene_epoch.fetch_add(1, std::memory_order_release);
}

u64 ScenePassEnvSeq() noexcept {
    return g_scene_env_seq.load(std::memory_order_acquire);
}

u64 ComputeSpanNegCacheSig(const PublishedPipeline& pub, u64 formats_hash,
                           const std::array<float, 2>& scale, u32 scene_size,
                           const Gcn::Regs& regs) noexcept {
    u64 h = 0xcbf29ce484222325ull;
    auto mix = [&](u64 v) noexcept {
        h ^= v;
        h *= 0x100000001b3ull;
    };
    mix(reinterpret_cast<uintptr_t>(&pub));
    mix(formats_hash);
    mix(u64(std::bit_cast<u32>(scale[0])) | (u64(std::bit_cast<u32>(scale[1])) << 32));
    mix(scene_size);
    const bool color_off = regs.color_control.mode == Gcn::ColorControl::OperationMode::Disable;
    const u64 cb0 = (!color_off && regs.color_target_mask.GetMask(0) != 0 && regs.color_buffers[0])
                        ? regs.color_buffers[0].Address()
                        : 0ull;
    const u64 db = regs.depth_buffer.DepthValid()
                       ? regs.depth_buffer.DepthAddress()
                       : (regs.depth_buffer.StencilValid() ? regs.depth_buffer.StencilAddress() : 0ull);
    mix(cb0);
    mix(db);
    mix((u64(std::bit_cast<u32>(regs.viewports[0].xscale)) << 32) |
        u64(std::bit_cast<u32>(regs.viewports[0].yscale)));
    return h != 0 ? h : 1ull;
}

bool ShouldSkipNegCachedSpan(u64 sig) noexcept {
    if (sig == 0 || !SpanNegCacheEnabled() || VerifyMode()) {
        return false;
    }
    const u64 cur_ep = g_scale_scene_epoch.load(std::memory_order_acquire);
    const u64 cur_frame = g_frame_index.load(std::memory_order_relaxed);
    const u32 base = NegCacheSetIdx(sig) * kNegCacheWays;
    for (u32 w = 0; w < kNegCacheWays; ++w) {
        SpanNegCacheSlot& s = g_span_negcache[base + w];
        if (s.sig.load(std::memory_order_acquire) != sig) {
            continue;
        }
        if (s.epoch.load(std::memory_order_acquire) != cur_ep) {
            s.strikes.store(0, std::memory_order_relaxed);
            return false;
        }
        if (s.strikes.load(std::memory_order_relaxed) < kNegCacheStrikeThreshold) {
            return false;
        }
        u64 prev_probe = s.last_probe_frame.load(std::memory_order_relaxed);
        if (cur_frame >= prev_probe + kNegCacheProbeIntervalFrames &&
            s.last_probe_frame.compare_exchange_strong(prev_probe, cur_frame,
                                                       std::memory_order_relaxed)) {
            return false; // Periodic 64-frame recovery probe.
        }
        return true;
    }
    return false;
}

void NoteSpanNegCacheRejectImpl(u64 sig) noexcept {
    if (sig == 0 || !SpanNegCacheEnabled()) {
        return;
    }
    const u64 cur_ep = g_scale_scene_epoch.load(std::memory_order_acquire);
    const u64 cur_frame = g_frame_index.load(std::memory_order_relaxed);
    const u32 base = NegCacheSetIdx(sig) * kNegCacheWays;
    u32 target = base;
    for (u32 w = 0; w < kNegCacheWays; ++w) {
        SpanNegCacheSlot& s = g_span_negcache[base + w];
        const u64 cur_sig = s.sig.load(std::memory_order_relaxed);
        if (cur_sig == sig) {
            if (s.epoch.load(std::memory_order_relaxed) != cur_ep) {
                s.epoch.store(cur_ep, std::memory_order_release);
                s.last_probe_frame.store(cur_frame, std::memory_order_relaxed);
                s.strikes.store(1u, std::memory_order_relaxed);
            } else {
                const u32 st = s.strikes.fetch_add(1u, std::memory_order_relaxed) + 1u;
                if (st == kNegCacheStrikeThreshold) {
                    s.last_probe_frame.store(cur_frame, std::memory_order_relaxed);
                }
            }
            return;
        }
        if (cur_sig == 0 || s.epoch.load(std::memory_order_relaxed) != cur_ep) {
            target = base + w;
        }
    }
    SpanNegCacheSlot& dst = g_span_negcache[target];
    dst.epoch.store(cur_ep, std::memory_order_relaxed);
    dst.last_probe_frame.store(cur_frame, std::memory_order_relaxed);
    dst.strikes.store(1u, std::memory_order_relaxed);
    dst.sig.store(sig, std::memory_order_release);
}

void NoteSpanNegCacheSuccessImpl(u64 sig) noexcept {
    if (sig == 0 || !SpanNegCacheEnabled()) {
        return;
    }
    const u32 base = NegCacheSetIdx(sig) * kNegCacheWays;
    for (u32 w = 0; w < kNegCacheWays; ++w) {
        SpanNegCacheSlot& s = g_span_negcache[base + w];
        if (s.sig.load(std::memory_order_acquire) == sig) {
            s.strikes.store(0, std::memory_order_relaxed);
            s.sig.store(0, std::memory_order_release);
        }
    }
}

void TakeSpansForSubmitList(u64 guest_dcb_addr, u32 dwords,
                            std::vector<SubmitSpanEntry>& out) noexcept {
    out.clear();
    if (guest_dcb_addr == 0 || dwords == 0 || g_spans == nullptr ||
        g_unbound_pages == nullptr) {
        return;
    }
    const u64 end_addr = guest_dcb_addr + u64(dwords) * 4;
    const bool pool_opt = SpanPoolOptEnabled();
    const u64 first_page = guest_dcb_addr >> 16;
    const u64 last_page = (end_addr - 1) >> 16;
    if (last_page - first_page > 64) {
        for (SpanBucket& bucket : *g_spans) {
            std::scoped_lock lock{bucket.mutex};
            for (std::size_t i = 0; i < bucket.spans.size();) {
                RecordedSpan& sp = bucket.spans[i];
                if (sp.bound_stamp == 0 && sp.start_addr >= guest_dcb_addr &&
                    sp.start_addr + u64(sp.dwords) * 4 <= end_addr) {
                    const u64 start_addr = sp.start_addr;
                    SubmitSpanEntry entry{};
                    entry.start_off = u32((start_addr - guest_dcb_addr) / 4);
                    entry.dwords = sp.dwords;
                    entry.first_word = sp.first_word;
                    entry.last_word = sp.last_word;
                    entry.span = std::move(sp);
                    out.push_back(std::move(entry));
                    if (pool_opt) {
                        if (i + 1 < bucket.spans.size()) {
                            bucket.spans[i] = std::move(bucket.spans.back());
                        }
                        bucket.spans.pop_back();
                    } else {
                        bucket.spans.erase(bucket.spans.begin() + std::ptrdiff_t(i));
                    }
                    RemoveUnboundSpan(start_addr);
                } else {
                    ++i;
                }
            }
        }
    } else {
        static thread_local std::vector<UnboundEntry> matched;
        matched.clear();
        const bool no_evict = SpanNoUnboundEvictEnabled();
        for (u64 page = first_page; page <= last_page; ++page) {
            UnboundStripe& stripe = UnboundStripeOf(page);
            std::scoped_lock lock{stripe.mutex};
            for (std::size_t i = 0; i < stripe.entries.size();) {
                const UnboundEntry& ue = stripe.entries[i];
                if (ue.start_addr >= guest_dcb_addr &&
                    ue.start_addr + u64(ue.dwords) * 4 <= end_addr) {
                    const bool dup_addr =
                        no_evict && std::any_of(matched.begin(), matched.end(),
                                                [&](const UnboundEntry& m) {
                                                    return m.start_addr == ue.start_addr;
                                                });
                    if (!dup_addr) {
                        matched.push_back(ue);
                        if (pool_opt && !no_evict) {
                            if (i + 1 < stripe.entries.size()) {
                                stripe.entries[i] = stripe.entries.back();
                            }
                            stripe.entries.pop_back();
                        } else {
                            stripe.entries.erase(stripe.entries.begin() + std::ptrdiff_t(i));
                        }
                        continue;
                    }
                }
                ++i;
            }
            stripe.approx_count.store(u32(stripe.entries.size()), std::memory_order_release);
        }
        for (const UnboundEntry& e : matched) {
            SpanBucket& bucket = BucketOf(e.start_addr);
            std::scoped_lock lock{bucket.mutex};
            for (std::size_t i = 0; i < bucket.spans.size(); ++i) {
                RecordedSpan& sp = bucket.spans[i];
                if (sp.bound_stamp == 0 && sp.start_addr == e.start_addr &&
                    sp.dwords == e.dwords) {
                    SubmitSpanEntry entry{};
                    entry.start_off = u32((sp.start_addr - guest_dcb_addr) / 4);
                    entry.dwords = sp.dwords;
                    entry.first_word = sp.first_word;
                    entry.last_word = sp.last_word;
                    entry.span = std::move(sp);
                    out.push_back(std::move(entry));
                    if (pool_opt && !no_evict) {
                        if (i + 1 < bucket.spans.size()) {
                            bucket.spans[i] = std::move(bucket.spans.back());
                        }
                        bucket.spans.pop_back();
                    } else {
                        bucket.spans.erase(bucket.spans.begin() + std::ptrdiff_t(i));
                    }
                    break;
                }
            }
        }
    }
    std::sort(out.begin(), out.end(),
              [](const SubmitSpanEntry& a, const SubmitSpanEntry& b) {
                  return a.start_off < b.start_off;
              });
}

void PeekSpansForZeroCp(u64 guest_dcb_addr, u32 dwords, const u32* dcb_words, u64 submit_stamp,
                        std::vector<BbCp::ZeroCp::ZeroCpSpanSlice>& out,
                        std::vector<BbCp::ZeroCp::SpanZeroCpSummary>& out_summaries,
                        std::vector<u64>* out_draw_addrs) noexcept {
    out.clear();
    out_summaries.clear();
    if (out_draw_addrs != nullptr) {
        out_draw_addrs->clear();
    }
    if (guest_dcb_addr == 0 || dwords == 0 || g_spans == nullptr) {
        return;
    }
    const u64 end_addr = guest_dcb_addr + u64(dwords) * 4u;
    const auto collect_span = [&](RecordedSpan& sp, bool remove_unbound) {
        const u32 off = u32((sp.start_addr - guest_dcb_addr) / 4u);
        if (sp.packets_hash != 0 && dcb_words != nullptr && off + sp.dwords <= dwords) {
            const u32* const pkts = dcb_words + off;
            if (pkts[0] != sp.first_word || pkts[sp.dwords - 1u] != sp.last_word ||
                HashPacketDwords(pkts, sp.dwords) != sp.packets_hash) {
                return;
            }
            if (submit_stamp != 0) {
                sp.bound_stamp = submit_stamp;
            }
        } else if (sp.packets_hash == 0 && sp.first_word == 0 && sp.last_word == 0 &&
                   (HookDirectOn() || HookDirectAutoDisabled() ||
                    (Enabled() && BbGnmHle::GnmHleDirectRegsEnabled() && !VerifyMode() &&
                     !HookDirectVerify())) &&
                   submit_stamp != 0) {
            sp.bound_stamp = submit_stamp;
            if (remove_unbound) {
                RemoveUnboundSpan(sp.start_addr);
            }
        }
        u32 sum_p1 = 0u;
        if (sp.zero_cp_summary.valid) {
            out_summaries.push_back(sp.zero_cp_summary);
            sum_p1 = u32(out_summaries.size());
        }
        out.push_back(BbCp::ZeroCp::ZeroCpSpanSlice{
            .dcb_off = off,
            .dwords = sp.dwords,
            .draws = sp.draws,
            .flags = BbCp::ZeroCp::SpanSliceFlags::Pack(sp.has_target_hint_reg, sum_p1),
        });
        if (out_draw_addrs != nullptr) {
            out_draw_addrs->insert(out_draw_addrs->end(), sp.draw_addrs.begin(),
                                   sp.draw_addrs.end());
        }
    };
    // Hashed spans (`!(HookDirectOn() || (Enabled() && BbGnmHle::GnmHleDirectRegsEnabled() && !VerifyMode() && !HookDirectVerify()))` or mixed spans with `packets_hash != 0`) are not indexed in
    // `g_unbound_pages` when `RangeSkipEnabled()` is off, so scan the stripe buckets unless pure
    // `(HookDirectOn() || (Enabled() && BbGnmHle::GnmHleDirectRegsEnabled() && !VerifyMode() && !HookDirectVerify()))` unbound indexing is active on a compact range.
    const u64 first_page = guest_dcb_addr >> 16;
    const u64 last_page = (end_addr - 1u) >> 16;
    if (!(HookDirectOn() || (Enabled() && BbGnmHle::GnmHleDirectRegsEnabled() && !VerifyMode() && !HookDirectVerify())) || g_unbound_pages == nullptr || last_page - first_page > 64u) {
        for (SpanBucket& bucket : *g_spans) {
            std::scoped_lock lock{bucket.mutex};
            for (RecordedSpan& sp : bucket.spans) {
                if (sp.bound_stamp == 0 && sp.start_addr >= guest_dcb_addr &&
                    sp.start_addr + u64(sp.dwords) * 4u <= end_addr) {
                    collect_span(sp, true);
                }
            }
        }
    } else {
        static thread_local std::vector<UnboundEntry> matched;
        matched.clear();
        for (u64 page = first_page; page <= last_page; ++page) {
            UnboundStripe& stripe = UnboundStripeOf(page);
            if (stripe.approx_count.load(std::memory_order_acquire) == 0) {
                continue;
            }
            std::scoped_lock lock{stripe.mutex};
            for (auto it = stripe.entries.begin(); it != stripe.entries.end();) {
                if (it->start_addr >= guest_dcb_addr &&
                    it->start_addr + u64(it->dwords) * 4u <= end_addr) {
                    const bool dup_addr = SpanNoUnboundEvictEnabled() &&
                                          std::any_of(matched.begin(), matched.end(),
                                                      [&](const UnboundEntry& m) {
                                                          return m.start_addr == it->start_addr;
                                                      });
                    if (!dup_addr) {
                        matched.push_back(*it);
                        if (submit_stamp != 0) {
                            it = stripe.entries.erase(it);
                            continue;
                        }
                    }
                }
                ++it;
            }
            if (submit_stamp != 0) {
                stripe.approx_count.store(u32(stripe.entries.size()), std::memory_order_release);
            }
        }
        for (const UnboundEntry& e : matched) {
            SpanBucket& bucket = BucketOf(e.start_addr);
            std::scoped_lock lock{bucket.mutex};
            for (RecordedSpan& sp : bucket.spans) {
                if (sp.bound_stamp == 0 && sp.start_addr == e.start_addr &&
                    sp.dwords == e.dwords) {
                    collect_span(sp, false);
                    break;
                }
            }
        }
    }
    std::sort(out.begin(), out.end(),
              [](const BbCp::ZeroCp::ZeroCpSpanSlice& a, const BbCp::ZeroCp::ZeroCpSpanSlice& b) {
                  return a.dcb_off < b.dcb_off;
              });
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
    vk::CommandBufferAllocateInfo alloc_info{};
    alloc_info.commandPool = ctx.pool.get();
    alloc_info.level = vk::CommandBufferLevel::eSecondary;
    alloc_info.commandBufferCount = kBatch;
    vk::Device device = g_instance->GetDevice();
    vk::ResultValue<std::vector<vk::CommandBuffer>> allocated =
        device.allocateCommandBuffers(alloc_info);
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
    if (!build.occ_allocated_slots.empty()) {
        DiscardSpanOcclusionSlots(build.occ_allocated_slots);
        build.occ_allocated_slots.clear();
    }
    build.occ_recorded_events.clear();
    build.occ.Reset();
}

void NoteOpenSpan(GameThreadCtx& ctx, bool open, u64 addr) noexcept {
    if (open) {
        ctx.open_span_addr.store(addr, std::memory_order_relaxed);
        if (!ctx.has_open_span.exchange(true, std::memory_order_release)) {
            g_open_spans_count.fetch_add(1, std::memory_order_relaxed);
        }
    } else {
        if (ctx.has_open_span.exchange(false, std::memory_order_release)) {
            g_open_spans_count.fetch_sub(1, std::memory_order_relaxed);
        }
    }
}

/// Clears one build for reuse. Unlike `build = {}` this keeps the span-delta vectors' capacity:
/// a span close must not free and re-allocate them on every span.
void ResetBuildState(GameThreadCtx::Build& build) noexcept {
    build.open = false;
    AcquirePooledSpan(build.span);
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
    build.chunk_inputs_omitted = false;
    build.primary_stream = nullptr;
    build.has_primary_sig = false;
    build.prologue_host_barrier_emitted = false;
    build.read_chunk_dedup.Reset();
    build.has_last_resolved_hw_vb = false;
    build.last_resolved_hw_vb_pub = nullptr;
    build.last_cpass_bda = 0;
    build.last_cpass = {};
    build.last_write_masks = {};
    build.has_last_write_masks = false;
    build.dyn_state.Reset();
    build.any_draw = false;
    build.delta.Clear();
    build.occ.Reset();
    build.occ_allocated_slots.clear();
    build.occ_recorded_events.clear();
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
    build.last_emitted_draw_id = ~0u;
    build.multi_draw_dedup_draw_id = false;
    build.multi_draw.Reset();
    build.mirror_ref_dedup.Reset();
    build.dirty_fastpath.Reset();
}

void ResetBuild(GameThreadCtx& ctx) noexcept {
    ReleaseBuildChunks(ctx.build);
    ResetBuildState(ctx.build);
    NoteOpenSpan(ctx, false, 0);
}

namespace {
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


} // namespace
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
        FlushPendingMultiDraw(build);
        if (const vk::QueryPool qpool = SpanOcclusionQueryPool(); qpool) {
            build.occ.FinalizeBeforeEnd([&](u32 slot) { build.cmdbuf.endQuery(qpool, slot); });
        } else {
            build.occ.Reset();
        }
        span.occlusion_covers_all_draws = build.occ.covers_all_draws;
        span.occlusion_open_at_end = build.occ.Counting();
        span.occlusion_query_slots = std::move(build.occ_allocated_slots);
        span.occlusion_events = std::move(build.occ_recorded_events);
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
                if (!build.chunk_inputs_omitted) {
                    FlushInputs(build.slots.first, build.slots.used);
                }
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
                                             build.slots.host_resolve_snapshot,
                                             build.chunk_inputs_omitted);
                    } else {
                        if (V2DirectBindless::FastEnabled()) {
                            FlushRows(build.slots.first, build.slots.used);
                        }
                        span.any_gpu_prep_needed = true;
                    }
                } else if (V2DirectBindless::FastEnabled()) {
                    FlushRows(build.slots.first, build.slots.used);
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
        {
            BbCp::ZeroCp::SpanZeroCpSummary& zs = span.zero_cp_summary;
            zs = {};
            zs.valid = true;
            zs.has_index_base = span.has_index_base;
            zs.explicit_vgt_dma_base_hi = build.delta.committed_explicit_vgt_dma_base_hi;
            zs.final_index_base = span.final_index_base;
            zs.has_index_type = span.has_index_type;
            zs.final_index_type = span.final_index_type;
            zs.has_num_instances = span.has_num_instances;
            zs.final_num_instances = span.final_num_instances;
            zs.has_strmout_flush = build.delta.committed_strmout_flush;
            zs.has_indirect_args = build.delta.committed_has_indirect_args;
            zs.final_indirect_args = build.delta.committed_indirect_args;
            span.has_indirect_args = build.delta.committed_has_indirect_args;
            span.final_indirect_args = build.delta.committed_indirect_args;
            zs.reg_deltas.reserve(span.final_regs_delta.size());
            for (const auto& [w, v] : span.final_regs_delta) {
                zs.reg_deltas.push_back({w, v});
            }
            zs.extent_hints = build.delta.committed_extents;
            zs.occlusion_event_addrs.reserve(span.occlusion_events.size());
            for (const SpanOcclusionEventRecord& ev : span.occlusion_events) {
                zs.occlusion_event_addrs.push_back(ev.address);
            }
        }
        span.secondary_cmdbuf = build.cmdbuf;
        span.owner = &ctx;
        span.publish_frame = g_frame_index.load(std::memory_order_acquire);
        // The digest was folded while the packets were walked; under HOOK_DIRECT=1, spans are
        // bound to work->stamp in OnSubmitGfx without touching guest words or hashing packets.
        const bool stamp_bound_mode = (HookDirectOn() || (Enabled() && BbGnmHle::GnmHleDirectRegsEnabled() && !VerifyMode() && !HookDirectVerify())) && build.committed_hash == 0;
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
            span.dynamic_motion.empty() && span.ce_draws.empty() &&
            !span.any_written_target_image) {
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
        const bool pool_opt = SpanPoolOptEnabled();
        span.publish_seq = g_publish_seq.fetch_add(1, std::memory_order_relaxed) + 1u;
        const u64 span_publish_seq = span.publish_seq;
        const u64 cur_pub_frame = span.publish_frame;
        const bool no_unbound_evict = SpanNoUnboundEvictEnabled();
        constexpr std::size_t kMaxLiveSpansNoEvict = 4096u;
        {
            SpanBucket& bucket = BucketOf(span_start_addr);
            std::scoped_lock lock{bucket.mutex};
            for (std::size_t i = 0; i < bucket.spans.size();) {
                RecordedSpan& cand = bucket.spans[i];
                const bool expired_dead_branch =
                    no_unbound_evict && cur_pub_frame > cand.publish_frame + 4u;
                const bool same_unbound =
                    !no_unbound_evict && stamp_bound_mode && cand.bound_stamp == 0 &&
                    cand.start_addr == span_start_addr;
                const bool same_hashed =
                    !stamp_bound_mode && cand.packets_hash != 0 &&
                    cand.start_addr == span_start_addr && cand.dwords == span_dwords &&
                    cand.packets_hash == span.packets_hash &&
                    (!no_unbound_evict || cand.bound_stamp == 0);
                const bool same_range_unbound =
                    !no_unbound_evict && RangeSkipEnabled() && cand.bound_stamp == 0 &&
                    cand.start_addr == span_start_addr;
                if (!expired_dead_branch && !same_unbound && !same_hashed && !same_range_unbound) {
                    ++i;
                    continue;
                }
                if (ReportEnabled()) {
                    NoteZeroAbSpanFate(cand.draw_addrs, ZeroAbInlineReason::ExecEvicted);
                }
                if (cand.bound_stamp == 0) {
                    RemoveUnboundSpan(cand.start_addr);
                }
                RecycleSecondary(cand.owner, cand.secondary_cmdbuf, 0);
                for (const SlotChunk& chunk : cand.slot_chunks) {
                    DiscardChunk(chunk.first_slot, chunk.count);
                }
                if (!cand.occlusion_query_slots.empty()) {
                    DiscardSpanOcclusionSlots(cand.occlusion_query_slots);
                }
                if (pool_opt) {
                    RecordedSpan evicted = std::move(cand);
                    if (!no_unbound_evict && i + 1 < bucket.spans.size()) {
                        bucket.spans[i] = std::move(bucket.spans.back());
                        bucket.spans.pop_back();
                    } else {
                        bucket.spans.erase(bucket.spans.begin() + std::ptrdiff_t(i));
                    }
                    RecyclePooledSpan(std::move(evicted));
                } else {
                    bucket.spans.erase(bucket.spans.begin() + std::ptrdiff_t(i));
                }
                g_count.spans_evicted.fetch_add(1, std::memory_order_relaxed);
            }
            const std::size_t max_stripe =
                no_unbound_evict ? kMaxLiveSpansNoEvict : std::size_t(kSpansPerStripe);
            if (bucket.spans.size() >= max_stripe) {
                std::size_t victim_idx = 0;
                if (pool_opt || no_unbound_evict) {
                    for (std::size_t k = 1; k < bucket.spans.size(); ++k) {
                        if (bucket.spans[k].publish_seq < bucket.spans[victim_idx].publish_seq) {
                            victim_idx = k;
                        }
                    }
                }
                RecordedSpan& old = bucket.spans[victim_idx];
                if (ReportEnabled()) {
                    NoteZeroAbSpanFate(old.draw_addrs, ZeroAbInlineReason::ExecEvicted);
                }
                if (old.bound_stamp == 0) {
                    RemoveUnboundSpan(old.start_addr);
                }
                RecycleSecondary(old.owner, old.secondary_cmdbuf, 0);
                for (const SlotChunk& chunk : old.slot_chunks) {
                    DiscardChunk(chunk.first_slot, chunk.count);
                }
                if (!old.occlusion_query_slots.empty()) {
                    DiscardSpanOcclusionSlots(old.occlusion_query_slots);
                }
                if (pool_opt || no_unbound_evict) {
                    RecordedSpan evicted = std::move(old);
                    if (!no_unbound_evict && victim_idx + 1 < bucket.spans.size()) {
                        bucket.spans[victim_idx] = std::move(bucket.spans.back());
                        bucket.spans.pop_back();
                    } else {
                        bucket.spans.erase(bucket.spans.begin() + std::ptrdiff_t(victim_idx));
                    }
                    RecyclePooledSpan(std::move(evicted));
                } else {
                    bucket.spans.erase(bucket.spans.begin());
                }
                g_count.spans_evicted.fetch_add(1, std::memory_order_relaxed);
            }
            if (ShadowSkipEnabled() && !VerifyMode()) {
                for (const u64 addr : span.draw_addrs) {
                    NoteRecordedDraw(addr);
                }
            }
            bucket.spans.push_back(std::move(span));
            BB_GVK_INC(ctx, spans_published);
            if (stamp_bound_mode || (RangeSkipEnabled() && !VerifyMode())) {
                NoteUnboundSpan(span_start_addr, span_dwords, span_publish_seq);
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
                   std::vector<u32>* written) noexcept {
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
    bool db_ctl_kept_pass = false;
    const bool mask_statics = StaticsMaskEnabled();
    const bool dyn_tmask = TmaskInPassActive();
    const bool dyn_topo = DynamicTopologyEnabled();
    const bool aux_stages = stream.shadow.stage_enable.hs_en || stream.shadow.stage_enable.gs_en ||
                            stream.shadow.stage_enable.es_en || stream.shadow.stage_enable.ls_en;
    const auto note_seed_words = [&](u32 first, u32 count, const u32* values) {
        if (first >= Gcn::Regs::NumRegs) {
            return;
        }
        count = std::min(count, Gcn::Regs::NumRegs - first);
        for (u32 i = 0; i < count; ++i) {
            const u32 word = first + i;
            const u32 old_val = stream.shadow.reg_array[word];
            const u32 new_val = values[i];
            if (word == 0xA000u && stream.Has(0xA000u) && DbCtlFilterEnabled() &&
                DbRenderControlKeepsPass(old_val, new_val)) {
                db_ctl_kept_pass = true;
            }
            if (old_val != new_val) {
                const RegDirtyInfo info = kRegDirtyInfoTable[word];
                u32 d = info.dirty_flags;
                if (word == 0xA08Eu && dyn_tmask) {
                    d = (d & ~(DirtyFlags::kStaticRegs | DirtyFlags::kPassTargets)) |
                        DirtyFlags::kDynamicRegs;
                } else if (word == 0xA000u && db_ctl_kept_pass) {
                    d &= ~DirtyFlags::kPassTargets;
                }
                stream.dirty_flags |= d;
                if (info.IsVsUd()) {
                    stream.dirty_vs_ud_slots |= u16(1u << info.ud_slot);
                } else if (info.IsPsUd()) {
                    stream.dirty_ps_ud_slots |= u16(1u << info.ud_slot);
                }
                if (info.InSnapshot()) {
                    seed_changed = true;
                    if (word == 0xC242u && dyn_topo) {
                        dynamic_reg_changed = true;
                        if (!IsIntraClassPrimSwitch(Gcn::PrimitiveType(old_val),
                                                    Gcn::PrimitiveType(new_val), true,
                                                    aux_stages)) {
                            static_reg_changed = true;
                        }
                        continue;
                    }
                    if (word == 0xA08Eu && dyn_tmask) {
                        dynamic_reg_changed = true;
                        const bool old_m5 =
                            std::popcount(u32(NonZeroColorTargetMask(old_val))) >= 5;
                        const bool new_m5 =
                            std::popcount(u32(NonZeroColorTargetMask(new_val))) >= 5;
                        if (old_m5 != new_m5) {
                            static_reg_changed = true;
                        }
                        continue;
                    }
                    const u32 smask = info.HasStaticMask()
                                          ? StaticSeedWordMask(
                                                word, mask_statics, StaticsExtEnabled(),
                                                g_caps.dynamic_depth_clip_negative_one_to_one,
                                                g_caps.dynamic_depth_clip_enable,
                                                g_caps.dynamic_depth_clamp_enable, dyn_tmask)
                                          : 0u;
                    if (smask != 0 && ((old_val & smask) != (new_val & smask))) {
                        static_reg_changed = true;
                    } else {
                        dynamic_reg_changed = true;
                    }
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
    case BbCp::Op::SetShReg:
        if (body_words > 1 && (packet[1] & 0xFFFF) < 0x200) {
            const u32 count = std::min(body_words - 1, 0x200u - (packet[1] & 0xFFFF));
            note_seed_words(BbCp::Bank::Sh + (packet[1] & 0xFFFF), count, packet + 2);
        }
        break;
    case BbCp::Op::SetUconfigReg:
        if (body_words >= 1) {
            note_seed_words(BbCp::Bank::Uconfig + (packet[1] & 0xFFFF), body_words - 1,
                            packet + 2);
        }
        break;
    case BbCp::Op::IndexBase:
    case BbCp::Op::IndexType:
    case BbCp::Op::IndexBufferSize:
        stream.dirty_flags |= DirtyFlags::kIndexState;
        break;
    case BbCp::Op::NumInstances:
        stream.dirty_flags |= DirtyFlags::kInstances;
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
        ++stream.pass_scale_version;
    }
    if (static_reg_changed) {
        ++stream.static_regs_version;
        ++stream.non_program_static_version;
        stream.shader_reg_override_mask |= 0x3u;
        stream.dirty_flags |= DirtyFlags::kStaticRegs;
    }
    if (dynamic_reg_changed) {
        ++stream.dynamic_version;
    }
    const u32* body = packet + 1;
    switch (op) {
    case BbCp::Op::ClearState:
        stream.clear_state_seen = true;
        stream.ib_declared_indices = 0;
        stream.MarkAllKnown();
        break;
    case BbCp::Op::SetConfigReg:
        stream.MarkKnown(BbCp::Bank::Config + (body[0] & 0xFFFF), body_words - 1, written, true,
                         dyn_tmask, db_ctl_kept_pass);
        break;
    case BbCp::Op::SetContextReg:
        stream.MarkKnown(BbCp::Bank::Context + (body[0] & 0xFFFF), body_words - 1, written, true,
                         dyn_tmask, db_ctl_kept_pass);
        break;
    case BbCp::Op::SetShReg:
        // Only the graphics SH words below 0x200 are stream state: a write reaching into the
        // compute bank (ComputeShOffset) marks just its graphics prefix.
        if (body_words > 1 && (body[0] & 0xFFFF) < 0x200) {
            const u32 count = std::min(body_words - 1, 0x200u - (body[0] & 0xFFFF));
            stream.MarkKnown(BbCp::Bank::Sh + (body[0] & 0xFFFF), count, written, true, dyn_tmask,
                             false);
        }
        break;
    case BbCp::Op::SetUconfigReg:
        stream.MarkKnown(BbCp::Bank::Uconfig + (body[0] & 0xFFFF), body_words - 1, written, true,
                         dyn_tmask, false);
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
        stream.ib_declared_indices = 0;
        stream.MarkKnown(BbCp::Reg::VgtDmaBaseHi, 2);
        break;
    case BbCp::Op::IndexBufferSize:
        if (body_words >= 1u) {
            stream.ib_declared_indices = body[0];
        }
        stream.MarkKnown(BbCp::Reg::VgtNumIndices, 1, written);
        break;
    case BbCp::Op::DrawIndex2:
        if (body_words >= 1u) {
            stream.ib_declared_indices = body[0];
        }
        stream.MarkKnown(BbCp::Reg::VgtDmaMaxSize, 1, written);
        stream.MarkKnown(BbCp::Reg::VgtDmaBase, 1);
        stream.MarkKnown(BbCp::Reg::VgtDmaBaseHi, 1);
        stream.MarkKnown(BbCp::Reg::VgtNumIndices, 1, written);
        stream.MarkKnown(BbCp::Reg::VgtDrawInitiator, 1, written);
        break;
    case BbCp::Op::DrawIndexOffset2:
        // In PM4 `DRAW_INDEX_OFFSET_2`, `body[0]` is `VGT_DMA_MAX_SIZE` (the index buffer capacity
        // in indices, distinct from `body[2]` `NUM_INDICES`), so update both upward and downward.
        if (body_words >= 1u) {
            stream.ib_declared_indices = body[0];
        }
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

void ApplyToShadow1Pass(DcbStream& stream, const u32* packet, u32 body_words, BbCp::Op op,
                        SpanDeltaTracker* open_delta, DcbStream::Preamble* preamble) noexcept {
    if (op == BbCp::Op::SetShReg && body_words > 1u &&
        BB_ENV_CACHED_BOOL("BB_SHADOW_SH_UD_FAST", true)) {
        const u32* body = packet + 1;
        const u32 sh_off = body[0] & 0xFFFFu;
        const u32 count = body_words - 1u;
        const bool is_ps_ud = (sh_off >= 0x0Cu && sh_off + count <= 0x1Cu);
        const bool is_vs_ud = (!is_ps_ud && sh_off >= 0x4Cu && sh_off + count <= 0x5Cu);
        if (is_ps_ud || is_vs_ud) {
            const u32 first_word = BbCp::Bank::Sh + sh_off;
            const u32 base_slot = is_ps_ud ? (sh_off - 0x0Cu) : (sh_off - 0x4Cu);
            u64& known_word = stream.known[first_word >> 6];
            const u64 prev_known = known_word;
            const u32 bit_shift = first_word & 63u;
            u16 dirty_mask = 0;
            for (u32 i = 0; i < count; ++i) {
                const u32 word = first_word + i;
                const u32 val = body[1u + i];
                const u32 old_val = stream.shadow.reg_array[word];
                stream.shadow.reg_array[word] = val;
                if (old_val != val || (prev_known & (u64{1} << (bit_shift + i))) == 0) {
                    dirty_mask |= u16(1u << (base_slot + i));
                }
                if (open_delta != nullptr) {
                    open_delta->RecordWrite(word, val, true);
                }
                if (preamble != nullptr) {
                    preamble->writes.emplace_back(word, val);
                }
            }
            known_word = prev_known | (((u64{1} << count) - 1ull) << bit_shift);
            if (dirty_mask != 0) {
                if (is_ps_ud) {
                    stream.dirty_flags |= DirtyFlags::kPsUd;
                    stream.dirty_ps_ud_slots |= dirty_mask;
                } else {
                    stream.dirty_flags |= DirtyFlags::kVsUd;
                    stream.dirty_vs_ud_slots |= dirty_mask;
                }
            }
            return;
        }
    }
    if (BB_ENV_CACHED_BOOL("BB_SHADOW_FAST_NON_UD", true)) {
        const u32* body = packet + 1;
        if (op == BbCp::Op::IndexBase && body_words >= 2u) {
            stream.dirty_flags |= DirtyFlags::kIndexState;
            stream.ib_declared_indices = 0;
            stream.shadow.reg_array[BbCp::Reg::VgtDmaBase] = body[0];
            stream.shadow.reg_array[BbCp::Reg::VgtDmaBaseHi] =
                (stream.shadow.reg_array[BbCp::Reg::VgtDmaBaseHi] & ~0xFFu) | (body[1] & 0xFFu);
            stream.known[BbCp::Reg::VgtDmaBase >> 6] |=
                (u64{1} << (BbCp::Reg::VgtDmaBase & 63u));
            stream.known[BbCp::Reg::VgtDmaBaseHi >> 6] |=
                (u64{1} << (BbCp::Reg::VgtDmaBaseHi & 63u));
            return;
        }
        if ((op == BbCp::Op::SetContextReg || op == BbCp::Op::SetUconfigReg ||
             op == BbCp::Op::SetConfigReg) &&
            body_words > 1u) {
            const u32 bank = op == BbCp::Op::SetConfigReg    ? BbCp::Bank::Config
                             : op == BbCp::Op::SetContextReg ? BbCp::Bank::Context
                                                             : BbCp::Bank::Uconfig;
            const u32 first = bank + (body[0] & 0xFFFFu);
            const u32 count = body_words - 1u;
            if (first + count <= Gcn::Regs::NumRegs &&
                (op != BbCp::Op::SetUconfigReg ||
                 first > BbCp::Reg::VgtDmaBaseHi || first + count <= BbCp::Reg::VgtDmaBase)) {
                bool unchanged = true;
                for (u32 i = 0; i < count; ++i) {
                    const u32 w = first + i;
                    if (stream.shadow.reg_array[w] != body[1u + i] ||
                        (stream.known[w >> 6] & (u64{1} << (w & 63u))) == 0) {
                        unchanged = false;
                        break;
                    }
                }
                if (unchanged) {
                    if (open_delta != nullptr) {
                        for (u32 i = 0; i < count; ++i) {
                            open_delta->RecordWrite(first + i, body[1u + i], true);
                        }
                    }
                    if (preamble != nullptr) {
                        for (u32 i = 0; i < count; ++i) {
                            const u32 w = first + i;
                            if (w == BbCp::Reg::CpStrmoutCntl) {
                                preamble->has_strmout_flush = false;
                            }
                            preamble->writes.emplace_back(w, body[1u + i]);
                        }
                    }
                    return;
                }
            }
        }
    }
    if (op == BbCp::Op::ClearState) {
        stream.shadow.SetDefaults();
        stream.clear_state_seen = true;
        stream.ib_declared_indices = 0;
        stream.MarkAllKnown();
        ++stream.seed_version;
        ++stream.pass_scale_version;
        ++stream.static_regs_version;
        ++stream.non_program_static_version;
        stream.shader_reg_override_mask = 0;
        ++stream.dynamic_version;
        stream.dirty_flags |= DirtyFlags::kAll;
        stream.dirty_vs_ud_slots = 0xFFFFu;
        stream.dirty_ps_ud_slots = 0xFFFFu;
        return;
    }

    const u64 old_vs = stream.shadow.vs_program.Address<u64>();
    const u64 old_ps = stream.shadow.ps_program.Address<u64>();
    const u64 old_hs = stream.shadow.hs_program.Address<u64>();
    const u64 old_gs = stream.shadow.gs_program.Address<u64>();
    const u64 old_es = stream.shadow.es_program.Address<u64>();
    const u64 old_ls = stream.shadow.ls_program.Address<u64>();
    const u32 old_stage_en = stream.shadow.stage_enable.raw;

    bool seed_changed = false;
    bool static_reg_changed = false;
    bool dynamic_reg_changed = false;
    const bool mask_statics = StaticsMaskEnabled();
    const bool statics_ext = StaticsExtEnabled();
    const bool dyn_tmask = TmaskInPassActive();
    const bool dyn_topo = DynamicTopologyEnabled();
    const bool db_filter_en = DbCtlFilterEnabled();
    const bool aux_stages = stream.shadow.stage_enable.hs_en || stream.shadow.stage_enable.gs_en ||
                            stream.shadow.stage_enable.es_en || stream.shadow.stage_enable.ls_en;
    const bool explicit_reg_op =
        (op == BbCp::Op::SetConfigReg || op == BbCp::Op::SetContextReg ||
         op == BbCp::Op::SetShReg || op == BbCp::Op::SetUconfigReg);

    bool touched_dma_base = false;
    auto apply_one = [&](u32 word, u32 new_val, bool record_delta, bool mark_known) noexcept {
        if (word >= Gcn::Regs::NumRegs) {
            return;
        }
        const u32 old_val = stream.shadow.reg_array[word];
        stream.shadow.reg_array[word] = new_val;
        if (!mark_known) {
            return;
        }
        const u64 bit_mask = u64{1} << (word % 64);
        const bool was_known = (stream.known[word / 64] & bit_mask) != 0;
        stream.known[word / 64] |= bit_mask;

        const bool db_ctl_kept_pass =
            word == 0xA000u && was_known && db_filter_en &&
            DbRenderControlKeepsPass(old_val, new_val);

        if (!was_known || old_val != new_val) {
            const RegDirtyInfo info = kRegDirtyInfoTable[word];
            u32 d = info.dirty_flags;
            if (word == 0xA08Eu && dyn_tmask) {
                d = (d & ~(DirtyFlags::kStaticRegs | DirtyFlags::kPassTargets)) |
                    DirtyFlags::kDynamicRegs;
            } else if (word == 0xA000u && db_ctl_kept_pass) {
                d &= ~DirtyFlags::kPassTargets;
            } else if (was_known && info.InSnapshot() && info.HasStaticMask()) {
                d = (d & ~DirtyFlags::kStaticRegs) | DirtyFlags::kDynamicRegs;
            }
            if (old_val != new_val && info.InSnapshot()) {
                seed_changed = true;
                if (word == 0xC242u && dyn_topo) {
                    dynamic_reg_changed = true;
                    if (!IsIntraClassPrimSwitch(Gcn::PrimitiveType(old_val),
                                                Gcn::PrimitiveType(new_val), true, aux_stages)) {
                        static_reg_changed = true;
                    }
                } else if (word == 0xA08Eu && dyn_tmask) {
                    dynamic_reg_changed = true;
                    const bool old_m5 = std::popcount(u32(NonZeroColorTargetMask(old_val))) >= 5;
                    const bool new_m5 = std::popcount(u32(NonZeroColorTargetMask(new_val))) >= 5;
                    if (old_m5 != new_m5) {
                        static_reg_changed = true;
                    }
                } else {
                    const u32 smask =
                        info.HasStaticMask()
                            ? StaticSeedWordMask(
                                  word, mask_statics, statics_ext,
                                  g_caps.dynamic_depth_clip_negative_one_to_one,
                                  g_caps.dynamic_depth_clip_enable,
                                  g_caps.dynamic_depth_clamp_enable, dyn_tmask)
                            : 0u;
                    if (smask != 0 && ((old_val & smask) != (new_val & smask))) {
                        static_reg_changed = true;
                    } else {
                        dynamic_reg_changed = true;
                    }
                }
            }
            if (!was_known && info.InSnapshot()) {
                stream.written_snapshot_words.push_back(word);
                ++stream.seed_version;
        ++stream.pass_scale_version;
                const bool is_static = info.HasStaticMask() && StaticSeedWordMask(word) != 0 &&
                                       (!dyn_tmask || word != 0xA08Eu);
                if (is_static) {
                    ++stream.static_regs_version;
                    ++stream.non_program_static_version;
                } else {
                    ++stream.dynamic_version;
                }
                if (word == 0xC242u && dyn_topo) {
                    ++stream.dynamic_version;
                }
            }
            stream.dirty_flags |= d;
            if (info.IsVsUd()) {
                stream.dirty_vs_ud_slots |= u16(1u << info.ud_slot);
            } else if (info.IsPsUd()) {
                stream.dirty_ps_ud_slots |= u16(1u << info.ud_slot);
            }
        }

        if (record_delta) {
            if (word == BbCp::Reg::VgtDmaBaseHi || word == BbCp::Reg::VgtDmaBase) {
                touched_dma_base = true;
            }
            if (open_delta != nullptr) {
                open_delta->RecordWrite(word, new_val, explicit_reg_op);
            }
            if (preamble != nullptr) {
                if (word == BbCp::Reg::CpStrmoutCntl) {
                    preamble->has_strmout_flush = false;
                }
                if (explicit_reg_op && word == BbCp::Reg::VgtDmaBaseHi) {
                    preamble->explicit_vgt_dma_base_hi = true;
                }
                preamble->writes.emplace_back(word, new_val);
            }
        }
    };

    const u32* body = packet + 1;
    switch (op) {
    case BbCp::Op::SetConfigReg:
    case BbCp::Op::SetContextReg:
    case BbCp::Op::SetUconfigReg: {
        if (body_words > 1u) {
            const u32 bank = op == BbCp::Op::SetConfigReg    ? BbCp::Bank::Config
                             : op == BbCp::Op::SetContextReg ? BbCp::Bank::Context
                                                             : BbCp::Bank::Uconfig;
            const u32 first = bank + (body[0] & 0xFFFFu);
            const u32 count = body_words - 1u;
            for (u32 i = 0; i < count; ++i) {
                apply_one(first + i, body[1u + i], true, true);
            }
        }
        break;
    }
    case BbCp::Op::SetShReg: {
        if (body_words > 1u) {
            const u32 sh_off = body[0] & 0xFFFFu;
            const u32 count = body_words - 1u;
            constexpr u32 kComputeWords = u32(sizeof(Gcn::ComputeProgram) / 4u);
            const bool in_compute = sh_off >= 0x200u && sh_off <= 0x200u + kComputeWords;
            for (u32 i = 0; i < count; ++i) {
                const u32 sh_idx = sh_off + i;
                const u32 word = BbCp::Bank::Sh + sh_idx;
                const u32 val = body[1u + i];
                if (sh_idx < 0x200u) {
                    apply_one(word, val, true, true);
                } else {
                    if (!in_compute && word < Gcn::Regs::NumRegs) {
                        stream.shadow.reg_array[word] = val;
                    }
                    if (sh_idx < 0x250u) {
                        if (open_delta != nullptr) {
                            open_delta->RecordWrite(word, val, true);
                        }
                        if (preamble != nullptr) {
                            preamble->writes.emplace_back(word, val);
                        }
                    }
                }
            }
        }
        break;
    }
    case BbCp::Op::IndexType:
        if (body_words >= 1u) {
            stream.dirty_flags |= DirtyFlags::kIndexState;
            apply_one(BbCp::Reg::VgtDmaIndexType, body[0], true, true);
        }
        break;
    case BbCp::Op::NumInstances:
        if (body_words >= 1u) {
            stream.dirty_flags |= DirtyFlags::kInstances;
            apply_one(BbCp::Reg::VgtNumInstances, body[0], true, true);
        }
        break;
    case BbCp::Op::IndexBase:
        if (body_words >= 2u) {
            stream.dirty_flags |= DirtyFlags::kIndexState;
            stream.ib_declared_indices = 0;
            const u32 new_hi =
                (stream.shadow.reg_array[BbCp::Reg::VgtDmaBaseHi] & ~0xFFu) | (body[1] & 0xFFu);
            apply_one(BbCp::Reg::VgtDmaBase, body[0], false, true);
            apply_one(BbCp::Reg::VgtDmaBaseHi, new_hi, false, true);
        }
        break;
    case BbCp::Op::IndexBufferSize:
        if (body_words >= 1u) {
            stream.dirty_flags |= DirtyFlags::kIndexState;
            stream.ib_declared_indices = body[0];
            apply_one(BbCp::Reg::VgtNumIndices, body[0], true, true);
        }
        break;
    case BbCp::Op::DrawIndex2:
        if (body_words >= 5u) {
            stream.ib_declared_indices = body[0];
            const u32 new_hi =
                (stream.shadow.reg_array[BbCp::Reg::VgtDmaBaseHi] & ~0xFFu) | (body[2] & 0xFFu);
            apply_one(BbCp::Reg::VgtDmaMaxSize, body[0], false, true);
            apply_one(BbCp::Reg::VgtDmaBase, body[1], false, true);
            apply_one(BbCp::Reg::VgtDmaBaseHi, new_hi, false, true);
            apply_one(BbCp::Reg::VgtNumIndices, body[3], false, true);
            apply_one(BbCp::Reg::VgtDrawInitiator, body[4], false, true);
        }
        break;
    case BbCp::Op::DrawIndexOffset2:
        if (body_words >= 4u) {
            stream.ib_declared_indices = body[0];
            apply_one(BbCp::Reg::VgtDmaMaxSize, body[0], false, true);
            apply_one(BbCp::Reg::VgtNumIndices, body[2], false, true);
            apply_one(BbCp::Reg::VgtDrawInitiator, body[3], false, true);
        }
        break;
    case BbCp::Op::DrawIndexAuto:
        if (body_words >= 2u) {
            apply_one(BbCp::Reg::VgtNumIndices, body[0], false, true);
            apply_one(BbCp::Reg::VgtDrawInitiator, body[1], false, true);
        }
        break;
    default:
        break;
    }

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
        ++stream.pass_scale_version;
    }
    if (static_reg_changed) {
        ++stream.static_regs_version;
        ++stream.non_program_static_version;
        stream.shader_reg_override_mask |= 0x3u;
        stream.dirty_flags |= DirtyFlags::kStaticRegs;
    }
    if (dynamic_reg_changed) {
        ++stream.dynamic_version;
    }
    if (op == BbCp::Op::SetContextReg && touched_dma_base) {
        const u64 ib_base = stream.shadow.index_base_address.Address<u64>();
        if (open_delta != nullptr) {
            open_delta->NoteIndexBase(ib_base);
        }
        if (preamble != nullptr) {
            preamble->has_index_base = true;
            preamble->index_base = ib_base;
        }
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
    return op == BbCp::Op::DrawIndex2 || op == BbCp::Op::DrawIndexOffset2 ||
           op == BbCp::Op::DrawIndexIndirect || op == BbCp::Op::DrawIndexIndirectMulti ||
           op == BbCp::Op::DrawIndexIndirectCountMulti;
}

/// Resolves the `target_scale` and `scene_size` a draw will have at execute time so spans
/// recorded ahead of `bb:GpuComm` across a scene<->UI pass boundary do not bake a stale scale.
void EffectivePassScale(GameThreadCtx& ctx, const Gcn::Regs& regs, const PassEnv& env,
                        u64 vs_hash, std::array<float, 2>& out_scale,
                        u32& out_scene_size) noexcept {
    static const bool scale_predict = !bb_env_off("BB_GAME_VK_DIRECT_SCALE_PREDICT");
    static const bool ui_scale_fix = !bb_env_off("BB_GAME_VK_DIRECT_UI_SCALE_FIX");
    static const bool depth_no_ui_scale = !bb_env_off("BB_GAME_VK_DIRECT_DEPTH_NO_UI_SCALE");
    const bool hotpath_opt = GameVkHotpathOptEnabled();
    const DcbStream& stream = ctx.streams.Active();
    const bool is_shadow_regs = (&regs == &stream.shadow);
    const bool has_ps = regs.ps_program.Address<u64>() != 0;
    const u64 cur_pass_seq = ctx.cached_pass_env_seq;
    const u64 cur_scene_seq =
        hotpath_opt ? g_scene_env_seq.load(std::memory_order_acquire) : 0ull;
    const bool can_memo =
        hotpath_opt && cur_pass_seq != 0ull && (cur_scene_seq & 1ull) == 0ull &&
        (is_shadow_regs || ctx.last_seeded_pub != nullptr);
    if (can_memo) {
        const auto& m = ctx.pass_scale_memo;
        const bool version_match =
            PassScaleMemoV2Enabled()
                ? (m.pass_scale_version == stream.pass_scale_version &&
                   (is_shadow_regs || (m.seeded_pub == ctx.last_seeded_pub &&
                                       m.seeded_static_version == ctx.last_seeded_static_version)))
                : (m.seed_version == stream.seed_version &&
                   m.dynamic_version == stream.dynamic_version &&
                   (is_shadow_regs ||
                    (m.seeded_pub == ctx.last_seeded_pub &&
                     m.seeded_static_version == ctx.last_seeded_static_version &&
                     m.seeded_dynamic_version == ctx.last_seeded_dynamic_version)));
        if (m.valid && m.pass_env_seq == cur_pass_seq && m.scene_env_seq == cur_scene_seq &&
            m.stream_serial == stream.serial && m.clear_state_seen == stream.clear_state_seen &&
            m.is_shadow_regs == is_shadow_regs && m.has_ps == has_ps && version_match &&
            m.predicted_ui_phase == ctx.predicted_ui_phase &&
            m.ui_phase_overridden_by_scene == ctx.ui_phase_overridden_by_scene &&
            (!m.could_be_ui_trigger || m.vs_hash == vs_hash)) {
            out_scale = m.scale;
            out_scene_size = m.scene_size;
            return;
        }
    }
    const bool sliced_fix = PassScaleSlicedFixEnabled();
    const bool color_disabled =
        regs.color_control.mode == Gcn::ColorControl::OperationMode::Disable;
    const u64 seeded_cb0_addr = regs.color_buffers[0] ? regs.color_buffers[0].Address() : 0;
    const bool cb0_seeded_ui =
        sliced_fix && !stream.RangeKnown(0xA318u, 1u) && !color_disabled &&
        regs.color_target_mask.GetMask(0) != 0 && env.ui_color_addr != 0 &&
        seeded_cb0_addr == env.ui_color_addr;
    const bool cb0_known =
        !sliced_fix || stream.clear_state_seen || stream.RangeKnown(0xA318u, 5u) || cb0_seeded_ui;
    const bool db_known =
        !sliced_fix || stream.clear_state_seen ||
        (stream.RangeKnown(0xA010u, 1u) && stream.RangeKnown(0xA012u, 1u) &&
         stream.RangeKnown(0xA016u, 1u));
    const u64 raw_cb0_addr = cb0_known ? seeded_cb0_addr : 0;
    const u64 cb0_addr =
        (cb0_known && !color_disabled && regs.color_target_mask.GetMask(0) != 0) ? raw_cb0_addr : 0;
    u32 active_color_count = 0;
    if (!color_disabled) {
        for (u32 i = 0; i < Gcn::NUM_COLOR_BUFFERS; ++i) {
            const bool slot_known =
                !sliced_fix || stream.clear_state_seen ||
                stream.RangeKnown(0xA318u + i * 15u, 5u) || (i == 0 && cb0_seeded_ui);
            if (regs.color_target_mask.GetMask(i) != 0 && slot_known &&
                regs.color_buffers[i] && regs.color_buffers[i].Address() != 0) {
                ++active_color_count;
            }
        }
    }
    const u64 db_addr =
        !db_known
            ? 0
            : (regs.depth_buffer.DepthValid()
                   ? regs.depth_buffer.DepthAddress()
                   : (regs.depth_buffer.StencilValid() ? regs.depth_buffer.StencilAddress() : 0));
    u32 target_w = 0;
    u32 target_h = 0;
    if (cb0_addr != 0) {
        target_w = regs.color_buffers[0].Pitch();
        target_h = regs.color_buffers[0].Height();
    } else if (db_addr != 0) {
        target_w = regs.depth_buffer.Pitch();
        target_h = regs.depth_buffer.Height();
    }
    const auto& vp = regs.viewports[0];
    const bool explicit_native_viewport =
        UiComposition::NativeViewport(vp.xscale * 2, vp.yscale * 2);
    const bool native_viewport =
        explicit_native_viewport ||
        (regs.IsClipDisabled() && !regs.viewport_control.xscale_enable &&
         !regs.viewport_control.yscale_enable);
    const bool special_pass_op =
        regs.color_control.mode == Gcn::ColorControl::OperationMode::EliminateFastClear ||
        regs.color_control.mode == Gcn::ColorControl::OperationMode::FmaskDecompress ||
        regs.color_control.mode == Gcn::ColorControl::OperationMode::Resolve ||
        regs.primitive_type == Gcn::PrimitiveType::None;

    ScenePassEnvSnapshot scene_env{};
    u64 used_scene_seq = cur_scene_seq;
    const bool have_scene_env =
        (sliced_fix || ui_scale_fix)
            ? (hotpath_opt ? ReadScenePassEnvCached(ctx, scene_env, used_scene_seq)
                           : ReadScenePassEnv(scene_env))
            : false;
    bool matches_scene_rt_addr = false;
    if (have_scene_env && cb0_addr != 0) {
        for (const u64 ca : scene_env.color_addrs) {
            if (ca != 0 && ca == cb0_addr) {
                matches_scene_rt_addr = true;
                break;
            }
        }
    }

    constexpr u32 kUiTilePadSlack = 128u;
    const bool target_size_known = target_w != 0 && target_h != 0;
    const bool target_size_ok =
        env.ui_guest_width == 0 || env.ui_guest_height == 0 || !target_size_known ||
        (target_w >= env.ui_guest_width && target_w <= env.ui_guest_width + kUiTilePadSlack &&
         target_h >= env.ui_guest_height && target_h <= env.ui_guest_height + kUiTilePadSlack);
    if (env.ui_phase_active != ctx.last_env_ui_phase) {
        ctx.last_env_ui_phase = env.ui_phase_active;
        ctx.last_ui_env_frame = env.frame;
        if (env.ui_phase_active != 0) {
            ctx.predicted_ui_phase = true;
            ctx.ui_phase_overridden_by_scene = false;
        } else {
            ctx.predicted_ui_phase = false;
            ctx.ui_phase_overridden_by_scene = false;
        }
    } else if (env.frame != ctx.last_ui_env_frame) {
        ctx.last_ui_env_frame = env.frame;
        if (env.ui_phase_active == 0) {
            ctx.predicted_ui_phase = false;
            ctx.ui_phase_overridden_by_scene = false;
        }
    }
    const bool stream_left_ui =
        active_color_count >= 2u ||
        (target_size_known && !target_size_ok && (cb0_addr != 0 || db_addr != 0)) ||
        (cb0_addr != 0 && matches_scene_rt_addr && cb0_addr != env.ui_color_addr);
    if (stream_left_ui || (!ui_scale_fix && env.scene_size != 0)) {
        ctx.predicted_ui_phase = false;
        if (env.ui_phase_active != 0) {
            ctx.ui_phase_overridden_by_scene = true;
        }
    }
    // TemporalUpscaler::OnDraw adopts any bound UI depth (PrepareUiDepth) when color == ui_color,
    // and triggers RunScaled/RunUiOnly on any render-size RGBA8 target (even double-buffered LDR).
    const bool color_matches_ui =
        cb0_addr != 0 &&
        (cb0_addr == env.ui_color_addr ||
         (env.ui_scaled_session != 0 && target_size_ok &&
          (regs.color_buffers[0].GetNumberFmt() == Gcn::NumberFormat::Unorm ||
           regs.color_buffers[0].GetNumberFmt() == Gcn::NumberFormat::Srgb)));
    const bool could_be_ui_trigger =
        env.ui_output_width != 0 && env.ui_output_height != 0 &&
        active_color_count <= 1u && color_matches_ui && target_size_ok;
    const bool is_ui_trigger_draw =
        !special_pass_op && could_be_ui_trigger && vs_hash != 0 &&
        (vs_hash == env.ui_trigger_vs || UiComposition::MovieShader(vs_hash) ||
         (env.ui_scaled_session != 0 && explicit_native_viewport));
    if (is_ui_trigger_draw) {
        ctx.predicted_ui_phase = true;
        ctx.ui_phase_overridden_by_scene = false;
        ctx.last_ui_env_frame = env.frame;
    }

    PassScaleInput in{};
    in.cb0_addr = cb0_addr;
    in.raw_cb0_addr = raw_cb0_addr;
    in.db_addr = db_addr;
    in.active_color_count = active_color_count;
    in.target_width = target_w;
    in.target_height = target_h;
    in.native_viewport = native_viewport;
    in.ui_phase_active = (env.ui_phase_active != 0) && !ctx.ui_phase_overridden_by_scene;
    in.ui_phase_predicted = ctx.predicted_ui_phase;
    in.env_ui_color_addr = env.ui_color_addr;
    in.env_ui_depth_addr = env.ui_depth_addr;
    in.env_ui_guest_width = env.ui_guest_width;
    in.env_ui_guest_height = env.ui_guest_height;
    in.env_ui_output_width = env.ui_output_width;
    in.env_ui_output_height = env.ui_output_height;
    in.env_ui_native_ui = env.ui_native_ui != 0;
    in.env_scene_size = env.scene_size;
    in.env_target_scale = {env.target_scale[0], env.target_scale[1]};
    in.env_configured_scene_size = env.configured_scene_size;
    in.env_configured_scene_scale = {env.configured_scene_scale[0], env.configured_scene_scale[1]};
    in.scale_key_enabled = ScaleKeyEnabled();
    in.scale_predict_enabled = scale_predict;
    in.ui_scale_fix_enabled = ui_scale_fix;
    in.sliced_fix_enabled = sliced_fix;
    in.depth_no_ui_scale_enabled = depth_no_ui_scale;
    if (sliced_fix) {
        in.has_ps = regs.ps_program.Address<u64>() != 0;
        in.has_color_output =
            !color_disabled && regs.color_target_mask.raw != 0 && regs.color_shader_mask.raw != 0;
        u32 inf_w = 0;
        u32 inf_h = 0;
        if (!regs.IsClipDisabled() && regs.viewport_control.xscale_enable &&
            regs.viewport_control.yscale_enable && vp.xscale != 0.0f && vp.yscale != 0.0f) {
            const float vw = vp.xscale < 0.0f ? (-vp.xscale * 2.0f) : (vp.xscale * 2.0f);
            const float vh = vp.yscale < 0.0f ? (-vp.yscale * 2.0f) : (vp.yscale * 2.0f);
            if (vw >= 1.0f && vw <= 65536.0f && vh >= 1.0f && vh <= 65536.0f) {
                inf_w = static_cast<u32>(vw + 0.5f);
                inf_h = static_cast<u32>(vh + 0.5f);
            }
        }
        if (inf_w == 0 || inf_h == 0) {
            const u32 sw = regs.screen_scissor.GetWidth();
            const u32 sh = regs.screen_scissor.GetHeight();
            if (sw > 0 && sw < 16384u && sh > 0 && sh < 16384u) {
                inf_w = sw;
                inf_h = sh;
            }
        }
        in.inferred_width = inf_w;
        in.inferred_height = inf_h;
    }
    if (have_scene_env) {
        in.scene_guest_width = scene_env.scene_guest_width;
        in.scene_guest_height = scene_env.scene_guest_height;
        if (in.env_configured_scene_size == 0) {
            if (scene_env.configured_scene_size != 0) {
                in.env_configured_scene_size = scene_env.configured_scene_size;
                in.env_configured_scene_scale = scene_env.configured_scene_scale;
            } else if (scene_env.scene_guest_width != 0 && scene_env.scene_guest_height != 0) {
                in.env_configured_scene_size = (scene_env.scene_guest_height << 16) |
                                               (scene_env.scene_guest_width & 0xFFFFu);
                in.env_configured_scene_scale = scene_env.configured_scene_scale;
            }
        }
        in.matches_scene_rt_addr = matches_scene_rt_addr;
    }
    if (sliced_fix || ui_scale_fix) {
        if (can_memo && used_scene_seq == cur_scene_seq) {
            // Only populate memo when scene_env_seq did not race mid-call.
        } else if (hotpath_opt) {
            ctx.pass_scale_memo.valid = false;
        }
    }
    const PassScaleOutput res = ResolveEffectivePassScale(in);
    out_scale = res.scale;
    out_scene_size = res.scene_size;
    if (can_memo && (!(sliced_fix || ui_scale_fix) ||
                     g_scene_env_seq.load(std::memory_order_acquire) == cur_scene_seq)) {
        auto& m = ctx.pass_scale_memo;
        m.valid = true;
        m.clear_state_seen = stream.clear_state_seen;
        m.is_shadow_regs = is_shadow_regs;
        m.has_ps = has_ps;
        m.could_be_ui_trigger = could_be_ui_trigger;
        m.predicted_ui_phase = ctx.predicted_ui_phase;
        m.ui_phase_overridden_by_scene = ctx.ui_phase_overridden_by_scene;
        m.pass_env_seq = cur_pass_seq;
        m.scene_env_seq = cur_scene_seq;
        m.stream_serial = stream.serial;
        m.seed_version = stream.seed_version;
        m.dynamic_version = stream.dynamic_version;
        m.pass_scale_version = stream.pass_scale_version;
        m.seeded_pub = is_shadow_regs ? nullptr : ctx.last_seeded_pub;
        m.seeded_static_version = is_shadow_regs ? 0ull : ctx.last_seeded_static_version;
        m.seeded_dynamic_version = is_shadow_regs ? 0ull : ctx.last_seeded_dynamic_version;
        m.vs_hash = vs_hash;
        m.scale = out_scale;
        m.scene_size = out_scene_size;
    }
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

} // namespace Detail

using namespace Detail;

RecordedSpan* AcquireHeapSpan() noexcept {
    return Detail::AcquireHeapSpanImpl();
}

void RecycleHeapSpan(RecordedSpan* span) noexcept {
    Detail::RecycleHeapSpanImpl(span);
}

void NoteSpanNegCacheReject(u64 sig) noexcept {
    Detail::NoteSpanNegCacheRejectImpl(sig);
}

void NoteSpanNegCacheSuccess(u64 sig) noexcept {
    Detail::NoteSpanNegCacheSuccessImpl(sig);
}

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
            {
                const u32 cnt = std::min<u32>(resource.dwords, 8u);
                const u32 full_mask = (cnt == 32u) ? ~0u : ((1u << cnt) - 1u);
                bool contig = cnt > 1u && (resource.table_mask & full_mask) == full_mask;
                const u32 root0 = resource.source[0];
                const u32 off0 = resource.table_offset[0];
                for (u32 w = 1; contig && w < cnt; ++w) {
                    if (resource.source[w] != root0 || resource.table_offset[w] != off0 + w * 4u) {
                        contig = false;
                    }
                }
                resource.contiguous_table = contig;
            }
            witness.ready_resources.push_back(resource);
            {
                const u32 cnt = std::min<u32>(resource.dwords, 8u);
                for (u32 w = 0; w < cnt; ++w) {
                    const u32 src = resource.source[w];
                    if ((resource.table_mask & (1u << w)) != 0u) {
                        if (src + 1u >= Gcn::NUM_USER_DATA) {
                            witness.ready_res_cacheable = false;
                            continue;
                        }
                        witness.ready_res_ud_mask |= u16(3u << src);
                        const u32 off = resource.table_offset[w];
                        const u32 end_off = off + 4u;
                        if (end_off < off) {
                            witness.ready_res_cacheable = false;
                            continue;
                        }
                        bool found = false;
                        for (u8 r = 0; r < witness.ready_res_table_root_count; ++r) {
                            if (witness.ready_res_table_roots[r] == u8(src)) {
                                witness.ready_res_table_min_off[r] =
                                    std::min(witness.ready_res_table_min_off[r], off);
                                witness.ready_res_table_end_off[r] =
                                    std::max(witness.ready_res_table_end_off[r], end_off);
                                found = true;
                                break;
                            }
                        }
                        if (!found) {
                            if (witness.ready_res_table_root_count <
                                witness.ready_res_table_roots.size()) {
                                const u8 idx = witness.ready_res_table_root_count++;
                                witness.ready_res_table_roots[idx] = u8(src);
                                witness.ready_res_table_min_off[idx] = off;
                                witness.ready_res_table_end_off[idx] = end_off;
                            } else {
                                witness.ready_res_cacheable = false;
                            }
                        }
                    } else if (src < Gcn::NUM_USER_DATA) {
                        witness.ready_res_ud_mask |= u16(1u << src);
                    } else if (src != ~0u) {
                        witness.ready_res_cacheable = false;
                    }
                }
            }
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
        {
            const u32 cnt = std::min<u32>(buffer.dwords, 8u);
            const u32 full_mask = (cnt == 32u) ? ~0u : ((1u << cnt) - 1u);
            bool contig = cnt > 1u && (buffer.table_mask & full_mask) == full_mask;
            const u32 root0 = buffer.source[0];
            const u32 off0 = buffer.table_offset[0];
            for (u32 w = 1; contig && w < cnt; ++w) {
                if (buffer.source[w] != root0 || buffer.table_offset[w] != off0 + w * 4u) {
                    contig = false;
                }
            }
            buffer.contiguous_table = contig;
        }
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
                         const Gcn::Regs& regs, vk::Pipeline bine_sourceHandle,
                         bool is_indirect, u16 indirect_vertex_sgpr,
                         u16 indirect_instance_sgpr) noexcept {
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
        const u64 lo = ud[u32(fetch_sgpr_base)];
        const u64 hi = ud[u32(fetch_sgpr_base) + 1];
        fetch_addr = (lo | (hi << 32)) & kFetchAddressMask;
    }
    const u64 static_regs_hash = HashGamePipelineStaticState(regs, prim);
    const u64 dynamic_base_hash = HashDynamicBaseState(regs);
    auto stage_ud = [](const Gcn::ShaderProgram* prog) -> std::span<const u32> {
        return prog ? std::span<const u32>{prog->user_data} : std::span<const u32>{};
    };
    const bool uses_scene_mip_bias = graphics.UsesReadySceneMipBias();
    u64 pre_witness = 0;
    bool pre_witness_ok = !(WitnessEnabled() && WitnessKeyEnabled());
    if (!pre_witness_ok) {
        const auto ps_ud = stage_ud(progs.ps_prog);
        const auto hs_ud = stage_ud(progs.hs_prog);
        const auto ds_ud = stage_ud(progs.ds_prog);
        const auto gs_ud = stage_ud(progs.gs_prog);
        const auto check = TryComputeDrawWitness(
            vs_pgm_addr, ps_pgm_addr, hs_pgm_addr, ds_pgm_addr, gs_pgm_addr, fetch_addr,
            progs.vertex_prog->user_data, ps_ud, hs_ud, ds_ud, gs_ud, nullptr, pre_witness);
        pre_witness_ok = (check == WitnessCheck::Match);
        if (pre_witness_ok) {
            pre_witness = SaltWitnessForSceneMipBias(pre_witness, uses_scene_mip_bias);
        }
    }
    // The GPU thread calls this for every draw of the pipeline. While an eligible entry already
    // describes this draw's static state and either its dynamic state or the bounded refresh
    // budget is spent, a new copy would be dropped by PublishPipeline; skip `Handle()` (which
    // may compile) and the allocation instead of freezing the first snapshot forever.
    const u64 indirect_key = PackIndirectPipelineKey(is_indirect, indirect_vertex_sgpr,
                                                     indirect_instance_sgpr);
    if (pre_witness_ok &&
        HasStableEntry(vs_pgm_addr, ps_pgm_addr, static_regs_hash, fetch_addr,
                       dynamic_base_hash, key.motion_vectors != 0, hs_pgm_addr, ds_pgm_addr,
                       gs_pgm_addr, pre_witness, indirect_key)) {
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
                             pre_witness, indirect_key);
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
    entry->is_indirect = is_indirect;
    entry->indirect_vertex_sgpr = indirect_vertex_sgpr;
    entry->indirect_instance_sgpr = indirect_instance_sgpr;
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
            entry->witness = witness_ok
                                 ? SaltWitnessForSceneMipBias(witness, entry->scene_mip_bias)
                                 : witness;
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
        const u64 lo = ud[u32(fetch_sgpr_base)];
        const u64 hi = ud[u32(fetch_sgpr_base) + 1];
        fetch_addr = (lo | (hi << 32)) & kFetchAddressMask;
    }
    const u64 static_regs_hash = HashGamePipelineStaticState(regs, prim);
    u64 witness = 0;
    if (WitnessEnabled() && WitnessKeyEnabled()) {
        auto stage_ud = [](const Gcn::ShaderProgram* prog) -> std::span<const u32> {
            return prog ? std::span<const u32>{prog->user_data} : std::span<const u32>{};
        };
        const auto ps_ud = stage_ud(progs.ps_prog);
        const auto hs_ud = stage_ud(progs.hs_prog);
        const auto ds_ud = stage_ud(progs.ds_prog);
        const auto gs_ud = stage_ud(progs.gs_prog);
        const auto check = TryComputeDrawWitness(
            progs.vertex_pgm, progs.ps_pgm, progs.hs_pgm, progs.ds_pgm, progs.gs_pgm, fetch_addr,
            progs.vertex_prog->user_data, ps_ud, hs_ud, ds_ud, gs_ud, nullptr, witness);
        if (check != WitnessCheck::Match) {
            return nullptr;
        }
        witness = SaltWitnessForSceneMipBias(witness, graphics.UsesReadySceneMipBias());
    }
    const bool has_motion = graphics.GetGraphicsKey().motion_vectors != 0;
    return FindPipeline(progs.vertex_pgm, progs.ps_pgm, static_regs_hash, fetch_addr, has_motion,
                        progs.hs_pgm, progs.ds_pgm, progs.gs_pgm, witness);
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


} // namespace Vulkan::GameVkDirect
