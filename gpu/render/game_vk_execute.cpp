// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/game_vk_execute.h"

#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <vector>

#include "cp/command_processor.h"
// Defines VK_ENABLE_BETA_EXTENSIONS before Vulkan-Hpp; the raw vulkan_core.h in
// bblayer_gpu_memory.h must see it first or Vulkan-Hpp fails on the beta enumerants.
#include "vulkan/vk_common.h"
#include "layer/bblayer_gpu_memory.h"
#include "render/bindless.h"
#include "render/game_vk_prep_arena.h"
#include "render/game_vk_recorder.h"
#include "render/pipeline.h"
#include "render/rasterizer.h"
#include "render/scheduler.h"
#include "render/shader_v2.h"
#include "render/v2_ready.h"
#include "render/v2_ready_flat.h"
#include "render/v2_ready_gpu_prep.h"
#include "render/vk_frame_capture.h"
#include "shim/bb_env.h"

namespace Vulkan::GameVkDirect {
namespace {

/// The registers a span's delta must reproduce when its packets are skipped in Verify mode.
struct VerifyState {
    const u32* end = nullptr;
    std::vector<std::pair<u32, u32>> delta{};
    bool has_index_base = false;
    u64 index_base = 0;
    bool has_index_type = false;
    u32 index_type = 0;
    bool has_num_instances = false;
    u32 num_instances = 1;
    /// The pipeline each recorded draw of the span bound, in walk order: one continuing secondary
    /// may bind several pipelines, so comparing every draw with the span's first one reports the
    /// later draws as false mismatches.
    std::vector<VerifyDraw> draws;
    u32 next_draw = 0;
    u64 span_start = 0;
    u32 span_dwords = 0;
    u32 span_draws = 0;
    bool armed = false;
};
VerifyState g_verify;

/// Verify mode's per-window cap of printed mismatch details: a loading screen or a broken run
/// must not flood the log, but every steady-state mismatch (a handful per window) is printed.
constexpr u32 kVerifyDetailPerWindow = 24;
std::atomic<u32> g_verify_detail_told{0};

u64 VerifyHashBytes(const void* data, size_t size) noexcept {
    u64 hash = 0xcbf29ce484222325ull;
    const auto* bytes = static_cast<const u8*>(data);
    for (size_t i = 0; i < size; ++i) {
        hash ^= bytes[i];
        hash *= 0x100000001b3ull;
    }
    return hash;
}

struct StageProgramHashes {
    u64 vs = 0;
    u64 ps = 0;
};

StageProgramHashes VerifyStagePrograms(const Pipeline& pipeline) noexcept {
    StageProgramHashes hashes;
    for (const Shader::Info* const stage : pipeline.GetStages()) {
        if (stage == nullptr) {
            continue;
        }
        if (stage->sw_stage == Shader::SwStage::Vertex) {
            hashes.vs = stage->pgm_hash;
        } else if (stage->sw_stage == Shader::SwStage::Fragment) {
            hashes.ps = stage->pgm_hash;
        }
    }
    return hashes;
}

/// The first fixed-function field that differs, for the mismatch line. "same-key" means the two
/// pipelines bake identical state and differ only in their module objects (a twin or a rebuild).
const char* VerifyKeyDifference(const GraphicsPipelineKey& recorded,
                                const GraphicsPipelineKey& live) noexcept {
    if (recorded.stage_hashes != live.stage_hashes) {
        return "stages";
    }
    if (recorded.mrt_mask != live.mrt_mask) {
        return "mrt_mask";
    }
    if (recorded.num_color_attachments != live.num_color_attachments) {
        return "color_attachments";
    }
    if (recorded.color_samples != live.color_samples) {
        return "color_samples";
    }
    if (recorded.num_samples != live.num_samples) {
        return "num_samples";
    }
    if (recorded.depth_samples != live.depth_samples) {
        return "depth_samples";
    }
    if (VerifyHashBytes(recorded.color_buffers.data(), sizeof(recorded.color_buffers)) !=
        VerifyHashBytes(live.color_buffers.data(), sizeof(live.color_buffers))) {
        return "color_formats";
    }
    if (recorded.blend_controls != live.blend_controls) {
        return "blend";
    }
    if (recorded.write_masks != live.write_masks) {
        return "write_masks";
    }
    if (recorded.cb_shader_mask.raw != live.cb_shader_mask.raw) {
        return "shader_mask";
    }
    if (recorded.logic_op != live.logic_op) {
        return "logic_op";
    }
    if (recorded.z_format != live.z_format || recorded.stencil_format != live.stencil_format) {
        return "depth_format";
    }
    if (recorded.depth_clamp_enable != live.depth_clamp_enable) {
        return "depth_clamp";
    }
    if (recorded.prim_type != live.prim_type) {
        return "prim_type";
    }
    if (recorded.polygon_mode != live.polygon_mode) {
        return "polygon_mode";
    }
    if (recorded.clip_space != live.clip_space) {
        return "clip_space";
    }
    if (recorded.provoking_vtx_last != live.provoking_vtx_last) {
        return "provoking";
    }
    if (recorded.depth_clip_enable != live.depth_clip_enable) {
        return "depth_clip";
    }
    if (recorded.motion_vectors != live.motion_vectors) {
        return "motion_vectors";
    }
    if (recorded.v2_stages != live.v2_stages) {
        return "v2_stages";
    }
    if (recorded.patch_control_points != live.patch_control_points) {
        return "patch_points";
    }
    return "same-key";
}

void VerifyPrintMismatch(const VerifyDraw& recorded, const GraphicsPipeline& live) noexcept {
    const GraphicsPipelineKey* const rec_key =
        recorded.entry != nullptr && recorded.entry->pipeline != nullptr
            ? &recorded.entry->pipeline->GetGraphicsKey()
            : nullptr;
    const GraphicsPipelineKey& live_key = live.GetGraphicsKey();
    const StageProgramHashes rec_stages =
        recorded.entry != nullptr && recorded.entry->pipeline != nullptr
            ? VerifyStagePrograms(*recorded.entry->pipeline)
            : StageProgramHashes{};
    const StageProgramHashes live_stages = VerifyStagePrograms(live);
    const char* const differs =
        rec_key != nullptr ? VerifyKeyDifference(*rec_key, live_key) : "no-recorded-pipeline";
    std::printf(
        "Game VK direct verify: span %#llx+%u (%u draws), draw %u: pipeline differs in %s; "
        "recorded %p plan %u vs %#llx ps %#llx (guest %#llx/%#llx) mrt %#x ca %u ns %u "
        "cs %08x blend %016llx stages %llx/%llx/%llx v2 %#x; live %p vs %#llx ps %#llx "
        "mrt %#x ca %u ns %u cs %08x blend %016llx stages %llx/%llx/%llx v2 %#x; "
        "ready img %u smp %u keys %#llx\n",
        (unsigned long long)g_verify.span_start, g_verify.span_dwords, g_verify.span_draws,
        g_verify.next_draw - 1,
        differs,
        recorded.entry != nullptr
            ? reinterpret_cast<void*>(static_cast<VkPipeline>(recorded.handle))
            : nullptr,
        recorded.entry != nullptr ? recorded.entry->plan_id : 0u,
        (unsigned long long)rec_stages.vs, (unsigned long long)rec_stages.ps,
        (unsigned long long)(recorded.entry != nullptr ? recorded.entry->vs_pgm_addr : 0),
        (unsigned long long)(recorded.entry != nullptr ? recorded.entry->ps_pgm_addr : 0),
        rec_key != nullptr ? rec_key->mrt_mask : 0u,
        rec_key != nullptr ? rec_key->num_color_attachments : 0u,
        rec_key != nullptr ? rec_key->num_samples : 0u,
        rec_key != nullptr ? rec_key->color_samples[0] : 0u,
        (unsigned long long)(rec_key != nullptr
                                 ? VerifyHashBytes(rec_key->blend_controls.data(),
                                                   sizeof(rec_key->blend_controls))
                                 : 0),
        rec_key != nullptr ? (unsigned long long)rec_key->stage_hashes[0] : 0ull,
        rec_key != nullptr ? (unsigned long long)rec_key->stage_hashes[1] : 0ull,
        rec_key != nullptr ? (unsigned long long)rec_key->stage_hashes[2] : 0ull,
        rec_key != nullptr ? rec_key->v2_stages : 0u,
        reinterpret_cast<void*>(static_cast<VkPipeline>(live.Handle())),
        (unsigned long long)live_stages.vs, (unsigned long long)live_stages.ps,
        live_key.mrt_mask, live_key.num_color_attachments, live_key.num_samples,
        live_key.color_samples[0],
        (unsigned long long)VerifyHashBytes(live_key.blend_controls.data(),
                                            sizeof(live_key.blend_controls)),
        (unsigned long long)live_key.stage_hashes[0],
        (unsigned long long)live_key.stage_hashes[1],
        (unsigned long long)live_key.stage_hashes[2], live_key.v2_stages,
        recorded.images, recorded.samplers, (unsigned long long)recorded.res_key_hash);
}
} // namespace

void VerifyArm(const RecordedSpan& span, const u32* end) noexcept {
    g_verify.end = end;
    g_verify.delta = span.final_regs_delta;
    g_verify.has_index_base = span.has_index_base;
    g_verify.index_base = span.final_index_base;
    g_verify.has_index_type = span.has_index_type;
    g_verify.index_type = span.final_index_type;
    g_verify.has_num_instances = span.has_num_instances;
    g_verify.num_instances = span.final_num_instances;
    // Only reallocates when the span carries more draws than the previous one: verify runs are
    // diagnostic and one span's list is reused across spans.
    g_verify.draws.assign(span.draw_pipelines.begin(), span.draw_pipelines.end());
    g_verify.next_draw = 0;
    g_verify.span_start = span.start_addr;
    g_verify.span_dwords = span.dwords;
    g_verify.span_draws = span.draws;
    g_verify.armed = true;
}

void ResetVerifyWindow() noexcept {
    g_verify_detail_told.store(0, std::memory_order_relaxed);
}

void VerifyPipeline(const GraphicsPipeline& pipeline, u32 first_vertex, u32 first_instance,
                    u32 index_offset) noexcept {
    if (!g_verify.armed) {
        return;
    }
    const bool recorded = g_verify.next_draw < g_verify.draws.size();
    const VerifyDraw* const expected = recorded ? &g_verify.draws[g_verify.next_draw] : nullptr;
    const u32 draw = g_verify.next_draw++;
    const bool handle_mismatch = expected == nullptr || pipeline.Handle() != expected->handle;
    const bool offsets_mismatch =
        expected != nullptr && (expected->first_vertex != first_vertex ||
                                expected->first_instance != first_instance ||
                                expected->index_offset != index_offset);
    const bool mismatch = handle_mismatch || offsets_mismatch;
    NoteVerifyPipeline(mismatch);
    if (!mismatch) {
        return;
    }
    if (g_verify_detail_told.fetch_add(1, std::memory_order_relaxed) >= kVerifyDetailPerWindow) {
        return;
    }
    if (expected == nullptr) {
        std::printf("Game VK direct verify: span %#llx+%u (%u draws), draw %u: the walk drew more "
                    "pipelines than the span recorded (live %p)\n",
                    (unsigned long long)g_verify.span_start, g_verify.span_dwords,
                    g_verify.span_draws, draw,
                    reinterpret_cast<void*>(static_cast<VkPipeline>(pipeline.Handle())));
        return;
    }
    if (!handle_mismatch) {
        std::printf("Game VK direct verify: span %#llx+%u (%u draws), draw %u: the walk's base "
                    "offsets differ (recorded %u/%u/%u, live %u/%u/%u)\n",
                    (unsigned long long)g_verify.span_start, g_verify.span_dwords,
                    g_verify.span_draws, draw, expected->first_vertex, expected->first_instance,
                    expected->index_offset, first_vertex, first_instance, index_offset);
        return;
    }
    VerifyPrintMismatch(*expected, pipeline);
}

bool VerifyArmed() noexcept {
    return g_verify.armed;
}

void VerifyCheck(const u32* at, const Gcn::Regs& regs) noexcept {
    if (!g_verify.armed || at != g_verify.end) {
        return;
    }
    // The first differing field names the bug: a delta word, or one of the index registers the
    // walk also carries outside the register file.
    const char* what = nullptr;
    u32 word = 0;
    u64 expected = 0;
    u64 live = 0;
    for (const auto& [delta_word, value] : g_verify.delta) {
        if (delta_word < Gcn::Regs::NumRegs && regs.reg_array[delta_word] != value) {
            what = "word";
            word = delta_word;
            expected = value;
            live = regs.reg_array[delta_word];
            break;
        }
    }
    if (what == nullptr && g_verify.has_index_base &&
        regs.index_base_address.Address<u64>() != g_verify.index_base) {
        what = "index_base";
        expected = g_verify.index_base;
        live = regs.index_base_address.Address<u64>();
    }
    if (what == nullptr && g_verify.has_index_type &&
        u32(regs.index_buffer_type.index_type) != g_verify.index_type) {
        what = "index_type";
        expected = g_verify.index_type;
        live = u32(regs.index_buffer_type.index_type);
    }
    if (what == nullptr && g_verify.has_num_instances &&
        regs.num_instances.NumInstances() != g_verify.num_instances) {
        what = "num_instances";
        expected = g_verify.num_instances;
        live = regs.num_instances.NumInstances();
    }
    const bool mismatch = what != nullptr;
    NoteVerify(mismatch);
    if (mismatch) {
        static const bool report = bb_env_on("BB_GAME_VK_DIRECT_REPORT");
        static std::atomic<u32> told{0};
        if (report && told.fetch_add(1, std::memory_order_relaxed) < 8) {
            if (std::strcmp(what, "word") == 0) {
                std::printf("Game VK direct verify: the skipped span's registers differ from the "
                            "executed walk: word %#x expected %#x live %#x\n",
                            word, u32(expected), u32(live));
            } else {
                std::printf("Game VK direct verify: the skipped span's registers differ from the "
                            "executed walk: %s expected %#llx live %#llx\n",
                            what, (unsigned long long)expected, (unsigned long long)live);
            }
        }
    }
    // The ordinary walk skipped a draw the recorder published (e.g. an empty draw the old path
    // never reaches): report it apart from a mismatch so the pipeline denominator stays exact.
    if (g_verify.next_draw < g_verify.draws.size()) {
        NoteVerifyPipelineMissing(u32(g_verify.draws.size() - g_verify.next_draw));
    }
    g_verify.armed = false;
    g_verify.next_draw = 0;
    g_verify.draws.clear();
    g_verify.delta.clear();
    g_verify.end = nullptr;
}

bool TryReprepOmittedSpan(RecordedSpan& span, VideoCore::BufferCache& buffer_cache, u64 live_inv,
                          u64 live_snap) noexcept {
    static const bool omitted_reprep = !bb_env_off("BB_GAME_VK_DIRECT_OMITTED_REPREP");
    if (!omitted_reprep || VerifyMode() || !PrepArenaAvailable() || !span.inputs_omitted ||
        !span.ce_draws.empty() || span.ready_reads.empty() || span.slot_chunks.empty() ||
        live_inv != span.host_inv_epoch ||
        V2Ready::ImageRebindGeneration() != span.host_rebind_gen) {
        return false;
    }
    u32 total_slots = 0;
    for (const SlotChunk& chunk : span.slot_chunks) {
        total_slots += chunk.count;
    }
    if (total_slots != span.ready_reads.size()) {
        return false;
    }
    for (const ReadyDrawReads& read : span.ready_reads) {
        if (read.pipeline == nullptr || read.pipeline->IsMultiStageReady()) {
            return false;
        }
    }
    const bool typed_hw = ShaderV2::ReadyTypedHwWanted();
    const bool nested_srt = ShaderV2::ReadyNestedSrtWanted();
    const u32 ext_offset = nested_srt ? Shader::AbiV2::ReadyGpuRowExtOffset(false) : 0u;
    u32 draw_idx = 0;
    for (const SlotChunk& chunk : span.slot_chunks) {
        for (u32 i = 0; i < chunk.count; ++i) {
            const u32 slot = chunk.first_slot + i;
            Shader::AbiV2::ReadyGpuDrawRow* const dst_row = RowPtr(slot);
            if (dst_row == nullptr) {
                return false;
            }
            std::span<Shader::AbiV2::ReadyFlatPullAttr> pull;
            if (typed_hw) {
                dst_row->pull.fill({});
                pull = dst_row->pull;
            }
            Shader::AbiV2::ReadyFlatExtArgs* const ext =
                nested_srt ? reinterpret_cast<Shader::AbiV2::ReadyFlatExtArgs*>(
                                 reinterpret_cast<u8*>(dst_row) + ext_offset)
                           : nullptr;
            if (ext != nullptr) {
                std::memset(ext, 0, sizeof(*ext));
            }
            const ReadyDrawReads& read = span.ready_reads[draw_idx++];
            (void)V2Ready::BuildFlatRow(buffer_cache, *read.pipeline, read.vs_ud, read.ps_ud,
                                        dst_row->flat, pull, false, ext);
        }
        MarkChunkHostPrepped(chunk.first_slot, span.table_epoch, live_inv, span.set2, live_snap);
    }
    span.host_resolve_snapshot = live_snap;
    return true;
}

bool TryExecuteSpan(Rasterizer& rasterizer, BbCp::CommandProcessor& cp, Gcn::Regs& regs,
                    RecordedSpan& span) noexcept {
    const DirectProfScope bine_prof{DirectProf::TryExecuteSpan};
    (void)cp;
    const u64 span_neg_sig = span.negcache_sig;
    const auto reject = [&span, &rasterizer, span_neg_sig](ExecuteReject reason,
                                                           ZeroAbInlineReason mem_reason =
                                                               ZeroAbInlineReason::ExecOther) {
        // This span's fallback runs inline: a pending batch of earlier same-pass spans must
        // execute before it, in recording order.
        rasterizer.FlushPendingGameVkSpans();
        NoteExecuteReject(reason);
        if (reason == ExecuteReject::HashStatic || reason == ExecuteReject::HashDynamic ||
            reason == ExecuteReject::Formats || reason == ExecuteReject::Other) {
            NoteSpanNegCacheReject(span_neg_sig);
        }
        if (ReportEnabled()) {
            NoteZeroAbSpanFate(span.draw_addrs,
                               reason == ExecuteReject::Mem ? mem_reason
                                                            : ZeroAbInlineReason::ExecOther);
        }
        ReleaseUnusedSpan(span);
        return false;
    };
    if (FrameCapture::Active() || !span.secondary_cmdbuf || span.published == nullptr ||
        span.published->pipeline == nullptr) {
        return reject(ExecuteReject::Other);
    }
    static const bool gpucomm_span_fast = !bb_env_off("BB_GPUCOMM_SPAN_FAST");
    struct PreambleGuard {
        BbCp::CommandProcessor& cp;
        Gcn::Regs& regs;
        std::array<std::pair<u32, u32>, 64> stack_undo{};
        u32 stack_count = 0;
        std::vector<std::pair<u32, u32>> heap_undo{};
        u64 saved_reg_gen = 0;
        bool any_mutated = false;
        bool track_reg_gen = false;
        bool committed = false;

        PreambleGuard(BbCp::CommandProcessor& c, Gcn::Regs& r,
                      const std::vector<std::pair<u32, u32>>& delta, bool track_gen)
            : cp{c}, regs{r}, saved_reg_gen{c.reg_gen}, track_reg_gen{track_gen} {
            for (const auto& [word, value] : delta) {
                if (word >= Gcn::Regs::NumRegs) {
                    continue;
                }
                const u32 prev = regs.reg_array[word];
                if (track_reg_gen && prev == value) {
                    continue;
                }
                if (stack_count < stack_undo.size()) {
                    stack_undo[stack_count++] = {word, prev};
                } else {
                    heap_undo.emplace_back(word, prev);
                }
                regs.reg_array[word] = value;
                any_mutated = true;
            }
            if (track_reg_gen && any_mutated) {
                ++cp.reg_gen;
            }
        }
        ~PreambleGuard() {
            if (committed) {
                return;
            }
            for (auto it = heap_undo.rbegin(); it != heap_undo.rend(); ++it) {
                regs.reg_array[it->first] = it->second;
            }
            while (stack_count > 0) {
                const auto [word, prev] = stack_undo[--stack_count];
                regs.reg_array[word] = prev;
            }
            if (track_reg_gen && any_mutated) {
                cp.reg_gen = saved_reg_gen;
            }
        }
    } preamble_guard{cp, regs, span.preamble_regs_delta, gpucomm_span_fast};
    // The inherited pass state (target addresses, extents, depth views) is NOT checked here: the
    // primary binds the live views of this frame's targets, the same pipeline is used with
    // double-buffered targets and shadow cascades, and the secondary's inheritance is verified
    // against the live instance in ExecuteGameVkSpan instead.
    u64 live_static = 0;
    u64 live_dynamic = 0;
    const bool allow_hash_memo =
        gpucomm_span_fast ? true : (span.preamble_regs_delta.empty() && bb_cpu_deck_opt());
    if (allow_hash_memo &&
        rasterizer.TryReusePendingGameVkHashes(cp.reg_gen, u32(regs.primitive_type), live_static,
                                               live_dynamic)) {
        // Reused cached static & dynamic base hashes while cp.reg_gen is unchanged.
    } else {
        live_static = HashGamePipelineStaticState(regs, u32(regs.primitive_type));
        live_dynamic = HashDynamicBaseState(regs);
        if (allow_hash_memo) {
            rasterizer.NotePendingGameVkHashes(cp.reg_gen, u32(regs.primitive_type), live_static,
                                               live_dynamic);
        }
    }
    if (live_static != span.expected_static_hash) {
        ReportExecuteHashDiff("static", span, regs, span.expected_static_hash, live_static);
        return reject(ExecuteReject::HashStatic);
    }
    if (live_dynamic != span.expected_dynamic_base_hash) {
        ReportExecuteHashDiff("dynamic", span, regs, span.expected_dynamic_base_hash, live_dynamic);
        NoteDynamicMismatch(*span.published, regs, live_dynamic, span.draws);
        return reject(ExecuteReject::HashDynamic);
    }
    const BbLayer::GpuMemory& memory = BbLayer::GpuMemory::Get();
    // Only a span with in-place bindings (index or hardware vertex buffers) binds guest memory
    // resolved at recording time. A source change (SourceVersion) elsewhere in the frame must not
    // reject non-in-place spans; a span without in-place bindings reads every buffer through the
    // GPU's own page tables and has no such snapshot to protect.
    if (span.has_in_place) {
        if (memory.SourceVersion() != span.gpu_write_seq) {
            const bool is_vb = !span.hw_vb_pubs.empty();
            if (ReportEnabled()) {
                NoteZeroAbExecMemDetail(is_vb ? ZeroAbExecMemDetail::SrcVb
                                              : ZeroAbExecMemDetail::SrcIb,
                                        span.draws);
            }
            ReportExecuteReject(ExecuteReject::Mem, span, span.gpu_write_seq,
                                memory.SourceVersion(), "source_version");
            return reject(ExecuteReject::Mem,
                          is_vb ? ZeroAbInlineReason::ExecMemVb : ZeroAbInlineReason::ExecMemIb);
        }
    }
    static const bool safe_promote = !bb_env_off("BB_DGPU_SAFE_PROMOTE");
    if (safe_promote && rasterizer.GetBufferCache().LayerHasPendingTrapsForD1()) {
        rasterizer.GetBufferCache().LayerProcessTrapsForD1();
    }
    if ((span.has_mirror_ib || span.has_mirror_vb || span.has_mirror_indirect) &&
        memory.ValidVersion() != span.expected_valid_version) {
        static const bool mirror_range_check =
            !bb_env_off("BB_GAME_VK_DIRECT_MIRROR_RANGE_CHECK");
        bool mirrors_still_valid = false;
        if (mirror_range_check && !span.mirror_refs.empty()) {
            Scheduler& sched = rasterizer.GetScheduler();
            mirrors_still_valid = true;
            for (const RecordedSpan::SpanMirrorRef& ref : span.mirror_refs) {
                BbLayer::MemorySource mirror{};
                u64 cur_ver = 0;
                if (!memory.ResolveValidMirror(ref.va, ref.size, mirror, cur_ver) ||
                    (!ref.allow_unsettled && mirror.ready_tick != 0 &&
                     !sched.IsFree(mirror.ready_tick)) ||
                    vk::Buffer(mirror.buffer) != ref.buffer ||
                    vk::DeviceSize(ref.va - mirror.base) != ref.offset) {
                    mirrors_still_valid = false;
                    break;
                }
            }
        }
        if (!mirrors_still_valid) {
            const bool is_vb = span.has_mirror_vb;
            if (ReportEnabled()) {
                NoteZeroAbExecMemDetail(
                    is_vb ? ZeroAbExecMemDetail::SrcVb : ZeroAbExecMemDetail::SrcIb, span.draws);
            }
            ReportExecuteReject(ExecuteReject::Mem, span, span.expected_valid_version,
                                memory.ValidVersion(), "mirror_valid_version");
            return reject(ExecuteReject::Mem,
                          is_vb ? ZeroAbInlineReason::ExecMemVb : ZeroAbInlineReason::ExecMemIb);
        }
    }

    Scheduler& scheduler = rasterizer.GetScheduler();
    if (!rasterizer.HasPendingGameVkSpans()) {
        // A pending same-pass run means nothing inline has been recorded since its first span:
        // the draw pipe and the ordered operations are already drained.
        rasterizer.FlushPostThread();
        rasterizer.DrainDrawPipe();
        scheduler.PopPendingOperations();
    }
    // An in-place index or vertex buffer read reads guest RAM: a GPU write into those blocks may
    // live only in a VRAM mirror, so it must fall back inline before the span's commands run.
    if (span.has_in_place) {
        VideoCore::BufferCache& buffer_cache = rasterizer.GetBufferCache();
        if (GpuVbIbEnabled()) {
            for (const SpanByteRange& range : span.exact_vb_ranges) {
                if (range.end <= range.begin) {
                    continue;
                }
                const u64 size = range.end - range.begin;
                const bool vb_gpu_modified =
                    span.has_vb_barrier
                        ? buffer_cache.HasMirrorGpuModifiedInRange(range.begin, size)
                        : buffer_cache.HasGpuWrittenInRange(range.begin, size);
                if (vb_gpu_modified) {
                    NoteGpuWrittenVbRange(range.begin, range.end);
                    if (HwVfetchTwinEnabled()) {
                        const u32 block_shift = memory.BlockShift();
                        const u64 first_block = range.begin >> block_shift;
                        const u64 end_block = ((range.end - 1) >> block_shift) + 1;
                        for (const RecordedSpan::SpanHwVbPub& item : span.hw_vb_pubs) {
                            if (item.first_block < end_block && first_block < item.end_block &&
                                item.pub != nullptr) {
                                item.pub->gpu_vb_rejected.store(true, std::memory_order_release);
                            }
                        }
                    }
                    if (ReportEnabled()) {
                        NoteZeroAbExecMemDetail(ZeroAbExecMemDetail::TrueVb, span.draws);
                    }
                    ReportExecuteReject(ExecuteReject::Mem, span, range.begin, size,
                                        "in_place_gpu_modified_vb");
                    return reject(ExecuteReject::Mem, ZeroAbInlineReason::ExecMemVb);
                }
            }
            for (const SpanByteRange& range : span.exact_ib_ranges) {
                if (range.end <= range.begin) {
                    continue;
                }
                const u64 size = range.end - range.begin;
                const bool vb_gpu_modified =
                    span.has_vb_barrier
                        ? buffer_cache.HasMirrorGpuModifiedInRange(range.begin, size)
                        : buffer_cache.HasGpuWrittenInRange(range.begin, size);
                if (vb_gpu_modified) {
                    NoteGpuWrittenIbRange(range.begin, range.end);
                    if (ReportEnabled()) {
                        NoteZeroAbExecMemDetail(ZeroAbExecMemDetail::TrueIb, span.draws);
                    }
                    ReportExecuteReject(ExecuteReject::Mem, span, range.begin, size,
                                        "in_place_gpu_modified_ib");
                    return reject(ExecuteReject::Mem, ZeroAbInlineReason::ExecMemIb);
                }
            }
        } else {
            const u32 block_shift = memory.BlockShift();
            for (const SpanIndexBlockRange& range : span.in_place_ranges) {
                if (range.end_block <= range.first_block) {
                    continue;
                }
                const u64 addr = range.first_block << block_shift;
                const u64 size = SpanIndexRangeBytes(range, block_shift);
                if (size == 0) {
                    continue;
                }
                if (buffer_cache.HasGpuWrittenInRange(addr, size)) {
                    bool vb_overlap = false;
                    for (const RecordedSpan::SpanHwVbPub& item : span.hw_vb_pubs) {
                        if (item.first_block < range.end_block && range.first_block < item.end_block) {
                            vb_overlap = true;
                            if (GameVkDirect::HwVfetchTwinEnabled() && item.pub != nullptr) {
                                item.pub->gpu_vb_rejected.store(true, std::memory_order_release);
                            }
                        }
                    }
                    if (ReportEnabled()) {
                        bool exact_vb = false;
                        bool exact_ib = false;
                        for (const SpanByteRange& er : span.exact_vb_ranges) {
                            if (er.end > er.begin &&
                                buffer_cache.HasGpuWrittenInRange(er.begin, er.end - er.begin)) {
                                exact_vb = true;
                                break;
                            }
                        }
                        if (!exact_vb) {
                            for (const SpanByteRange& er : span.exact_ib_ranges) {
                                if (er.end > er.begin &&
                                    buffer_cache.HasGpuWrittenInRange(er.begin, er.end - er.begin)) {
                                    exact_ib = true;
                                    break;
                                }
                            }
                        }
                        NoteZeroAbExecMemDetail(exact_vb   ? ZeroAbExecMemDetail::TrueVb
                                                : exact_ib ? ZeroAbExecMemDetail::TrueIb
                                                           : ZeroAbExecMemDetail::FalseCollision,
                                                span.draws);
                    }
                    ReportExecuteReject(ExecuteReject::Mem, span, addr, size,
                                        "in_place_gpu_modified");
                    return reject(ExecuteReject::Mem,
                                  vb_overlap ? ZeroAbInlineReason::ExecMemVb
                                             : ZeroAbInlineReason::ExecMemIb);
                }
            }
        }
    }
    if (!span.occlusion_events.empty() || !span.occlusion_query_slots.empty()) {
        if (!Rasterizer::OcclusionTranslated() ||
            (rasterizer.IsOcclusionQueryOpen() && !span.occlusion_covers_all_draws)) {
            ReportExecuteReject(ExecuteReject::Other, span, 0, 0, "span_inline_occlusion");
            return reject(ExecuteReject::Other);
        }
    } else if (scheduler.HasCarriedScope() &&
               (span.primary_stream != nullptr || !span.inherited_queries)) {
        ReportExecuteReject(ExecuteReject::Other, span, 0, 0, "carried_scope");
        return reject(ExecuteReject::Other);
    }
    // A fast epoch pre-check only: ExecuteGameVkSpan resolves the live targets, runs
    // V2Ready::PreparePass while this span's targets are still marked written, and re-checks the
    // epoch right before the secondary's commands. Doing the prepare here would need an open
    // pass to be ended before the live targets are known. The invalidation epoch is not part of
    // the key: a bump only stales previously computed rows, and PreDispatchReadyChunks re-runs
    // the stale chunks with the live epoch; the secondary embeds only the epoch-independent
    // row id, the descriptor sets and the pass constants.
    const vk::DescriptorSet set1 = Bindless::Available() ? Bindless::Set() : vk::DescriptorSet{};
    if (!V2Ready::Available() || span.table_epoch != V2Ready::PublishedEpoch() ||
        span.table_masks != V2Ready::PublishedTableMasks() || !set1 || !span.set1 ||
        span.set1 != set1 || span.set2 != V2Ready::Set()) {
        const char* why = !V2Ready::Available()                                ? "!avail"
                          : span.table_epoch != V2Ready::PublishedEpoch()      ? "table_epoch"
                          : span.table_masks != V2Ready::PublishedTableMasks() ? "table_masks"
                          : (!set1 || !span.set1)                              ? "!set1"
                          : span.set1 != set1                                  ? "set1_diff"
                                                                               : "set2_diff";
        char detail[64];
        std::snprintf(detail, sizeof(detail), "precheck_epoch %s", why);
        ReportExecuteReject(ExecuteReject::Epoch, span, span.table_epoch,
                            V2Ready::PublishedEpoch(), detail);
        return reject(ExecuteReject::Epoch);
    }
    if (span.inputs_omitted) {
        const u64 live_inv = V2Ready::InvalidationEpoch();
        const u64 live_snap = V2Ready::ResolveSnapshot(rasterizer.GetBufferCache());
        if (V2Ready::NeedsEpochSync() || V2Ready::CurrentEpoch() != span.table_epoch ||
            live_inv != span.host_inv_epoch ||
            (live_snap != span.host_resolve_snapshot &&
             !TryReprepOmittedSpan(span, rasterizer.GetBufferCache(), live_inv, live_snap))) {
            ReportExecuteReject(ExecuteReject::Epoch, span, span.host_inv_epoch, live_inv,
                                "inputs_omitted_reprep");
            return reject(ExecuteReject::Epoch);
        }
    }
    const bool had_ind_args = span.has_indirect_args;
    const u64 final_ind_args = span.final_indirect_args;
    if (rasterizer.ExecuteGameVkSpan(span)) {
        NoteSpanNegCacheSuccess(span_neg_sig);
        if (had_ind_args) {
            cp.SetIndirectArgsAddr(final_ind_args);
        }
        preamble_guard.committed = true;
        return true;
    }
    NoteSpanNegCacheReject(span_neg_sig);
    rasterizer.FlushPendingGameVkSpans();
    ReleaseUnusedSpan(span);
    return false;
}

} // namespace Vulkan::GameVkDirect
