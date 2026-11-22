// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/game_vk_execute.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <vector>

#include "cp/command_processor.h"
// Defines VK_ENABLE_BETA_EXTENSIONS before Vulkan-Hpp; the raw vulkan_core.h in
// bblayer_gpu_memory.h must see it first or Vulkan-Hpp fails on the beta enumerants.
#include "vulkan/vk_common.h"
#include "layer/bblayer_gpu_memory.h"
#include "render/bindless.h"
#include "render/game_vk_recorder.h"
#include "render/pipeline.h"
#include "render/rasterizer.h"
#include "render/scheduler.h"
#include "render/v2_ready.h"
#include "render/v2_ready_gpu_prep.h"
#include "render/vk_frame_capture.h"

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
    std::vector<vk::Pipeline> draw_pipelines;
    u32 next_draw = 0;
    bool armed = false;
};
VerifyState g_verify;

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
    g_verify.draw_pipelines.assign(span.draw_pipelines.begin(), span.draw_pipelines.end());
    g_verify.next_draw = 0;
    g_verify.armed = true;
}

void VerifyPipeline(const Pipeline& pipeline) noexcept {
    if (!g_verify.armed) {
        return;
    }
    const bool recorded = g_verify.next_draw < g_verify.draw_pipelines.size();
    const vk::Pipeline expected =
        recorded ? g_verify.draw_pipelines[g_verify.next_draw] : vk::Pipeline{};
    const u32 draw = g_verify.next_draw++;
    const bool mismatch = !recorded || pipeline.Handle() != expected;
    NoteVerifyPipeline(mismatch);
    if (!mismatch) {
        return;
    }
    static const bool report = bb_env_on("BB_GAME_VK_DIRECT_REPORT");
    static std::atomic<u32> told{0};
    if (report && told.fetch_add(1, std::memory_order_relaxed) < 8) {
        if (!recorded) {
            std::printf("Game VK direct verify: the walk drew more pipelines than the span "
                        "recorded (draw %u, live %p)\n",
                        draw,
                        reinterpret_cast<void*>(static_cast<VkPipeline>(pipeline.Handle())));
        } else {
            std::printf("Game VK direct verify: draw %u selected another pipeline than the "
                        "recorded entry named (expected %p live %p)\n",
                        draw, reinterpret_cast<void*>(static_cast<VkPipeline>(expected)),
                        reinterpret_cast<void*>(static_cast<VkPipeline>(pipeline.Handle())));
        }
    }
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
    if (g_verify.next_draw < g_verify.draw_pipelines.size()) {
        NoteVerifyPipelineMissing(u32(g_verify.draw_pipelines.size() - g_verify.next_draw));
    }
    g_verify.armed = false;
    g_verify.next_draw = 0;
    g_verify.draw_pipelines.clear();
    g_verify.delta.clear();
    g_verify.end = nullptr;
}

bool TryExecuteSpan(Rasterizer& rasterizer, BbCp::CommandProcessor& cp, Gcn::Regs& regs,
                    RecordedSpan& span) noexcept {
    const DirectProfScope bine_prof{DirectProf::TryExecuteSpan};
    (void)cp;
    const auto reject = [&span, &rasterizer](ExecuteReject reason) {
        // This span's fallback runs inline: a pending batch of earlier same-pass spans must
        // execute before it, in recording order.
        rasterizer.FlushPendingGameVkSpans();
        NoteExecuteReject(reason);
        ReleaseUnusedSpan(span);
        return false;
    };
    if (FrameCapture::Active() || !span.secondary_cmdbuf || span.published == nullptr ||
        span.published->pipeline == nullptr) {
        return reject(ExecuteReject::Other);
    }
    // The inherited pass state (target addresses, extents, depth views) is NOT checked here: the
    // primary binds the live views of this frame's targets, the same pipeline is used with
    // double-buffered targets and shadow cascades, and the secondary's inheritance is verified
    // against the live instance in ExecuteGameVkSpan instead.
    const u64 live_static = HashGamePipelineStaticState(regs, u32(regs.primitive_type));
    if (live_static != span.expected_static_hash) {
        ReportExecuteHashDiff("static", span, regs, span.expected_static_hash, live_static);
        return reject(ExecuteReject::HashStatic);
    }
    const u64 live_dynamic = HashDynamicBaseState(regs);
    if (live_dynamic != span.expected_dynamic_base_hash) {
        ReportExecuteHashDiff("dynamic", span, regs, span.expected_dynamic_base_hash, live_dynamic);
        NoteDynamicMismatch(*span.published, regs, live_dynamic, span.draws);
        return reject(ExecuteReject::HashDynamic);
    }
    const BbLayer::GpuMemory& memory = BbLayer::GpuMemory::Get();
    // Only an indexed span binds guest memory resolved as one in-place range at recording time.
    // A source change (SourceVersion) elsewhere in the frame must not reject it; the check is
    // limited to the blocks its index buffers actually covered. A span without an indexed draw
    // reads every buffer through the GPU's own page tables and has no such snapshot to protect.
    if (span.has_indexed) {
        if (memory.SourceVersion() != span.gpu_write_seq) {
            ReportExecuteReject(ExecuteReject::Mem, span, span.gpu_write_seq,
                                memory.SourceVersion(), "source_version");
            return reject(ExecuteReject::Mem);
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
    // An in-place index read reads guest RAM: a GPU write into those blocks may live only in a
    // VRAM mirror, so it must fall back inline before the span's commands run.
    if (span.has_indexed) {
        const u32 block_shift = memory.BlockShift();
        VideoCore::BufferCache& buffer_cache = rasterizer.GetBufferCache();
        for (const SpanIndexBlockRange& range : span.index_ranges) {
            if (range.end_block <= range.first_block) {
                continue;
            }
            const u64 addr = range.first_block << block_shift;
            const u64 size = SpanIndexRangeBytes(range, block_shift);
            if (size == 0) {
                continue;
            }
            if (buffer_cache.HasGpuWrittenInRange(addr, size)) {
                ReportExecuteReject(ExecuteReject::Mem, span, addr, size, "index_gpu_modified");
                return reject(ExecuteReject::Mem);
            }
        }
    }
    if (scheduler.HasCarriedScope() && !span.inherited_queries) {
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
    return rasterizer.ExecuteGameVkSpan(span);
}

} // namespace Vulkan::GameVkDirect
