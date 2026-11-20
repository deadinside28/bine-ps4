// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_GAME_VK_DIRECT: the game's own GX threads record their draws into their own Vulkan
// secondaries. A span is a run of packets that starts at a draw and ends before a packet that
// changes something a RENDER_PASS_CONTINUE secondary cannot (targets, clears, sync, dispatch,
// an indirect buffer). The GPU thread executes a published span in place of decoding it and
// applies the span's register delta afterwards. Only the owning thread touches a context's
// command pool; the GPU thread hands a secondary back through the context's SPSC return ring.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <span>
#include <vector>

#include "common/types.h"
#include "gcn/regs.h"
#include "render/game_vk_directory.h"
#include "render/game_vk_prep_arena.h"
#include "render/pipeline_rendering_formats.h"
#include "shader/abi_v2/ready_gpu_prep.h"
#include "vulkan/vk_common.h"

namespace BbLayer {
class GpuMemory;
}

namespace Vulkan {

class Instance;
class Scheduler;
class GraphicsPipeline;
class Pipeline;

namespace GameVkDirect {

enum class Mode : u8 { Off, On, Verify };

[[nodiscard]] Mode GetMode() noexcept;
[[nodiscard]] bool Enabled() noexcept;
[[nodiscard]] bool VerifyMode() noexcept;

/// Creates the per-thread context registry, the directory and the prep arena. Called by the
/// rasterizer once V2Ready (and its compute prep) is up; a no-op while the mode is off.
void RecorderInitialize(const Instance& instance, Scheduler& scheduler,
                        BbLayer::GpuMemory* gpu_memory);
void RecorderShutdown() noexcept;

struct GameThreadCtx;

/// One guest block range a span's index buffer touched, in GpuMemory block units. The executor
/// rechecks only these ranges when a mirror update moved ValidVersion: any block of the index
/// buffer becoming mirrored would make the in-place binding stale, and nothing else in the span
/// depends on the mirror generation.
struct SpanIndexBlockRange {
    u64 first_block = 0;
    u64 end_block = 0;
};
inline constexpr u32 kMaxTrackedIndexRanges = 8;

/// Notes the blocks [va, va + size) covers, merging with an adjacent or overlapping range. After
/// `kMaxTrackedIndexRanges` disjoint ranges the span refuses execution (overflow) instead of
/// silently ignoring an index range whose blocks it cannot name.
inline void NoteSpanIndexRange(std::array<SpanIndexBlockRange, kMaxTrackedIndexRanges>& ranges,
                               u32& count, bool& overflow, u64 va, u64 size,
                               u32 block_shift) noexcept {
    if (overflow || size == 0) {
        return;
    }
    // Overflow-safe end: `va + size - 1` wraps for an address near UINT64_MAX.
    const u64 end_byte = size - 1 <= ~u64{0} - va ? va + size - 1 : ~u64{0};
    const u64 first_block = va >> block_shift;
    const u64 last_block = end_byte >> block_shift;
    const u64 end_block = last_block < ~u64{0} ? last_block + 1 : ~u64{0};
    u32 merged = 0;
    for (u32 i = 0; i < count; ++i) {
        SpanIndexBlockRange& r = ranges[i];
        if (first_block <= r.end_block && end_block >= r.first_block) {
            r.first_block = std::min(r.first_block, first_block);
            r.end_block = std::max(r.end_block, end_block);
            merged = i + 1;
            break;
        }
    }
    if (merged == 0) {
        if (count < kMaxTrackedIndexRanges) {
            ranges[count++] = SpanIndexBlockRange{first_block, end_block};
        } else {
            overflow = true;
        }
        return;
    }
    // A merge may have bridged two ranges (a large index buffer drawn in several slices): fold
    // every later range that now touches the merged one.
    for (u32 i = merged; i < count;) {
        SpanIndexBlockRange& r = ranges[i];
        SpanIndexBlockRange& m = ranges[merged - 1];
        if (r.first_block <= m.end_block && r.end_block >= m.first_block) {
            m.first_block = std::min(m.first_block, r.first_block);
            m.end_block = std::max(m.end_block, r.end_block);
            ranges[i] = ranges[count - 1];
            --count;
            continue;
        }
        ++i;
    }
}

/// One recorded run of packets, published by a game thread and consumed by the GPU thread.
struct RecordedSpan {
    u64 start_addr = 0; ///< guest address of the first draw packet the span covers
    u32 dwords = 0;     ///< u32 words from start_addr to the packet after the span
    u32 draws = 0;
    vk::CommandBuffer secondary_cmdbuf{};
    GameThreadCtx* owner = nullptr;
    std::vector<SlotChunk> slot_chunks{};
    PipelineRenderingFormats formats{};
    u64 formats_hash = 0;
    u64 expected_static_hash = 0;
    u64 expected_inherited_hash = 0;
    u64 expected_dynamic_base_hash = 0;
    Shader::AbiV2::ReadyCompactPassPush recorded_cpass{};
    std::array<float, 2> recorded_target_scale{1.0f, 1.0f};
    u32 table_epoch = 0;
    u32 table_masks = 0;
    u64 invalidation_epoch = 0;
    vk::DescriptorSet set1{};
    vk::DescriptorSet set2{};
    u64 gpu_mem_valid_version = 0;
    u64 gpu_write_seq = 0;
    /// The GpuMemory blocks every indexed draw of this span resolves in place; empty means no
    /// indexed draw (or a refused one) and no mirror-version check at execution.
    std::array<SpanIndexBlockRange, kMaxTrackedIndexRanges> index_ranges{};
    u32 index_range_count = 0;
    bool index_ranges_overflow = false;
    bool has_indexed = false;
    /// Every register word the span's packets wrote (absolute values), so the GPU thread can
    /// apply what its own walk would have written after skipping the span.
    std::vector<std::pair<u32, u32>> final_regs_delta{};
    bool has_index_base = false;
    u64 final_index_base = 0;
    bool has_index_type = false;
    u32 final_index_type = 0;
    bool has_num_instances = false;
    u32 final_num_instances = 1;
    /// The secondary was recorded with inheritedQueries enabled: it may execute inside an
    /// active occlusion query scope of the primary.
    bool inherited_queries = false;
    /// The span's packets write a target hint register (DB_Z_INFO or a colour target base/cmask):
    /// the skipped-span replay must emit SetContextRegHints even when it does not hash packets.
    bool has_target_hint_reg = false;
    u64 end_cmdptr = 0;
    /// Content digest of the packets [start_addr, start_addr + dwords), with its first and last
    /// words: a DCB ring buffer reuses addresses, so the GPU thread must not take a span by
    /// address alone (a stale span would run another draw's secondary).
    u64 packets_hash = 0;
    u32 first_word = 0;
    u32 last_word = 0;
    /// The frame index this span was published in; a span nobody takes is evicted once it is
    /// several frames old (a stale address would otherwise pin its secondary and prep chunks).
    u64 publish_frame = 0;
    /// The published pipeline (its GraphicsPipeline outlives every span: the cache owns it).
    const PublishedPipeline* published = nullptr;
    u32 prim_topology = 0;
};

/// GPU thread: consumes the span that starts at `start_addr` when it fits `max_dwords` and its
/// packet digest still matches `packets` (a ring buffer reuses the address with new content).
[[nodiscard]] bool TryTakeSpan(u64 start_addr, const u32* packets, u32 max_dwords,
                               RecordedSpan& out) noexcept;
/// Returns a taken span that was rejected or verified: recycles its secondary and its prep
/// slots without executing anything.
void ReleaseUnusedSpan(RecordedSpan& span) noexcept;

/// GPU thread: hands a secondary back to its owner's return ring. The owner releases it into
/// its pool once `retire_tick` is 0 (never submitted) or the scheduler says it is free.
void RecycleSecondary(GameThreadCtx* owner, vk::CommandBuffer cmd, u64 retire_tick) noexcept;

/// GPU thread, once per frame: evicts spans nobody took for several frames (their addresses are
/// stale; their secondaries and prep chunks must not be held forever) and retires finished ones.
void OnFrameBoundary(Scheduler& scheduler) noexcept;

// ---- Hook entry points (game threads) -------------------------------------------------------

/// A draw method of the game's statically linked libGnm is about to write its packet at
/// `cmdptr`. The recorder walks the packets between its watermark and `cmdptr`.
void ObserveDcbDraw(u64 dcb_ptr, u32 method, u64 beginptr, u64 endptr, u64 cmdptr,
                    u64 index_addr);
/// The imported driver wrote its draw packet at `cmdbuf`; walk up to it.
void ObserveImportedDraw(const u32* cmdbuf, u32 op, u32 index_count, u64 index_arg, u32 flags);
/// A state-writing driver call wrote its packets at `cmdbuf`; walk up to it.
void ObserveRunAnchor(const u32* cmdbuf);
/// A target/sync/dispatch packet is about to be written at the DCB's current cmdptr: close the
/// open span before it.
void CloseDcbSpan(u64 dcb_ptr);
/// A hooked `dcb.*` method just read its command buffer's pointers: register the DCB's current
/// range so a walk that starts late knows where the buffer lives. Never activates the stream:
/// a compute command buffer's call must not interrupt an open graphics span.
void ObserveDcbRange(u64 dcb_ptr, u64 beginptr, u64 endptr, u64 cmdptr) noexcept;
/// The imported driver is about to write a boundary packet at `cmdbuf`: close the open span.
void CloseAddrSpan(const u32* cmdbuf);
/// The guest submitted `dwords` from `guest_dcb_addr`: walk the tail and publish what is left.
void OnSubmitGfx(u64 guest_dcb_addr, u32 dwords);

/// GPU thread: a Ready pipeline passed the draw-time gate. Builds its PublishedPipeline (plan id,
/// static/dynamic hashes, formats, write masks) and publishes it to the directory.
void NotePublishPipeline(const Pipeline& pipeline, const GraphicsPipeline& graphics,
                         const Gcn::Regs& regs) noexcept;
/// Whether consecutive same-pass spans may be batched into one compute prep dispatch and one
/// executeCommands pass (BB_GAME_VK_DIRECT_BATCH; on unless set to 0).
[[nodiscard]] bool BatchEnabled() noexcept;
/// Whether queued prep chunks are dispatched ahead of an open secondary pass
/// (BB_GAME_VK_DIRECT_PREDISPATCH; on unless set to 0).
[[nodiscard]] bool PreDispatchEnabled() noexcept;
/// GPU thread: one pending batch was executed: `spans` secondaries and `chunks` prep-arena chunks
/// in one pass instance, fed by `dispatches` coalesced prep dispatches.
void NoteBatchFlushed(u32 spans, u32 chunks, u32 dispatches = 0) noexcept;
/// GPU thread: chunks dispatched ahead of the pass, and spans executed in an already open pass.
void NotePreDispatch(u32 waves, u32 chunks, u32 dispatches) noexcept;
void NoteSpanInPass() noexcept;
/// Why a span that could have executed inside an already open secondary-contents pass did not:
/// the first failing condition of the fast in-pass branch, in its own order.
enum class InPassMiss : u8 {
    NotRendering,
    DiffState,
    NotSecondary,
    HasClear,
    CtxBarrier,
    RuntimeBarrier,
    NotPreDispatched,
    BadSet1,
    NotReady,
    Count
};
void NoteInPassMiss(InPassMiss reason) noexcept;
/// GPU thread, per draw: publishes the current Set 1/Set 2, table epoch and pass constants.
/// `jitter_zero` is false while the port shifts scene viewports (the secondary's dynamic state
/// cannot express that shift, so no span may be recorded then).
void PublishDrawEnv(const Instance& instance, Scheduler& scheduler, u32 page_shift,
                    u32 scene_size, u32 motion_param, const float target_scale[2],
                    bool jitter_zero) noexcept;

/// Statistics from the execute side (game_vk_execute.cpp).
void NoteSpanExecuted() noexcept;
void NoteSpanFailed(bool execute_side) noexcept;
/// Why the GPU thread refused to execute a recorded span; Report prints the breakdown.
enum class ExecuteReject : u8 { Other, HashStatic, HashDynamic, Mem, Epoch, Formats };
void NoteExecuteReject(ExecuteReject reason) noexcept;
/// BB_GAME_VK_DIRECT_REPORT: prints one sample (at most 4 per class) of an execute reject, with
/// the span's draw count, the detail string, and — for hash/format mismatches or a non-zero
/// hash — the expected and live values.
void ReportExecuteReject(ExecuteReject reason, const RecordedSpan& span, u64 expected_hash,
                         u64 live_hash, const char* detail = nullptr) noexcept;
/// BB_GAME_VK_DIRECT_REPORT: a formats reject names both attachment sets (colour count, depth,
/// stencil, samples) and whether each still fits the pipeline key. Single-draw and multi-draw
/// spans keep separate budgets (4 / 6 prints): boot single draws must not hide a batch mismatch.
void ReportExecuteFormats(const RecordedSpan& span, const PipelineRenderingFormats& live,
                          bool span_fits_key, bool live_fits_key, u64 live_hash) noexcept;
/// BB_GAME_VK_DIRECT_REPORT: the first 4 static and the first 4 dynamic hash rejects print the
/// first register field whose live value differs from what the published snapshot and program
/// addresses name (`kind` names which hash was checked) plus the program addresses, the primitive
/// and both hashes. The diagnostic is exact: only the fields the hash consumes are compared.
void ReportExecuteHashDiff(const char* kind, const RecordedSpan& span, const Gcn::Regs& live_regs,
                           u64 expected_hash, u64 live_hash) noexcept;
void NoteVerify(bool mismatch) noexcept;

/// Prints the span counters (BB_GAME_VK_DIRECT_REPORT or at shutdown).
void Report() noexcept;

} // namespace GameVkDirect
} // namespace Vulkan
