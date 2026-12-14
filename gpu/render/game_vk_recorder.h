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
#include <chrono>
#include <span>
#include <vector>

#include "common/types.h"
#include "cp/zero_cp_records.h"
#include "gcn/regs.h"
#include "platform/game_vk_prof_buckets.h"
#include "render/game_vk_dirty_cache.h"
#include "render/game_vk_directory.h"
#include "render/game_vk_prep_arena.h"
#include "render/v2_ready_reads.h"
#include "render/pipeline_rendering_formats.h"
#include "shader/abi_v2/ready_gpu_prep.h"
#include "vulkan/vk_common.h"

namespace BbLayer {
class GpuMemory;
}

namespace VideoCore {
class BufferCache;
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
[[nodiscard]] bool ReportEnabled() noexcept;
[[nodiscard]] bool ZeroIndexEnabled() noexcept;
[[nodiscard]] bool HwVfetchEnabled() noexcept;
[[nodiscard]] bool HwVfetchTwinEnabled() noexcept;
[[nodiscard]] bool IndirectSpanEnabled() noexcept;
[[nodiscard]] bool MultiDrawEnabled() noexcept;
[[nodiscard]] u32 MaxMultiDrawBatchSize() noexcept;

/// Per-span VK_EXT_multi_draw coalescer (stored inside heap-allocated GameThreadCtx::Build,
/// 0 bytes in PT_TLS, fixed inline arrays with zero per-draw heap allocations).
struct MultiDrawCoalescer {
    static constexpr u32 kMaxBatch = 128u;

    struct DrawParams {
        vk::Pipeline pipeline{};
        vk::PipelineLayout layout{};
        u32 draw_id_offset = 0;
        bool indexed = false;
        vk::Buffer index_buffer{};
        u64 index_offset = 0;
        vk::IndexType index_type = vk::IndexType::eUint16;
        u32 count = 0;
        u32 instances = 0;
        u32 first_index = 0;
        u32 first_vertex = 0;
        u32 first_instance = 0;
        u32 row = 0;
    };

    struct Stats {
        u64 batches = 0;
        u64 draws = 0;
        u64 saved_cmds = 0;
    };

    bool active = false;
    u32 count = 0;
    u32 base_row = 0;
    vk::Pipeline pipeline{};
    vk::PipelineLayout layout{};
    u32 draw_id_offset = 0;
    bool indexed = false;
    vk::Buffer index_buffer{};
    u64 index_offset = 0;
    vk::IndexType index_type = vk::IndexType::eUint16;
    u32 instances = 0;
    u32 first_instance = 0;
    std::array<vk::MultiDrawIndexedInfoEXT, kMaxBatch> indexed_infos{};
    std::array<vk::MultiDrawInfoEXT, kMaxBatch> direct_infos{};

    void Reset() noexcept {
        active = false;
        count = 0;
    }

    [[nodiscard]] bool HasPending() const noexcept {
        return active && count != 0u;
    }

    [[nodiscard]] bool CanAppend(const DrawParams& d, u32 max_batch) const noexcept {
        if (!active || count == 0u) {
            return false;
        }
        const u32 eff_cap = std::min<u32>(max_batch, kMaxBatch);
        if (eff_cap < 2u || count >= eff_cap) {
            return false;
        }
        if (pipeline != d.pipeline || layout != d.layout ||
            draw_id_offset != d.draw_id_offset || indexed != d.indexed ||
            instances != d.instances || first_instance != d.first_instance) {
            return false;
        }
        if (d.row == Shader::AbiV2::ReadyCompactNoRow ||
            base_row == Shader::AbiV2::ReadyCompactNoRow ||
            d.row != base_row + count) {
            return false;
        }
        if (indexed && (index_buffer != d.index_buffer ||
                        index_offset != d.index_offset ||
                        index_type != d.index_type)) {
            return false;
        }
        return true;
    }

    template <typename Sink>
    void Flush(Sink&& sink, u32& last_emitted_draw_id, bool dedup_draw_id,
               Stats* out_stats = nullptr) {
        if (!active || count == 0u) {
            Reset();
            return;
        }
        const u32 emit_count = count;
        const u32 emit_base_row = base_row;
        const vk::PipelineLayout emit_layout = layout;
        const u32 emit_offset = draw_id_offset;
        const bool emit_indexed = indexed;
        const u32 emit_instances = instances;
        const u32 emit_first_instance = first_instance;
        active = false;
        count = 0;

        if (!dedup_draw_id || last_emitted_draw_id != emit_base_row) {
            sink.PushDrawId(emit_layout, emit_offset, emit_base_row);
            last_emitted_draw_id = emit_base_row;
        }
        if (emit_count == 1u) {
            if (emit_indexed) {
                const auto& info = indexed_infos[0];
                sink.DrawIndexed(info.indexCount, emit_instances, info.firstIndex,
                                 info.vertexOffset, emit_first_instance);
            } else {
                const auto& info = direct_infos[0];
                sink.Draw(info.vertexCount, emit_instances, info.firstVertex,
                          emit_first_instance);
            }
            return;
        }
        if (emit_indexed) {
            sink.DrawMultiIndexed(emit_count, indexed_infos.data(), emit_instances,
                                  emit_first_instance);
        } else {
            sink.DrawMulti(emit_count, direct_infos.data(), emit_instances,
                           emit_first_instance);
        }
        if (out_stats != nullptr) {
            out_stats->batches += 1u;
            out_stats->draws += emit_count;
            out_stats->saved_cmds += (emit_count - 1u);
        }
    }

    template <typename Sink>
    void AppendOrFlush(const DrawParams& d, u32 max_batch, Sink&& sink,
                       u32& last_emitted_draw_id, bool dedup_draw_id,
                       Stats* out_stats = nullptr) {
        if (!CanAppend(d, max_batch)) {
            Flush(sink, last_emitted_draw_id, dedup_draw_id, out_stats);
            active = true;
            count = 0u;
            base_row = d.row;
            pipeline = d.pipeline;
            layout = d.layout;
            draw_id_offset = d.draw_id_offset;
            indexed = d.indexed;
            index_buffer = d.index_buffer;
            index_offset = d.index_offset;
            index_type = d.index_type;
            instances = d.instances;
            first_instance = d.first_instance;
        }
        if (d.indexed) {
            auto& dst = indexed_infos[count];
            dst.firstIndex = d.first_index;
            dst.indexCount = d.count;
            dst.vertexOffset = static_cast<s32>(d.first_vertex);
        } else {
            auto& dst = direct_infos[count];
            dst.firstVertex = d.first_vertex;
            dst.vertexCount = d.count;
        }
        ++count;
        if (std::min<u32>(max_batch, kMaxBatch) < 2u) {
            Flush(sink, last_emitted_draw_id, dedup_draw_id, out_stats);
        }
    }
};

/// Creates the per-thread context registry, the directory and the prep arena. Called by the
/// rasterizer once V2Ready (and its compute prep) is up; a no-op while the mode is off.
void RecorderInitialize(const Instance& instance, Scheduler& scheduler,
                        BbLayer::GpuMemory* gpu_memory,
                        VideoCore::BufferCache* buffer_cache = nullptr);
void RecorderShutdown() noexcept;

struct GameThreadCtx;
struct WorkerCommandStream;
class WorkerPrimaryPool;

/// One guest block range a span's index buffer touched, in GpuMemory block units. TryExecuteSpan
/// checks these ranges against BufferCache::HasGpuWrittenInRange: read-only VRAM mirrors keep the
/// identical bytes in guest RAM, so only a GPU write into the range invalidates the in-place
/// index read.
struct SpanIndexBlockRange {
    u64 first_block = 0;
    u64 end_block = 0;
};
/// Exact guest byte interval [begin, end) covered by an in-place index or vertex buffer binding.
struct SpanByteRange {
    u64 begin = 0;
    u64 end = 0;
};
/// Notes [va, va + size) into a sorted, coalesced vector of half-open byte intervals [begin, end).
/// Saturates at UINT64_MAX instead of wrapping.
inline void NoteSpanByteRange(std::vector<SpanByteRange>& ranges, u64 va, u64 size) {
    if (va == 0 || size == 0) {
        return;
    }
    const u64 end = (size > ~u64{0} - va) ? ~u64{0} : (va + size);
    if (!ranges.empty()) {
        SpanByteRange& back = ranges.back();
        if (va >= back.begin && va <= back.end) {
            if (end > back.end) {
                back.end = end;
            }
            return;
        }
    }
    auto it = std::lower_bound(
        ranges.begin(), ranges.end(), va,
        [](const SpanByteRange& r, u64 v) { return r.end < v; });
    if (it == ranges.end() || it->begin > end) {
        ranges.insert(it, {va, end});
        return;
    }
    it->begin = std::min(it->begin, va);
    u64 merged_end = std::max(it->end, end);
    auto erase_begin = it + 1;
    auto erase_end = erase_begin;
    while (erase_end != ranges.end() && erase_end->begin <= merged_end) {
        merged_end = std::max(merged_end, erase_end->end);
        ++erase_end;
    }
    it->end = merged_end;
    if (erase_begin != erase_end) {
        ranges.erase(erase_begin, erase_end);
    }
}
/// Notes the blocks [va, va + size) covers into a sorted, coalesced vector of half-open block
/// intervals [first_block, end_block). Never overflows.
inline void NoteSpanIndexRange(std::vector<SpanIndexBlockRange>& ranges, u64 va, u64 size,
                               u32 block_shift) {
    if (size == 0) {
        return;
    }
    const u64 first = va >> block_shift;
    const u64 last_byte = (size - 1 > ~u64{0} - va) ? ~u64{0} : (va + size - 1);
    const u64 last_block = last_byte >> block_shift;
    const u64 end = last_block == ~u64{0} ? ~u64{0} : last_block + 1;
    if (!ranges.empty()) {
        SpanIndexBlockRange& back = ranges.back();
        if (first >= back.first_block && first <= back.end_block) {
            if (end > back.end_block) {
                back.end_block = end;
            }
            return;
        }
    }
    auto it = std::lower_bound(
        ranges.begin(), ranges.end(), first,
        [](const SpanIndexBlockRange& r, u64 f) { return r.end_block < f; });
    if (it == ranges.end() || it->first_block > end) {
        ranges.insert(it, {first, end});
        return;
    }
    it->first_block = std::min(it->first_block, first);
    u64 merged_end = std::max(it->end_block, end);
    auto erase_begin = it + 1;
    auto erase_end = erase_begin;
    while (erase_end != ranges.end() && erase_end->first_block <= merged_end) {
        merged_end = std::max(merged_end, erase_end->end_block);
        ++erase_end;
    }
    it->end_block = merged_end;
    if (erase_begin != erase_end) {
        ranges.erase(erase_begin, erase_end);
    }
}

/// BB_V2_READY_WRITE_WAIT: one Ready draw a span carries, as the recorder saw it. The span is
/// executed by the GPU thread in a later submission than the recording, so the flush logs these
/// with the tick that submission carries: a CPU fallback of an ordered command write must wait
/// for the draw's reads instead of landing under them.
struct ReadyDrawReads {
    const Pipeline* pipeline = nullptr;
    std::array<u32, 16> vs_ud{};
    std::array<u32, 16> ps_ud{};
    std::array<u16, 5> ce_redirected_mask{};
};

/// BB_V2_READY_CE_RING: draw recorded on a game thread whose constant-only roots touch CE.
/// The GPU thread resolves snapshot BDAs in ExecuteGameVkSpan after preceding DumpConstRam.
struct CeConstDraw {
    u32 prep_slot = 0;
    u32 ready_read_index = 0;
};

struct VbMergedRange {
    u64 begin = 0;
    u64 end = 0;
};

/// Per-game-thread 2-way set-associative cache of resolved in-place vertex buffer ranges, keyed
/// by (va, size, source_version). Avoids repeating VA->PA translation and RCU guest-source binary
/// search across attributes and consecutive draws.
struct HwVbCache {
    static constexpr u32 kSets = 32;
    static constexpr u32 kWays = 2;

    struct Entry {
        u64 va = 0;
        u64 size = 0;
        u64 source_version = 0;
        u64 offset = 0;
        vk::Buffer buffer{};
    };

    std::array<std::array<Entry, kWays>, kSets> sets{};
    std::array<u8, kSets> next_way{};

    /// BB_GAME_VK_DIRECT_VB_DESC_CACHE: memo of the last fully decoded HwVertexInputDesc,
    /// merged VB ranges, and resolved vk::Buffer bindings for consecutive draws sharing VBs.
    struct LastResolved {
        bool valid = false;
        const PublishedPipeline* pub = nullptr;
        u32 count = 0;
        u32 step_rate_0 = 0;
        u32 step_rate_1 = 0;
        u64 source_version = 0;
        std::array<Gcn::Buffer, kMaxHwVertexAttributes> sharps{};
        HwVertexInputDesc vi{};
        std::array<vk::Buffer, kMaxHwVertexAttributes> buffers{};
        std::array<vk::DeviceSize, kMaxHwVertexAttributes> offsets{};
        std::array<vk::DeviceSize, kMaxHwVertexAttributes> sizes{};
        std::array<VbMergedRange, kMaxHwVertexAttributes> merged_ranges{};
        u32 merged_count = 0;
    } last_resolved{};

    [[nodiscard]] static constexpr u32 SetIndex(u64 va, u64 size) noexcept {
        u64 h = va * 0x9E3779B97F4A7C15ull ^ (size * 0xBF58476D1CE4E5B9ull);
        h ^= h >> 30;
        return u32(h) & (kSets - 1);
    }

    [[nodiscard]] bool Lookup(u64 va, u64 size, u64 source_version, vk::Buffer& out_buffer,
                              u64& out_offset) const noexcept {
        if (va == 0 || size == 0) {
            return false;
        }
        const u32 set = SetIndex(va, size);
        for (const Entry& e : sets[set]) {
            if (e.buffer && e.va == va && e.size == size && e.source_version == source_version) {
                out_buffer = e.buffer;
                out_offset = e.offset;
                return true;
            }
        }
        return false;
    }

    void Insert(u64 va, u64 size, u64 source_version, vk::Buffer buffer, u64 offset) noexcept {
        if (va == 0 || size == 0 || !buffer) {
            return;
        }
        const u32 set = SetIndex(va, size);
        for (Entry& e : sets[set]) {
            if (!e.buffer || (e.va == va && e.size == size)) {
                e = Entry{va, size, source_version, offset, buffer};
                return;
            }
        }
        const u8 way = next_way[set] & 1u;
        next_way[set] = way ^ 1u;
        sets[set][way] = Entry{va, size, source_version, offset, buffer};
    }
};

/// The byte size of one tracked index block range. `end_block` may be UINT64_MAX (the range
/// reaches the top of the address space), and `blocks << block_shift` overflows in u64; the size
/// saturates to the last representable byte instead of wrapping to a small or zero window, which
/// would let HasGpuWrittenInRange miss a GPU write into an in-place index read.
[[nodiscard]] inline u64 SpanIndexRangeBytes(const SpanIndexBlockRange& range,
                                             u32 block_shift) noexcept {
    if (range.end_block <= range.first_block) {
        return 0;
    }
    const u64 blocks = range.end_block - range.first_block;
    const u64 addr = range.first_block << block_shift;
    const u64 max_size = ~u64{0} - addr;
    if (blocks > (max_size >> block_shift)) {
        return max_size != 0 ? max_size : 1;
    }
    return blocks << block_shift;
}

/// Whether a span [span_start, span_start + span_dwords*4) and a submitted guest range
/// [submit_start, submit_start + submit_dwords*4) share at least one byte. Both ends saturate:
/// a command buffer at the very top of the address space must not wrap and look disjoint.
[[nodiscard]] inline bool SpanIntersectsSubmitRange(u64 span_start, u32 span_dwords,
                                                    u64 submit_start,
                                                    u32 submit_dwords) noexcept {
    if (span_dwords == 0 || submit_dwords == 0) {
        return false;
    }
    const u64 span_end = span_start + u64(span_dwords) * 4;
    const u64 submit_end = submit_start + u64(submit_dwords) * 4;
    const u64 span_hi = span_end < span_start ? ~u64{0} : span_end;
    const u64 submit_hi = submit_end < submit_start ? ~u64{0} : submit_end;
    return span_start < submit_hi && submit_start < span_hi;
}

/// Verify mode only: the pipeline one recorded draw bound and the Ready resources its witness
/// registered, so a mismatch can name both sides instead of two bare handles.
struct VerifyDraw {
    vk::Pipeline handle{};
    const PublishedPipeline* entry = nullptr;
    u64 res_key_hash = 0;
    u32 images = 0;
    u32 samplers = 0;
    /// The draw call's base offsets the recorder wrote (the ordinary path's GetDrawOffsets):
    /// verify compares them too, since a wrong base vertex/instance draws the right pipeline
    /// with the wrong vertices and the register/index checks cannot see it.
    u32 first_vertex = 0;
    u32 first_instance = 0;
    /// DRAW_INDEX_OFFSET_2's index offset the recorded draw resolves its index buffer with (the
    /// ordinary path's `Draw(is_indexed, index_offset, ...)`): a wrong decode reads another
    /// range of indices, which neither the register delta nor the pipeline handle can see.
    u32 index_offset = 0;
};

/// The temporal upscaler's per-draw hook (Rasterizer::NoteUpscalerDraw / OnDraw) sees every draw
/// of the inline path; a D1 span replaces that walk, so the pipeline and viewport the hook reads
/// are captured here in draw order. The pass begin supplies the color/depth targets; the executor
/// reports the span's draws before it begins their pass, when no earlier batch is pending. Without
/// it the upscaler never enters its UI phase for a run of Ready UI draws: the UI pass is not
/// redirected and the HUD is drawn into the guest buffer the presenter does not show.
struct SpanUpscalerDraw {
    const GraphicsPipeline* pipeline = nullptr;
    /// UiComposition::NativeViewport of the draw's own viewport (1920x1080 when true).
    bool native_viewport = false;
};

/// BB_GAME_VK_DIRECT_MOTION_DYNAMIC: one dynamic motion-vector draw (bone palette or instanced
/// matrix) recorded into a D1 secondary with deferred `motion_param`. The GPU thread computes
/// `motion_param` via ObjectMotion and writes it into ReadyGpuPrepInput before prep dispatch.
struct DynamicMotionDraw {
    u32 slot = 0; ///< ReadyGpuPrepInput / ReadyGpuDrawRow slot
    const GraphicsPipeline* pipeline = nullptr;
    u64 index_addr = 0; ///< 0 for non-indexed draws
    u32 count = 0;      ///< index count (indexed) or vertex count (non-indexed)
    u32 instances = 1;
    s32 first_vertex = 0;
    u32 first_instance = 0;
    u8 index_size = 0; ///< 2 or 4 when indexed, 0 when non-indexed
    bool primitive_restart = false;
    std::array<u32, 16> vs_ud{};
};

/// One recorded run of packets, published by a game thread and consumed by the GPU thread.
/// BB_PASS_PARAMS_BDA: one 64-byte PassParamsRing slot allocated while recording a secondary CB,
/// allowing `bb:GpuComm` to patch live `scene_size` / `motion_param` / `table_epoch` in-place
/// before submitting the secondary without rejecting the recorded span.
struct SpanPassParamSlot {
    u32 ring_slot = 0;
    bool motion_vectors = false;
    Shader::AbiV2::ReadyCompactPassPush cpass{};
};

struct RecordedSpan {
    u64 start_addr = 0; ///< guest address of the first draw packet the span covers
    u32 dwords = 0;     ///< u32 words from start_addr to the packet after the span
    u32 draws = 0;
    vk::CommandBuffer secondary_cmdbuf{};
    GameThreadCtx* owner = nullptr;
    std::vector<SlotChunk> slot_chunks{};
    /// BB_V2_READY_WRITE_WAIT: the draws of this span (pipeline and user data), one entry each,
    /// for the GPU thread's flush to log with the submission tick (ReadyDrawReads).
    std::vector<ReadyDrawReads> ready_reads{};
    /// The span's draws that take the temporal upscaler's single-target hook, in draw order.
    std::vector<SpanUpscalerDraw> upscaler_draws{};
    /// BB_GAME_VK_DIRECT_MOTION_DYNAMIC: dynamic motion draws in this span needing GPU-thread
    /// ObjectMotion::PrepareDraw/PrepareInstancedDraw before prep dispatch.
    std::vector<DynamicMotionDraw> dynamic_motion{};
    /// BB_V2_READY_CE_RING: draws in this span whose constant-only roots touch CE.
    std::vector<CeConstDraw> ce_draws{};
    PipelineRenderingFormats formats{};
    u64 formats_hash = 0;
    u64 expected_static_hash = 0;
    u64 expected_inherited_hash = 0;
    u64 expected_dynamic_base_hash = 0;
    Shader::AbiV2::ReadyCompactPassPush recorded_cpass{};
    std::vector<SpanPassParamSlot> pass_param_slots{};
    std::array<float, 2> recorded_target_scale{1.0f, 1.0f};
    /// BB_V2_JITTER_SHADER: the draw is a scene pass draw whose vertex shader reads the jitter
    /// buffer; the executor writes the pass's value when it opens the span's pass.
    bool jitter_scene = false;
    /// BB_V2_JITTER_SHADER: the NDC jitter the buffer must hold for this span's pass (the value
    /// the inline draw of the pass wrote when it started).
    std::array<float, 2> jitter_ndc{0.0f, 0.0f};
    u32 table_epoch = 0;
    u32 table_masks = 0;
    u64 invalidation_epoch = 0;
    vk::DescriptorSet set1{};
    vk::DescriptorSet set2{};
    u64 gpu_write_seq = 0;
    /// Sorted, coalesced GpuMemory block ranges [first_block, end_block) covered by this span's
    /// in-place bindings (index and hardware vertex buffers); empty means no in-place binding
    /// and no GPU-write check at execution.
    /// BB_GAME_VK_DIRECT_REPORT: guest draw packet addresses in this span, for exact inline
    /// breakdown attribution when the span is evicted or rejected at execute time.
    std::vector<u64> draw_addrs{};
    std::vector<SpanIndexBlockRange> in_place_ranges{};
    /// Exact coalesced guest byte intervals [begin, end) for IB and HW VB bindings (populated
    /// under BB_GAME_VK_DIRECT_GPU_VB_IB or BB_GAME_VK_DIRECT_REPORT).
    std::vector<SpanByteRange> exact_ib_ranges{};
    std::vector<SpanByteRange> exact_vb_ranges{};
    bool has_in_place = false;
    bool has_mirror_ib = false;
    bool has_ib_barrier = false;
    bool has_mirror_vb = false;
    bool has_vb_barrier = false;
    bool has_mirror_indirect = false;
    bool has_indirect_barrier = false;
    bool has_indirect_args = false;
    u64 final_indirect_args = 0;
    bool any_gpu_prep_needed = false;
    bool inputs_omitted = false;
    u64 host_inv_epoch = 0;
    u64 host_resolve_snapshot = 0;
    u64 host_rebind_gen = 0;
    bool any_depth_write = false;
    bool any_stencil_test = false;
    bool any_stencil_write = false;
    bool any_ready_images = false;
    bool any_written_target_image = false;
    bool any_native_image_ops = false;
    bool occlusion_covers_all_draws = false;
    bool occlusion_open_at_end = false;
    std::vector<u32> occlusion_query_slots{};
    std::vector<SpanOcclusionEventRecord> occlusion_events{};
    u64 expected_valid_version = 0;
    /// Exact mirror bindings recorded in this span (VB, IB, indirect) so TryExecuteSpan can verify
    /// only this span's mirrors when global ValidVersion() moves (BB_GAME_VK_DIRECT_MIRROR_RANGE_CHECK).
    struct SpanMirrorRef {
        u64 va = 0;
        u64 size = 0;
        vk::Buffer buffer{};
        vk::DeviceSize offset = 0;
        bool allow_unsettled = true;
    };
    std::vector<SpanMirrorRef> mirror_refs{};
    /// Published HW-vfetch pipelines and their VB block ranges in this span, so TryExecuteSpan can
    /// mark only the offending pipeline(s) when in_place_gpu_modified rejects the span.
    struct SpanHwVbPub {
        const PublishedPipeline* pub = nullptr;
        u64 first_block = 0;
        u64 end_block = 0;
    };
    std::vector<SpanHwVbPub> hw_vb_pubs{};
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
    /// CommandProcessor::SubmitGfx submission stamp that claimed this span (0 while unbound).
    u64 bound_stamp = 0;
    /// Expected PM4 Type-3 header of the first draw packet in the span (cheap sanity check).
    u32 expected_first_header = 0;
    /// The frame index this span was published in; a span nobody takes is evicted once it is
    /// several frames old (a stale address would otherwise pin its secondary and prep chunks).
    u64 publish_frame = 0;
    /// The published pipeline (its GraphicsPipeline outlives every span: the cache owns it).
    const PublishedPipeline* published = nullptr;
    u32 prim_topology = 0;
    /// BB_V2_READY: the highest registration sequence the span's draws require from the Ready
    /// tables (PreRegisterImageSlot/PreRegisterSamplerSlot). The GPU thread must publish that
    /// sequence before the secondary's commands read the tables (V2Ready::IsPublishedSeqCovered).
    u64 ready_req_seq = 0;
    /// Verify mode only: each recorded draw's pipeline and resource summary, in walk order. One
    /// span may bind several pipelines (a continuing secondary), so the verify check must compare
    /// the ordinary path's selection draw by draw instead of with the span's first pipeline.
    std::vector<VerifyDraw> draw_pipelines;
    /// BB_GAME_VK_DIRECT_RANGE_SKIP: register words written by the setup preamble before the first
    /// draw (applied before TryExecuteSpan/ExecuteGameVkSpan and rolled back on reject).
    std::vector<std::pair<u32, u32>> preamble_regs_delta{};
    /// Pre-built register/extent/occlusion delta summary for `ZeroCpAssembler` (0 intra-span PM4 reads).
    BbCp::ZeroCp::SpanZeroCpSummary zero_cp_summary{};
    u64 publish_seq = 0;
    u64 negcache_sig = 0;
    V2ReadyReads::SpanDedupReadSummary span_dedup_reads{};
    /// Non-null when BB_PRIMARY_WORKER_STREAMS=1 recorded this span into a primary stream
    /// (`secondary_cmdbuf` then mirrors `primary_stream->main_cb` for owner/eviction tracking).
    WorkerCommandStream* primary_stream = nullptr;

    /// Resets all scalar/handle fields to defaults and `.clear()`s all internal vectors so their
    /// heap capacities can be reused across spans without per-span malloc/free churn.
    void ResetForReuse() noexcept {
        start_addr = 0;
        dwords = 0;
        draws = 0;
        secondary_cmdbuf = vk::CommandBuffer{};
        primary_stream = nullptr;
        owner = nullptr;
        slot_chunks.clear();
        ready_reads.clear();
        upscaler_draws.clear();
        dynamic_motion.clear();
        ce_draws.clear();
        formats = PipelineRenderingFormats{};
        formats_hash = 0;
        expected_static_hash = 0;
        expected_inherited_hash = 0;
        expected_dynamic_base_hash = 0;
        recorded_cpass = {};
        pass_param_slots.clear();
        recorded_target_scale = {1.0f, 1.0f};
        jitter_scene = false;
        jitter_ndc = {0.0f, 0.0f};
        table_epoch = 0;
        table_masks = 0;
        invalidation_epoch = 0;
        set1 = vk::DescriptorSet{};
        set2 = vk::DescriptorSet{};
        gpu_write_seq = 0;
        draw_addrs.clear();
        in_place_ranges.clear();
        exact_ib_ranges.clear();
        exact_vb_ranges.clear();
        has_in_place = false;
        has_mirror_ib = false;
        has_ib_barrier = false;
        has_mirror_vb = false;
        has_vb_barrier = false;
        has_mirror_indirect = false;
        has_indirect_barrier = false;
        has_indirect_args = false;
        final_indirect_args = 0;
        any_gpu_prep_needed = false;
        inputs_omitted = false;
        host_inv_epoch = 0;
        host_resolve_snapshot = 0;
        host_rebind_gen = 0;
        any_depth_write = false;
        any_stencil_test = false;
        any_stencil_write = false;
        any_ready_images = false;
        any_written_target_image = false;
        any_native_image_ops = false;
        occlusion_covers_all_draws = false;
        occlusion_open_at_end = false;
        occlusion_query_slots.clear();
        occlusion_events.clear();
        expected_valid_version = 0;
        mirror_refs.clear();
        hw_vb_pubs.clear();
        final_regs_delta.clear();
        has_index_base = false;
        final_index_base = 0;
        has_index_type = false;
        final_index_type = 0;
        has_num_instances = false;
        final_num_instances = 1;
        inherited_queries = false;
        has_target_hint_reg = false;
        end_cmdptr = 0;
        packets_hash = 0;
        first_word = 0;
        last_word = 0;
        bound_stamp = 0;
        expected_first_header = 0;
        publish_frame = 0;
        published = nullptr;
        prim_topology = 0;
        ready_req_seq = 0;
        draw_pipelines.clear();
        preamble_regs_delta.clear();
        zero_cp_summary.reg_deltas.clear();
        zero_cp_summary.extent_hints.clear();
        zero_cp_summary.occlusion_event_addrs.clear();
        zero_cp_summary.final_index_base = 0;
        zero_cp_summary.final_index_type = 0;
        zero_cp_summary.final_num_instances = 1;
        zero_cp_summary.final_indirect_args = 0;
        zero_cp_summary.has_index_base = false;
        zero_cp_summary.explicit_vgt_dma_base_hi = false;
        zero_cp_summary.has_index_type = false;
        zero_cp_summary.has_num_instances = false;
        zero_cp_summary.has_strmout_flush = false;
        zero_cp_summary.has_indirect_args = false;
        zero_cp_summary.valid = false;
        publish_seq = 0;
        negcache_sig = 0;
        span_dedup_reads.Clear();
    }
};

struct SubmitSpanEntry {
    u32 start_off = 0;
    u32 dwords = 0;
    u32 first_word = 0;
    u32 last_word = 0;
    bool consumed = false;
    RecordedSpan span{};
};

struct SubmitSpanList {
    std::vector<SubmitSpanEntry> entries{};
    ~SubmitSpanList();
};

struct SubmitSpanListDeleter {
    void operator()(SubmitSpanList* list) const noexcept;
};
using SubmitSpanListPtr = std::unique_ptr<SubmitSpanList, SubmitSpanListDeleter>;

/// GPU thread: consumes the span that starts at `start_addr` when it fits `max_dwords` and its
/// packet digest still matches `packets` (a ring buffer reuses the address with new content).
[[nodiscard]] bool TryTakeSpan(u64 start_addr, const u32* packets, u32 max_dwords,
                               RecordedSpan& out, u64 submit_stamp = 0) noexcept;
/// GPU thread (BB_GAME_VK_DIRECT_RANGE_SKIP): O(1) offset lookup in the submission's flat span
/// list without bucket.mutex or HashPacketDwords (verifies first_word/last_word when non-zero).
[[nodiscard]] bool TryTakeSubmitSpan(SubmitSpanList& list, u32& next_idx, u32 cur_off,
                                     const u32* packets, u32 max_dwords,
                                     RecordedSpan& out) noexcept;
/// Returns a taken span that was rejected or verified: recycles its secondary and its prep
/// slots without executing anything.
void ReleaseUnusedSpan(RecordedSpan& span) noexcept;

/// GPU thread: hands a secondary back to its owner's return ring. The owner releases it into
/// its pool once `retire_tick` is 0 (never submitted) or the scheduler says it is free.
void RecycleSecondary(GameThreadCtx* owner, vk::CommandBuffer cmd, u64 retire_tick) noexcept;
[[nodiscard]] WorkerCommandStream* ResolveOwnerPrimaryStream(GameThreadCtx* owner,
                                                             vk::CommandBuffer main_cb) noexcept;

/// GPU thread: BB_GAME_VK_DIRECT_SUBMIT_TICK (default off) retires a flushed span's secondary and
/// prep chunks at the tick of the submission that actually carries their commands, not at the
/// CurrentTick() read while recording them (an earlier submission may be posted between the two,
/// letting the ring overwrite the secondary inside the GPU's IB2). With the flag off this is the
/// old immediate retirement at CurrentTick(). `bine_atSubmission`: retire at the submission tick
/// regardless (BB_GAME_VK_IDLE_FLUSH hands its spans over mid-DCB and cannot use a recording tick).
[[nodiscard]] bool ResolveSubmitTickEnabled(const char* env_val) noexcept;
[[nodiscard]] bool SubmitTickEnabled() noexcept;

void DeferSpanRetire(Scheduler& scheduler, GameThreadCtx* owner, vk::CommandBuffer cmd,
                     std::span<const SlotChunk> chunks, bool bine_atSubmission = false,
                     std::span<const u32> occlusion_slots = {}) noexcept;

[[nodiscard]] bool SpanOcclusionEnabled() noexcept;
[[nodiscard]] bool SpanOcclusionActive() noexcept;
[[nodiscard]] bool SpanOccEdgeFixEnabled() noexcept;
[[nodiscard]] vk::QueryPool SpanOcclusionQueryPool() noexcept;

/// GPU thread, once per frame: evicts spans nobody took for several frames (their addresses are
/// stale; their secondaries and prep chunks must not be held forever) and retires finished ones.
void OnFrameBoundary(Scheduler& scheduler) noexcept;

// ---- Hook entry points (game threads) -------------------------------------------------------

/// A draw method of the game's statically linked libGnm is about to write its packet at
/// `cmdptr`. The recorder walks the packets between its watermark and `cmdptr`.
void ObserveDcbDraw(u64 dcb_ptr, u32 method, u64 beginptr, u64 endptr, u64 cmdptr,
                    u64 index_addr, u32 index_count = 0, u32 index_offset = 0);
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
/// Coverage of a submitted GFX DCB by D1-recorded draws.
struct SubmitCoverage {
    u32 total_draws = 0;
    u32 recorded_draws = 0;
    bool all_covered = false;
};
/// The guest submitted `dwords` from `guest_dcb_addr`: walk the tail and publish what is left.
/// When `words` is provided and `ShadowSkipEnabled()` is on, also returns draw coverage.
SubmitCoverage OnSubmitGfx(u64 guest_dcb_addr, u32 dwords, const u32* words = nullptr,
                           u64 submit_stamp = 0, SubmitSpanListPtr* out_spans = nullptr);
/// Whether `BB_GAME_VK_DIRECT_RANGE_SKIP` is enabled (default: false).
[[nodiscard]] bool RangeSkipEnabled() noexcept;
/// Whether `BB_GAME_VK_DIRECT_SHADOW_SKIP` is enabled (default: false).
[[nodiscard]] bool ShadowSkipEnabled() noexcept;
/// Whether `BB_GAME_VK_DIRECT_ON_DEMAND_ADMIT` is enabled (default: false).
[[nodiscard]] bool OnDemandAdmitEnabled() noexcept;
/// Per-draw skip predicate for `BbGnmShadow::ObserveSubmission` on partially-covered submits.
[[nodiscard]] bool ConsumeRecordedDrawForShadow(u64 packet_addr) noexcept;
/// Whether `BB_GAME_VK_DIRECT_REPORT` is enabled (default: false).
[[nodiscard]] bool ReportEnabled() noexcept;

/// GPU thread: a Ready pipeline passed the draw-time gate. Builds its PublishedPipeline (plan id,
/// static/dynamic hashes, formats, write masks) and publishes it to the directory.
void NotePublishPipeline(const Pipeline& pipeline, const GraphicsPipeline& graphics,
                         const Gcn::Regs& regs,
                         vk::Pipeline bine_sourceHandle = {},
                         bool is_indirect = false, u16 indirect_vertex_sgpr = 0,
                         u16 indirect_instance_sgpr = 0) noexcept;
/// Whether consecutive same-pass spans may be batched into one compute prep dispatch and one
/// executeCommands pass (BB_GAME_VK_DIRECT_BATCH; on unless set to 0).
[[nodiscard]] bool BatchEnabled() noexcept;
/// Whether a span may join a pending same-pass run while V2Ready has pending work or the
/// invalidation epoch moved (BB_GAME_VK_DIRECT_BATCH_READY; off by default). The run is not yet
/// part of an open pass then, and its flush re-prepares and re-dispatches the stale chunks.
[[nodiscard]] bool BatchAcrossReadyWork() noexcept;
/// Whether queued prep chunks are dispatched ahead of an open secondary pass
/// (BB_GAME_VK_DIRECT_PREDISPATCH; on unless set to 0).
[[nodiscard]] bool PreDispatchEnabled() noexcept;
[[nodiscard]] bool ExecOptEnabled() noexcept;
/// Collects slot chunks from already-published spans in the span buckets for lookahead
/// pre-dispatch (BB_GAME_VK_DIRECT_PREDISPATCH_LOOKAHEAD).
void CollectPublishedPrepChunks(const PrepChunkPool& pool,
                                std::vector<PendingPrepChunk>& out) noexcept;
/// Whether one open pass may carry inline draws and executeCommands together
/// (VK_KHR_maintenance7; BB_GAME_VK_DIRECT_MIXED_PASS; on unless set to 0).
[[nodiscard]] bool MixedPassEnabled() noexcept;
/// Whether a CB_TARGET_MASK write that only changes the write masks (never which targets are
/// enabled) no longer breaks a span (BB_GAME_VK_DIRECT_TMASK_SPAN; on unless set to 0). Needs
/// the dynamic colour write mask, which is what lets a continuing secondary carry the change.
[[nodiscard]] bool TmaskSpanEnabled() noexcept;
[[nodiscard]] bool SpanPoolOptEnabled() noexcept;
[[nodiscard]] bool SpanNegCacheEnabled() noexcept;
[[nodiscard]] bool Shadow1PassEnabled() noexcept;
[[nodiscard]] bool TemplateExtEnabled() noexcept;
void NoteSpanNegCacheReject(u64 sig) noexcept;
void NoteSpanNegCacheSuccess(u64 sig) noexcept;

/// BB_GAME_VK_DIRECT_OMITTED_REPREP: when a host-prepped span with `inputs_omitted` sees a
/// changed `ResolveSnapshot` (e.g. an unrelated LayerDemote/LayerPromote during 3D warmup or
/// area streaming) while `invalidation_epoch` and `ImageRebindGeneration` still hold, re-resolve
/// only its flat buffer BDAs in place on `bb:GpuComm` so the pre-recorded secondary executes in D1
/// instead of falling back to inline.
[[nodiscard]] bool TryReprepOmittedSpan(RecordedSpan& span, VideoCore::BufferCache& buffer_cache,
                                        u64 live_inv, u64 live_snap) noexcept;
[[nodiscard]] RecordedSpan* AcquireHeapSpan() noexcept;
void RecycleHeapSpan(RecordedSpan* span) noexcept;
/// Whether a falling DB_RENDER_CONTROL clear bit and any CB_SHADER_MASK change no longer break a
/// span, while a rising clear bit or a changed copy/resummarize/decompress bit still does
/// (BB_PASS_DB_CTL_FILTER; off). =exp:N: on while experiment bit N (1ull << N) is set, for an A/B
/// inside one run (BB_EXPERIMENT_CYCLE).
[[nodiscard]] bool DbCtlFilterEnabled() noexcept;
/// Whether CB_SHADER_MASK (0xA08F) writes stay inside an open D1 span / pending pass batch
/// when attachment formats remain compatible (BB_GAME_VK_DIRECT_SMASK_IN_PASS; off by default).
[[nodiscard]] bool SmaskInPassEnabled() noexcept;

/// Whether a span's recorded pass constant `motion_param` is part of its environment key
/// (BB_GAME_VK_DIRECT_MOTION_KEY; off by default): a span recorded with a stale UI-edge parameter
/// would otherwise execute a push block no live inline draw would use.
[[nodiscard]] bool MotionKeyEnabled() noexcept;
/// Whether D1 records dynamic motion-vector draws (skeletons/instanced) with deferred
/// `motion_param` computed on the GPU thread before prep dispatch
/// (BB_GAME_VK_DIRECT_MOTION_DYNAMIC; off by default).
[[nodiscard]] bool MotionDynamicEnabled() noexcept;
/// Whether D1 admits multi-stage Ready pipelines (ES/GS/LS/HS)
/// (BB_GAME_VK_DIRECT_MULTISTAGE; on by default with BB_GAME_VK_DIRECT).
[[nodiscard]] bool MultistageEnabled() noexcept;
/// Whether D1 captures scene camera constants and pass V2 jitter in ExecuteGameVkSpan
/// (BB_GAME_VK_DIRECT_UPSCALER; on by default with BB_GAME_VK_DIRECT).
[[nodiscard]] bool UpscalerEnabled() noexcept;
/// Whether pending D1 span batches stay open across occlusion EVENT_WRITE (ZPASS_DONE) packets
/// and interleave OcclusionEvent calls between executeCommands inside the open render pass
/// (BB_GAME_VK_DIRECT_OCCLUSION_BATCH; off by default).
[[nodiscard]] bool OcclusionBatchEnabled() noexcept;
/// Whether `BB_GAME_VK_DIRECT_WITNESS_EXT` is enabled (default: false).
[[nodiscard]] bool WitnessExtEnabled() noexcept;
/// Unit-test helpers for `BB_GAME_VK_DIRECT_WITNESS_EXT`.
void SetWitnessExtOverrideForTest(int mode) noexcept;
[[nodiscard]] u64 NullFetchWitnessSpecForTest() noexcept;
[[nodiscard]] bool TryComputeDrawWitnessForTest(u64 vs_pgm_addr, u64 ps_pgm_addr, u64 fetch_addr,
                                                std::span<const u32> vs_ud,
                                                std::span<const u32> ps_ud,
                                                u64& out_witness) noexcept;
/// Populates one ReadyGpuPrepInput record from `regs` (main vs_ud/ps_ud plus HS/DS/GS aux_ud
/// according to `regs.stage_enable`), matching the ordinary Ready path's stage mapping.
void FillReadyPrepInputFromRegs(const Gcn::Regs& regs, u32 plan_id, u32 slot, u32 table_epoch,
                                u32 table_masks, u32 page_shift, bool zero_input,
                                Shader::AbiV2::ReadyGpuPrepInput& out) noexcept;

/// Whether recording resolves each draw's effective `target_scale` and `scene_size` from the
/// draw's render targets and the published UI redirect (BB_GAME_VK_DIRECT_SCALE_KEY; on by
/// default, =0 keeps the raw PassEnv values).
[[nodiscard]] bool ScaleKeyEnabled() noexcept;

/// BB_GAME_VK_DIRECT_CLEAR_KEEP (off by default): BeginRendering consumes a colour target's
/// clear meta before the span commits. With the flag on the consumed (address, slice) pairs are
/// kept and put back when the span is rejected after the pass began, so the inline fallback
/// still executes the clear the game asked for.
[[nodiscard]] bool ClearKeepEnabled() noexcept;

/// BB_GAME_VK_DIRECT_PROFILE=1: a CPU-time breakdown of the direct path's entry points, printed
/// by Report(). Off by default: a disabled bucket does no clock read at all. The ids are shared
/// with libbine_ps4's command processor (platform/game_vk_prof_buckets.h).
using DirectProf = BineVkProf::Bucket;
extern std::atomic<int> g_profile_enabled_cache;
[[nodiscard]] bool ProfileEnabledSlow() noexcept;
[[nodiscard]] inline bool ProfileEnabled() noexcept {
    const int cached = g_profile_enabled_cache.load(std::memory_order_relaxed);
    if (cached >= 0) [[likely]] {
        return cached != 0;
    }
    return ProfileEnabledSlow();
}
void NoteProfSample(DirectProf bucket, u64 ns) noexcept;

/// Times one direct-path call in a bucket when BB_GAME_VK_DIRECT_PROFILE=1; a disabled scope is
/// one cached-bool check and no clock read.
class DirectProfScope {
public:
    explicit DirectProfScope(DirectProf bine_bucket) noexcept : bucket{bine_bucket} {
        if (ProfileEnabled()) {
            start = std::chrono::steady_clock::now();
            active = true;
        }
    }
    ~DirectProfScope() noexcept {
        if (active) {
            const u64 ns = u64(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   std::chrono::steady_clock::now() - start)
                                   .count());
            NoteProfSample(bucket, ns);
        }
    }
    DirectProfScope(const DirectProfScope&) = delete;
    DirectProfScope& operator=(const DirectProfScope&) = delete;

private:
    DirectProf bucket;
    std::chrono::steady_clock::time_point start{};
    bool active = false;
};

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
/// GPU thread: true when `graphics` was published as HW-vfetch, has been rejected for
/// in_place_gpu_modified, and does not yet have a pulled CatalogTwin attached.
[[nodiscard]] bool NeedsPulledTwin(const GraphicsPipeline& graphics,
                                   const Gcn::Regs& regs) noexcept;
/// GPU thread: attaches `twin` (or marks unavailable if `twin` is not pulled) to the
/// PublishedPipeline matching `graphics` and `regs`.
void AttachPulledTwin(const GraphicsPipeline& graphics, const GraphicsPipeline& twin,
                      const Gcn::Regs& regs) noexcept;
/// GPU thread, per draw: publishes the current Set 1/Set 2, table epoch and pass constants.
/// `jitter_zero` is false while the port shifts scene viewports (the secondary's dynamic state
/// cannot express that shift, so no span may be recorded then). `jitter_scene` says the draw is
/// a scene draw whose v2 vertex shader reads the pass's jitter BDA buffer; `jitter_ndc` is the
/// value the buffer holds for the open pass (valid for the whole pass, not just this draw).
void PublishDrawEnv(const Instance& instance, Scheduler& scheduler, u32 page_shift,
                    u32 scene_size, u32 motion_param, const float target_scale[2],
                    bool jitter_zero, bool jitter_scene, const float jitter_ndc[2],
                    u64 ui_color_addr, u64 ui_depth_addr, u32 ui_guest_width, u32 ui_guest_height,
                    u32 ui_output_width, u32 ui_output_height, bool ui_native_ui,
                    bool ui_phase_active = false, u8 active_clip_space = 0,
                    u64 ui_trigger_vs = 0, bool ui_scaled_session = false) noexcept;

/// Statistics from the execute side (game_vk_execute.cpp).
void NoteSpanExecuted() noexcept;
void NoteSpanFailed(bool execute_side) noexcept;
/// Why the GPU thread refused to execute a recorded span; Report prints the breakdown.
enum class ExecuteReject : u8 { Other, HashStatic, HashDynamic, Mem, Epoch, ReadySeq, Formats };
void NoteExecuteReject(ExecuteReject reason) noexcept;
/// BB_GAME_VK_DIRECT_REPORT: prints one sample (at most 4 per class) of an execute reject, with
/// the span's draw count, the detail string, and — for hash/format mismatches or a non-zero
/// hash — the expected and live values.
void ReportExecuteReject(ExecuteReject reason, const RecordedSpan& span, u64 expected_hash,
                         u64 live_hash, const char* detail = nullptr) noexcept;
/// BB_GAME_VK_DIRECT_REPORT: prints up to 6 `scale_or_scene` rejects per report window with the
/// recorded vs live scene_size, target_scale, and motion_param.
void ReportScaleOrSceneReject(const RecordedSpan& span, u32 live_scene_size, u32 live_motion_param,
                              const float live_target_scale[2], bool ui_phase,
                              bool scene_started) noexcept;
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
/// Verify mode, per compared draw: whether the ordinary path selected the pipeline the recorded
/// draw bound.
void NoteVerifyPipeline(bool mismatch) noexcept;
/// Verify mode: recorded draws the ordinary walk never reached before the span ended (a skipped
/// empty draw), counted apart from a mismatch.
void NoteVerifyPipelineMissing(u32 missing) noexcept;
/// GPU thread: a flushed batch's Ready registration sequence was still unpublished after its
/// PreparePass (a fatal table failure): its draws read NoIndex. A diagnostic counter, printed by
/// Report; the guest packets were already skipped, so the flush cannot fall back per draw.
void NoteFlushReadyUncovered() noexcept;

/// Zero-AB telemetry (BB_GAME_VK_DIRECT_REPORT=1): executed draws in D1 spans vs inline Stage A/B,
/// plus the complete inline fallback breakdown (every Rasterizer::Draw / DrawIndirect after
/// FilterDraw resolves to exactly one reason, so the sum equals ab_inline).
enum class ZeroAbInlineReason : u8 {
    RecWitness,
    RecCe,
    RecStatics,
    RecFetch,
    RecNocandMultistage,
    RecNocandNonready,
    RecNocandReady,
    RecVfetch,
    RecIndex,
    RecIndirect,
    RecMultistageRow,
    RecOther,
    ExecMemVb,
    ExecMemIb,
    ExecOther,
    ExecEvicted,
    SpanNotTaken,
    NotRecorded,
    Count,
};
struct ZeroAbCountersSnapshot {
    u64 frames = 0;
    u64 span_draws = 0;
    u64 inline_draws = 0;
    u64 special_filter = 0;
    u64 rec_witness = 0;
    u64 rec_ce = 0;
    u64 rec_statics = 0;
    u64 rec_fetch = 0;
    u64 rec_nocand_multistage = 0;
    u64 rec_nocand_nonready = 0;
    u64 rec_nocand_ready = 0;
    u64 rec_vfetch = 0;
    u64 rec_index = 0;
    u64 rec_indirect = 0;
    u64 rec_multistage_row = 0;
    u64 rec_other = 0;
    u64 exec_mem_vb = 0;
    u64 exec_mem_ib = 0;
    u64 exec_other = 0;
    u64 exec_evicted = 0;
    u64 span_not_taken = 0;
    u64 not_recorded = 0;
    u64 exec_mem_src_vb = 0;
    u64 exec_mem_src_ib = 0;
    u64 exec_mem_false_col = 0;
    u64 exec_mem_true_vb = 0;
    u64 exec_mem_true_ib = 0;
    u64 gpu_vb_twin_draws = 0;
    u64 gpu_vb_hw_draws = 0;
    u64 gpu_ib_mirror_draws = 0;
    u64 no_a_draws = 0;
    u64 dcb_dwords_skipped = 0;
    u64 dcb_dwords_fast_packets = 0;
    u64 dcb_dwords_non_draw = 0;
    u64 shadow_skipped_submits = 0;
    u64 shadow_run_submits = 0;
};
enum class ZeroAbExecMemDetail : u8 {
    SrcVb,
    SrcIb,
    FalseCollision,
    TrueVb,
    TrueIb,
};
[[nodiscard]] bool GpuVbIbEnabled() noexcept;
[[nodiscard]] bool GpuVbHwEnabled() noexcept;
[[nodiscard]] bool ReadVbMirrorsEnabled() noexcept;
[[nodiscard]] bool ReadIbMirrorsEnabled() noexcept;
[[nodiscard]] bool TryResolveMirrorBufferForTest(u64 va, u64 size, vk::Buffer& out_buffer,
                                                 u64& out_offset,
                                                 u64& out_valid_version) noexcept;
void NoteGpuWrittenVbRange(u64 begin, u64 end) noexcept;
[[nodiscard]] bool IsGpuWrittenVbRange(u64 va, u64 size) noexcept;
void NoteGpuWrittenIbRange(u64 begin, u64 end) noexcept;
[[nodiscard]] bool IsGpuWrittenIbRange(u64 va, u64 size) noexcept;
void ResetGpuWrittenTablesForTest() noexcept;
void NoteZeroAbFrame() noexcept;
void NoteZeroAbSpanDraws(u32 draws) noexcept;
void NoteZeroAbNoADraws(u32 draws) noexcept;
void NoteZeroAbInlineDraw() noexcept;
void NoteDcbDwordsSkipped(u32 dwords) noexcept;
void NoteDcbDwordsFastPackets(u32 dwords) noexcept;
void NoteDcbDwordsNonDraw(u32 dwords) noexcept;
void NoteShadowSubmit(bool skipped) noexcept;
void NoteZeroAbSpecialFilter() noexcept;
void NoteZeroAbIndirectDraw() noexcept;
void NoteZeroAbInlineReason(ZeroAbInlineReason reason) noexcept;
[[nodiscard]] ZeroAbInlineReason ResolveZeroAbInlineReason(u64 guest_draw_addr,
                                                           const GraphicsPipeline* pipeline) noexcept;
void NoteZeroAbSpanFate(std::span<const u64> draw_addrs, ZeroAbInlineReason reason) noexcept;
void NoteNonReadyDetail(const GraphicsPipeline& pipeline, u32 prim) noexcept;
void NoteZeroAbExecMemDetail(ZeroAbExecMemDetail detail, u32 draws) noexcept;
void NoteZeroAbGpuVbTwinDraw() noexcept;
void NoteZeroAbGpuVbHwDraw() noexcept;
void NoteZeroAbGpuIbMirrorDraw() noexcept;
[[nodiscard]] ZeroAbCountersSnapshot TakeZeroAbSnapshot() noexcept;

/// Prints the span counters (BB_GAME_VK_DIRECT_REPORT or at shutdown).
void Report() noexcept;

/// Task 3 feature switches & cross-thread helpers.
[[nodiscard]] bool PassScaleSlicedFixEnabled() noexcept;
[[nodiscard]] bool SpanNoUnboundEvictEnabled() noexcept;
[[nodiscard]] bool BatchExecuteCommandsEnabled() noexcept;
[[nodiscard]] bool SkipUnusedPrepInputEnabled() noexcept;
[[nodiscard]] bool RecordDrawDeltaEnabled() noexcept;
[[nodiscard]] bool SrtMaterialCacheEnabled() noexcept;

/// BB_GAME_VK_FRAME_FATES=1: per-frame 1% low diagnostics (zero overhead when 0).
struct FrameFatesSnapshot {
    u64 frame = 0;
    double frame_ms = 0.0;
    double gpucomm_ms = 0.0;
    u64 span_draws = 0;
    u64 non_span_draws = 0;
    // Record rejects
    u64 rec_env = 0;
    u64 rec_pipe = 0;
    u64 rec_index = 0;
    u64 rec_vfetch = 0;
    u64 rec_limit = 0;
    u64 rec_state = 0;
    // Close reasons (9)
    std::array<u64, 9> close_reasons{};
    // Execute rejects
    u64 exec_hash_static = 0;
    u64 exec_hash_dynamic = 0;
    u64 exec_mem = 0;
    u64 exec_epoch = 0;
    u64 exec_ready_seq = 0;
    u64 exec_formats = 0;
    u64 exec_other = 0;
    u64 spans_evicted = 0;
};

__attribute__((visibility("default"))) [[nodiscard]] bool FrameFatesEnabled() noexcept;
__attribute__((visibility("default"))) [[nodiscard]] u64 FrameFatesMinNonSpan() noexcept;
__attribute__((visibility("default"))) [[nodiscard]] std::string FormatFrameFatesLine(const FrameFatesSnapshot& s);
void OnFrameFatesBoundary(u64 frame) noexcept;
__attribute__((visibility("default"))) FrameFatesSnapshot StepFrameFatesForTest(
    u64 frame, u64 add_exec_epoch, u64 add_rec_pipe, u64 add_evicted,
    bool simulate_report_reset) noexcept;

/// Unit-test entrypoint: runs ConsumeAndWalkStream on a synthetic DcbStream + open span state.
struct DcbStream;
struct SpanDeltaTracker;
__attribute__((visibility("default"))) bool ConsumeHleStreamForTest(
    DcbStream& s, SpanDeltaTracker& out_delta, bool& span_open, u64 dcb_ptr, u64 eff_begin,
    u64 target_cmdptr, bool is_draw) noexcept;
__attribute__((visibility("default"))) void SetHleExactGapsForTest(int override_mode) noexcept;
__attribute__((visibility("default"))) bool ConsumeHleStreamExactGapTest(
    DcbStream& s, SpanDeltaTracker& out_delta, bool& span_open, bool& dirty_fp_valid, u64 dcb_ptr,
    u64 eff_begin, u64 target_cmdptr, bool is_draw) noexcept;

void PublishScenePassEnv(u32 scene_size, const float target_scale[2],
                         const Gcn::Regs& regs, u32 guest_scene_size = 0) noexcept;
void PublishConfiguredScenePassEnv(u32 scene_size, const float target_scale[2],
                                   u32 guest_scene_size = 0) noexcept;
void InvalidateScenePassEnv(bool reset_last_scale = false) noexcept;
void PatchSpanPassParams(RecordedSpan& span, u32 live_scene_size, u32 live_motion_param,
                         u32 live_table_epoch, u32 live_table_masks) noexcept;

} // namespace GameVkDirect
} // namespace Vulkan
