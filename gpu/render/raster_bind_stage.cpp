// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: Rasterizer, per-stage buffer binding: guest special buffers, V# buffer resources,
// and the vertex/index range resolution and binding they follow.

#include "bbport_button_prompts.h"
#include "common/alignment.h"
#include "shim/bb_env.h"
#include "render/bindless.h"
#include "render/inf_cam_log.h"
#include "render/multi_draw.h"
#include "render/raster_internal.h"
#include "render/subm_consts_shadow.h"
#include "render/shader_replace.h"
#include "render/shader_v2.h"
#include "render/v2_jitter_shader.h"
#include "render/v2_table.h"
#include "render/v2_bind_tables.h"
#include "render/v2_cost.h"
#include "render/v2_set_skip.h"
#include "render/vb_ib_memo.h"
#include "shader/v2/plan/plan.h"
#include "shader/v2/inject.h"
#include "upscale/motion_history.h"
#include "gnm_lib/bbport_gnm_consts.h"
#include "gnm_lib/bbport_gnm_objects.h"
#include "layer/bblayer_gpu_memory.h"
#include "memory/chunk_epoch.h"
#include "render/pass_light.h"
#include "render/pass_mt.h"

#include <algorithm>
#include <map>
#include <memory>
#include <tuple>

namespace Vulkan {
namespace {
/// BB_VERTEX_READ_COPY: the vertices a direct draw reads, as Vulkan numbers them (index plus
/// vertexOffset; DrawRecord passes the same offsets). None: unknown (indices written by the GPU,
/// not mapped, or none valid).
std::optional<Motion::VertexRange> DrawVertexRange(const Gcn::Regs& bine_regs,
                                                   const GraphicsPipeline& bine_pipeline,
                                                   bool bine_isIndexed, u32 bine_indexOffset,
                                                   VideoCore::BufferCache& bine_bufferCache,
                                                   Core::MemoryManager& bine_memory) {
    const auto& bine_vs = bine_pipeline.GetStage(Shader::SwStage::Vertex);
    const auto& bine_fetch = bine_pipeline.GetFetchShader();
    u32 bine_vertexOffset = bine_regs.index_offset;
    if (bine_fetch && bine_vertexOffset == 0 && bine_fetch->vertex_offset_sgpr != -1) {
        bine_vertexOffset = bine_vs.UserData()[bine_fetch->vertex_offset_sgpr];
    }
    const u32 bine_count = bine_regs.num_indices;
    if (bine_count == 0) {
        return std::nullopt;
    }
    if (!bine_isIndexed) {
        if (u64(bine_vertexOffset) + bine_count > u64(INT32_MAX)) {
            return std::nullopt;
        }
        return Motion::VertexRange{bine_vertexOffset, bine_count};
    }
    const u32 bine_indexSize = bine_regs.index_buffer_type.index_type == Gcn::IndexType::Index16 ? 2u : 4u;
    const VAddr bine_address = bine_regs.index_base_address.Address<VAddr>() + u64(bine_indexOffset) * bine_indexSize;
    const u64 bine_bytes = u64(bine_count) * bine_indexSize;
    if (bine_address == 0 || bine_memory.ClampRangeSize(bine_address, bine_bytes) != bine_bytes ||
        bine_bufferCache.IsRegionGpuModified(bine_address, bine_bytes)) {
        return std::nullopt;
    }
    const bool bine_restart = bine_regs.enable_primitive_restart != 0;
    const auto* bine_data = reinterpret_cast<const void*>(bine_address);
    const auto bine_range =
        bine_indexSize == 2
            ? Motion::IndexedRange(std::span(static_cast<const u16*>(bine_data), bine_count),
                                   s32(bine_vertexOffset), bine_restart)
            : Motion::IndexedRange(std::span(static_cast<const u32*>(bine_data), bine_count),
                                   s32(bine_vertexOffset), bine_restart);
    if (bine_range.count == 0) {
        return std::nullopt;
    }
    return bine_range;
}

void TraceShaderBinding(const Shader::Info& bine_stage, VAddr bine_addr, u64 bine_size, bool bine_written,
                        const VideoCore::BufferCache& bine_cache, const VideoCore::Buffer* bine_bound);

/// BB_PASS_LIGHT_VERTEX=memo: the last light draw's vertex binding. The pool worker's packet
/// carries no V#s, so VertexLayoutMemo was never fed there; this keeps the V#s the fetch shader
/// named, the pure layout and the streams VbIbMemo resolved for them (with the stamps that made
/// the answer hold). A hit only re-notes the reads, exactly as VbIbMemo's own hit does; the heap
/// keeps it out of the static TLS block, which is carved out of the guest thread stacks.
struct LightVertexMemo {
    const GraphicsPipeline* pipeline = nullptr;
    u32 step_rate_0 = 0;
    u32 step_rate_1 = 0;
    u32 num_sharps = 0;
    std::array<Gcn::Buffer, MaxVertexBufferCount> sharps{};
    VertexLayoutMemo::Entry layout{};
    u32 num_buffers = 0;
    std::array<vk::Buffer, MaxVertexBufferCount> buffers{};
    std::array<vk::DeviceSize, MaxVertexBufferCount> offsets{};
    std::array<vk::DeviceSize, MaxVertexBufferCount> sizes{};
    std::array<vk::DeviceSize, MaxVertexBufferCount> strides{};
    u32 num_ranges = 0;
    std::array<VbIbMemo::Entry, MaxVertexBufferCount> ranges{};

    /// Invalidate the key alone: the resolved streams stay but can no longer match (a hit needs
    /// num_ranges != 0), so the reset on the ordinary path and at pass bounds is three stores,
    /// not a wipe of this struct on every draw.
    void Reset() {
        pipeline = nullptr;
        num_sharps = 0;
        num_ranges = 0;
    }

    [[nodiscard]] bool SameKey(const GraphicsPipeline* bine_pipeline, u32 bine_rate0, u32 bine_rate1,
                               std::span<const Gcn::Buffer> bine_sharps) const {
        return pipeline == bine_pipeline && step_rate_0 == bine_rate0 && step_rate_1 == bine_rate1 &&
               num_sharps == bine_sharps.size() &&
               (bine_sharps.empty() ||
                std::memcmp(sharps.data(), bine_sharps.data(),
                            bine_sharps.size() * sizeof(Gcn::Buffer)) == 0);
    }
    void StoreKey(const GraphicsPipeline* bine_pipeline, u32 bine_rate0, u32 bine_rate1,
                  std::span<const Gcn::Buffer> bine_sharps) {
        pipeline = bine_pipeline;
        step_rate_0 = bine_rate0;
        step_rate_1 = bine_rate1;
        num_sharps = static_cast<u32>(bine_sharps.size());
        std::memcpy(sharps.data(), bine_sharps.data(),
                    bine_sharps.size() * sizeof(Gcn::Buffer));
    }
};

thread_local std::unique_ptr<LightVertexMemo> light_vertex_memo;

LightVertexMemo* LightVertexMemoGet() {
    if (!light_vertex_memo) {
        light_vertex_memo = std::make_unique<LightVertexMemo>();
    }
    return light_vertex_memo.get();
}
} // namespace

void ResetLightVertexMemo() {
    if (light_vertex_memo) {
        light_vertex_memo->Reset();
    }
}

void Rasterizer::ResolveVertexBuffers(const GraphicsPipeline* bine_pipeline,
                                      const PreparedDraw* bine_prepared, DrawBindingContext& bine_ctx) {
    BB_SECTION(ResolveVertexBuffers);
    const auto& bine_regs = Regs();
    auto& bine_v = bine_ctx.vertex_binds;
    auto& bine_needsBarrier = bine_ctx.needs_barrier;
    bine_v.num_buffers = 0;
    W().in_place_streams.clear();
    bine_v.host_buffers.clear();
    bine_v.host_offsets.clear();
    bine_v.host_sizes.clear();
    bine_v.host_strides.clear();
    auto& bine_attributes = bine_v.attributes;
    auto& bine_bindings = bine_v.bindings;
    bine_attributes.clear();
    bine_bindings.clear();
    VertexInputs<vk::VertexInputBindingDivisorDescriptionEXT> bine_divisors;
    VertexInputs<Gcn::Buffer> bine_guestBuffers;
    // Inputs a draw-preparation worker read from the same registers and (verified) user data.
    const auto& bine_fetch = bine_pipeline->GetFetchShader();
    const PreparedVertexInputs* bine_ready =
        bine_prepared && bine_prepared->vertex.valid && instance.IsVertexInputDynamicState() && bine_fetch &&
                bine_fetch->attributes.size() == bine_prepared->vertex.count && !FrameCapture::Active() &&
                !BbToggle::Disabled(BbToggle::PreparedResources)
            ? &bine_prepared->vertex
            : nullptr;
    // BB_PASS_LIGHT_VERTEX=memo: a packet-less pool pass (the record path S3) carries no V#s, so
    // read them from the fetch shader's attributes on this thread (the same source GetVertexInputs
    // would read) into a stack array: a span over it is the packet's V#s for everything below.
    // The record path sets W().packet_vsharps from its producer-side snapshot when
    // BB_PASS_RECORD_VSHARP=1 (pass_record.cpp) and never reaches this branch; without the
    // snapshot the read happens after the draw was recorded, the issue #44 hazard the packet's
    // copy exists to avoid.
    std::array<Gcn::Buffer, MaxVertexBufferCount> bine_lightSharps{};
    std::span<const Gcn::Buffer> bine_sharps = W().packet_vsharps;
    if (bine_sharps.empty() && bine_ready == nullptr && PassLight::Active() &&
        PassLight::VertexMemo() && instance.IsVertexInputDynamicState() && bine_fetch &&
        bine_fetch->attributes.size() <= MaxVertexBufferCount && !FrameCapture::Active()) {
        const auto& bine_vs = bine_pipeline->GetStage(Shader::SwStage::Vertex);
        for (u32 bine_i = 0; bine_i < bine_fetch->attributes.size(); ++bine_i) {
            bine_lightSharps[bine_i] = bine_fetch->attributes[bine_i].GetSharp(bine_vs);
        }
        bine_sharps = std::span<const Gcn::Buffer>{bine_lightSharps.data(),
                                                   bine_fetch->attributes.size()};
    }
    // BB_VB_IB_RANGE_MEMO: the streams of the next draw over the same ranges reuse the lookup.
    // Only when no vertex read-copy or in-place diagnostic is on: those change where a range is
    // bound (and the diagnostic reads the stream reasons), and the full path is their reference.
    const bool bine_vbMemo =
        VbIbMemo::Enabled() && !VertexInPlaceDiag() && !buffer_cache.VertexReadCopyOn();
    const u64 bine_vbPassGen = bine_vbMemo ? PassGeneration() : 0;
    auto& bine_vbStream = buffer_cache.GetStreamBuffer();
    u64 bine_vbTick = 0;
    u32 bine_vbSecond = 0;
    u64 bine_vbCacheGen = 0;
    if (bine_vbMemo && bine_fetch && !bine_fetch->attributes.empty()) {
        // The v2 buffer memo's order: settle the residency lookups, then read the generation.
        buffer_cache.PrepareBindingLookups();
        bine_vbTick = scheduler.CurrentTick();
        bine_vbCacheGen = buffer_cache.BindingGeneration();
        bine_vbSecond = BbStats::coarse_second.load(std::memory_order_relaxed);
    }
    // BB_VERTEX_LAYOUT_MEMO: the same pure layout for a draw no preparation worker resolved.
    const auto bine_layoutMode = VertexLayoutMemo::GetMode();
    const bool bine_layoutEligible =
        bine_ready == nullptr && bine_layoutMode != VertexLayoutMemo::Mode::Off &&
        instance.IsVertexInputDynamicState() && bine_fetch && !bine_sharps.empty() &&
        bine_sharps.size() == bine_fetch->attributes.size() &&
        bine_sharps.size() <= MaxVertexBufferCount && !FrameCapture::Active();
    // The last light draw's binding is only reused when nothing that reads the streams per draw
    // (census, tracer, diagnostics) is on: the memo skips the range walk they record from.
    const bool bine_lightMemoEligible =
        bine_layoutEligible && bine_vbMemo && PassLight::Active() && PassLight::VertexMemo() &&
        bine_layoutMode == VertexLayoutMemo::Mode::On && !DrawCensus::Enabled() &&
        !FrameCapture::WantsDraws() &&
        [] { static const bool no_trace = bb_env("BB_TRACE_SHADER") == nullptr; return no_trace; }();
    if (bine_lightMemoEligible) {
        auto* bine_memo = LightVertexMemoGet();
        if (bine_memo->SameKey(bine_pipeline, bine_regs.vgt_instance_step_rate_0,
                               bine_regs.vgt_instance_step_rate_1, bine_sharps)) {
            bool bine_holds = bine_memo->num_ranges != 0;
            for (u32 bine_i = 0; bine_holds && bine_i < bine_memo->num_ranges; ++bine_i) {
                const auto& bine_range = bine_memo->ranges[bine_i];
                bine_holds =
                    bine_range.Holds(bine_range.begin, bine_range.size, bine_vbPassGen,
                                     bine_vbCacheGen, bine_vbTick, bine_vbSecond) &&
                    // The size was clamped against the mapping the draw that stored it saw; a
                    // shrunken mapping would make a binding reach past it while the range's
                    // bytes (and so its stamp) are unchanged.
                    memory->ClampRangeSize(bine_range.begin, bine_range.size) ==
                        bine_range.size &&
                    PassEpochHolds(bine_range.chunk_stamp, bine_range.begin, bine_range.size) &&
                    !buffer_cache.IsRegionGpuModified(bine_range.begin, bine_range.size);
            }
            if (bine_holds) {
                bine_attributes.assign(bine_memo->layout.attributes.begin(),
                                       bine_memo->layout.attributes.end());
                bine_bindings.assign(bine_memo->layout.bindings.begin(),
                                     bine_memo->layout.bindings.end());
                bine_guestBuffers.assign(bine_sharps.begin(), bine_sharps.end());
                if (W().motion_draw) {
                    W().motion_geometry = bine_memo->layout.buffers_hash;
                }
                for (u32 bine_i = 0; bine_i < bine_memo->num_buffers; ++bine_i) {
                    bine_v.host_buffers.push_back(bine_memo->buffers[bine_i]);
                    bine_v.host_offsets.push_back(bine_memo->offsets[bine_i]);
                    bine_v.host_sizes.push_back(bine_memo->sizes[bine_i]);
                    bine_v.host_strides.push_back(bine_memo->strides[bine_i]);
                }
                bine_v.num_buffers = bine_memo->num_buffers;
                // ObtainBuffer's own note, the barrier check and the byte counters, per range.
                for (u32 bine_i = 0; bine_i < bine_memo->num_ranges; ++bine_i) {
                    const auto& bine_range = bine_memo->ranges[bine_i];
                    if (bine_range.buffer->mem_type == VideoCore::MemoryType::HostCached) {
                        buffer_cache.NoteVertexInPlace(bine_range.begin, bine_range.size);
                    }
                    buffer_cache.NoteBoundBufferRead(bine_range.buffer, bine_range.begin,
                                                     u32(bine_range.size));
                    BbStats::vertex_bytes[bine_range.buffer->mem_type ==
                                                  VideoCore::MemoryType::HostCached
                                              ? 0
                                              : 1]
                        .fetch_add(bine_range.size, std::memory_order_relaxed);
                    if (InPlaceReads::Enabled()) {
                        InPlaceReads::Note(bine_range.begin, bine_range.size,
                                           scheduler.CurrentTick(), 0, 2);
                    }
                    bine_needsBarrier |= runtime.IsBufferAccessed(bine_range.buffer,
                                                                  bine_range.offset,
                                                                  bine_range.size);
                }
                PassLight::NoteVertexMemo(true);
                return;
            }
        }
    }
    const VertexLayoutMemo::Entry* bine_layout = nullptr;
    if (bine_layoutEligible) {
        if (!W().vertex_layout_memo) {
            W().vertex_layout_memo = std::make_unique<VertexLayoutMemo::Table>();
        }
        bine_layout =
            W().vertex_layout_memo->Find(bine_pipeline, bine_regs.vgt_instance_step_rate_0,
                                     bine_regs.vgt_instance_step_rate_1, bine_sharps);
    }
    if (bine_ready) {
        bine_attributes.assign(bine_ready->attributes, bine_ready->attributes + bine_ready->count);
        bine_bindings.assign(bine_ready->bindings, bine_ready->bindings + bine_ready->count);
        bine_guestBuffers.assign(bine_ready->buffers, bine_ready->buffers + bine_ready->count);
        if (BbCeStats::Enabled() && W().packet_vsharps.size() == bine_ready->count) {
            static u64 bine_compared = 0, bine_differed = 0;
            ++bine_compared;
            bine_differed += std::memcmp(bine_ready->buffers, W().packet_vsharps.data(),
                                    bine_ready->count * sizeof(Gcn::Buffer)) != 0;
            if ((bine_compared & 0xFFFF) == 0) {
                std::printf("CE stats: prepared V#s differed from the packet's in %llu of %llu "
                            "draws\n",
                            (unsigned long long)bine_differed, (unsigned long long)bine_compared);
            }
        }
    } else if (bine_layout != nullptr) {
        bine_attributes.assign(bine_layout->attributes.begin(), bine_layout->attributes.end());
        bine_bindings.assign(bine_layout->bindings.begin(), bine_layout->bindings.end());
        bine_guestBuffers.assign(bine_sharps.begin(), bine_sharps.end());
        if (bine_layoutMode == VertexLayoutMemo::Mode::Verify) {
            VertexInputs<vk::VertexInputAttributeDescription2EXT> bine_fullAttributes;
            VertexInputs<vk::VertexInputBindingDescription2EXT> bine_fullBindings;
            VertexInputs<vk::VertexInputBindingDivisorDescriptionEXT> bine_fullDivisors;
            VertexInputs<Gcn::Buffer> bine_fullBuffers;
            bine_pipeline->GetVertexInputs(bine_fullAttributes, bine_fullBindings, bine_fullDivisors,
                                      bine_fullBuffers, bine_regs.vgt_instance_step_rate_0,
                                      bine_regs.vgt_instance_step_rate_1, bine_sharps);
            VertexLayoutMemo::Entry bine_cached;
            VertexLayoutMemo::Entry bine_full;
            VertexLayoutMemo::BuildEntry(bine_cached, bine_attributes, bine_bindings, bine_guestBuffers);
            VertexLayoutMemo::BuildEntry(bine_full, bine_fullAttributes, bine_fullBindings, bine_fullBuffers);
            bool bine_same = bine_cached.attributes.size() == bine_full.attributes.size() &&
                             bine_cached.bindings.size() == bine_full.bindings.size();
            for (u32 bine_i = 0; bine_same && bine_i < bine_cached.attributes.size(); ++bine_i) {
                const auto& a = bine_cached.attributes[bine_i];
                const auto& b = bine_full.attributes[bine_i];
                bine_same = a.location == b.location && a.binding == b.binding &&
                            a.format == b.format && a.offset == b.offset;
            }
            for (u32 bine_i = 0; bine_same && bine_i < bine_cached.bindings.size(); ++bine_i) {
                const auto& a = bine_cached.bindings[bine_i];
                const auto& b = bine_full.bindings[bine_i];
                bine_same = a.binding == b.binding && a.stride == b.stride &&
                            a.inputRate == b.inputRate && a.divisor == b.divisor;
            }
            bine_same = bine_same && bine_cached.buffers_hash == bine_full.buffers_hash &&
                        bine_cached.num_ranges == bine_full.num_ranges &&
                        bine_cached.num_range_indices == bine_full.num_range_indices;
            for (u32 bine_i = 0; bine_same && bine_i < bine_cached.num_ranges; ++bine_i) {
                bine_same = bine_cached.ranges[bine_i].begin == bine_full.ranges[bine_i].begin &&
                            bine_cached.ranges[bine_i].end == bine_full.ranges[bine_i].end;
            }
            for (u32 bine_i = 0; bine_same && bine_i < bine_cached.num_range_indices; ++bine_i) {
                bine_same = bine_cached.range_index[bine_i] == bine_full.range_index[bine_i];
            }
            W().vertex_layout_memo->NoteVerify(bine_same, bine_cached, bine_full);
            if (!bine_same) {
                bine_attributes = bine_fullAttributes;
                bine_bindings = bine_fullBindings;
                bine_guestBuffers = bine_fullBuffers;
                bine_layout = nullptr;
            }
        }
    } else {
        bine_pipeline->GetVertexInputs(bine_attributes, bine_bindings, bine_divisors, bine_guestBuffers,
                                  bine_regs.vgt_instance_step_rate_0, bine_regs.vgt_instance_step_rate_1,
                                  bine_sharps);
        if (bine_layoutEligible) {
            bine_layout = &W().vertex_layout_memo->Insert(
                bine_pipeline, bine_regs.vgt_instance_step_rate_0,
                bine_regs.vgt_instance_step_rate_1, bine_sharps, bine_attributes, bine_bindings);
        }
        if (BbCeStats::Enabled() && !W().packet_vsharps.empty()) {
            // What reading the V# tables here would have given instead (the old path).
            static u64 bine_compared = 0, bine_differed = 0;
            const auto& bine_fetch = bine_pipeline->GetFetchShader();
            const auto& bine_vs = bine_pipeline->GetStage(Shader::SwStage::Vertex);
            for (u32 bine_i = 0; bine_fetch && bine_i < bine_fetch->attributes.size() && bine_i < W().packet_vsharps.size(); ++bine_i) {
                ++bine_compared;
                const auto bine_now = bine_fetch->attributes[bine_i].GetSharp(bine_vs);
                bine_differed += std::memcmp(&bine_now, &W().packet_vsharps[bine_i], sizeof(bine_now)) != 0;
            }
            if ((bine_compared & 0xFFFF) == 0) {
                std::printf("CE stats: V#s read on the recording thread differed from the "
                            "packet's in %llu of %llu\n",
                            (unsigned long long)bine_differed, (unsigned long long)bine_compared);
            }
        }
    }

    if (bine_bindings.empty()) {
        // If there are no bindings, there is nothing further to do.
        return;
    }
    if (W().motion_draw && !bine_guestBuffers.empty()) {
        // Include every stream: identical position buffers can be paired with different
        // skinning/instance data. Index topology and base offsets are matched separately.
        W().motion_geometry = bine_ready ? bine_ready->buffers_hash
                                : bine_layout != nullptr
                                    ? bine_layout->buffers_hash
                                    : XXH3_64bits(bine_guestBuffers.data(),
                                                  bine_guestBuffers.size() * sizeof(Gcn::Buffer));
    }
    // Object motion research: vertex streams of G-buffer draws.
    if (FrameCapture::Active() && gbuffer_draw) {
        for (const auto& bine_vb : bine_guestBuffers) {
            char bine_note[128];
            std::snprintf(bine_note, sizeof(bine_note), "\n  gb vb at %#llx size %u stride %u",
                          (unsigned long long)bine_vb.base_address, u32(bine_vb.GetSize()),
                          u32(bine_vb.GetStride()));
            FrameCapture::Note(bine_note);
        }
    }

    // The streams' memory in as few host ranges as possible: overlapping and touching streams
    // share one (a draw-preparation worker merged them already).
    struct Range {
        VAddr begin;
        VAddr end;
        const VideoCore::Buffer* buffer = nullptr;
        u64 offset = 0;
    };
    VertexInputs<Range> bine_ranges;
    if (bine_ready) {
        for (u32 bine_i = 0; bine_i < bine_ready->num_ranges; ++bine_i) {
            bine_ranges.push_back({bine_ready->ranges[bine_i].base, bine_ready->ranges[bine_i].end});
        }
    } else if (bine_layout != nullptr) {
        for (u32 bine_i = 0; bine_i < bine_layout->num_ranges; ++bine_i) {
            bine_ranges.push_back({bine_layout->ranges[bine_i].begin, bine_layout->ranges[bine_i].end});
        }
    } else {
        VertexInputs<Range> bine_streams;
        for (const auto& bine_buffer : bine_guestBuffers) {
            if (bine_buffer.base_address != 0 && bine_buffer.GetSize() > 0) {
                bine_streams.push_back({bine_buffer.base_address, bine_buffer.base_address + bine_buffer.GetSize()});
            }
        }
        std::ranges::sort(bine_streams, {}, &Range::begin);
        for (const auto& bine_stream : bine_streams) {
            if (bine_ranges.empty() || bine_ranges.back().end < bine_stream.begin) {
                bine_ranges.push_back(bine_stream);
            } else {
                bine_ranges.back().end = std::max(bine_ranges.back().end, bine_stream.end);
            }
        }
    }
    std::optional<Motion::VertexRange> bine_readVertices;
    bool bine_verticesTried = false;
    bine_ctx.census_guest_vertices = 0;
    // The resolved guest range of each stream, for the same-V# memo below (its VbIbMemo stamps
    // are the ones that made the answer hold; a stream-ring buffer or a lost stamp drops it).
    std::array<VbIbMemo::Entry, MaxVertexBufferCount> bine_lightRanges{};
    u32 bine_lightRangeCount = 0;
    bool bine_lightRangesOk = bine_lightMemoEligible;
    for (auto& bine_range : bine_ranges) {
        if (DrawCensus::Enabled() || FrameCapture::WantsDraws()) {
            bine_ctx.census_guest_vertices =
                XXH3_64bits_withSeed(&bine_range, 2 * sizeof(VAddr), bine_ctx.census_guest_vertices);
        }
        const u64 bine_size = memory->ClampRangeSize(bine_range.begin, bine_range.end - bine_range.begin);
        bool bine_memoHit = false;
        VbIbMemo::Entry* bine_entry = bine_vbMemo ? VbIbMemo::Slot(bine_range.begin, bine_size)
                                                  : nullptr;
        if (bine_entry != nullptr && bine_size != 0 && bine_entry->buffer != &bine_vbStream &&
            bine_entry->Holds(bine_range.begin, bine_size, bine_vbPassGen, bine_vbCacheGen,
                              bine_vbTick, bine_vbSecond) &&
            PassEpochHolds(bine_entry->chunk_stamp, bine_range.begin, bine_size) &&
            !buffer_cache.IsRegionGpuModified(bine_range.begin, bine_size)) {
            // The same note ObtainBuffer makes for an in-place read (a constant-RAM dump over
            // the range waits for this packet), then the barrier/range bookkeeping below.
            bine_range.buffer = bine_entry->buffer;
            bine_range.offset = bine_entry->offset;
            bine_entry->tick = bine_vbTick;
            bine_entry->second = bine_vbSecond;
            if (bine_range.buffer->mem_type == VideoCore::MemoryType::HostCached) {
                buffer_cache.NoteVertexInPlace(bine_range.begin, bine_size);
            }
            buffer_cache.NoteBoundBufferRead(bine_entry->buffer, bine_range.begin, u32(bine_size));
            bine_memoHit = true;
        }
        if (!bine_memoHit) {
            const auto bine_preStamp =
                bine_vbMemo ? BbMem::ChunkEpoch::CaptureStamp(bine_range.begin, bine_size)
                            : BbMem::ChunkEpoch::Stamp{};
            std::tie(bine_range.buffer, bine_range.offset) =
                buffer_cache.ObtainBuffer(bine_range.begin, bine_size, false);
            if (bine_range.buffer->mem_type == VideoCore::MemoryType::HostCached) {
                buffer_cache.NoteVertexInPlace(bine_range.begin, bine_size);
                if (VertexInPlaceDiag()) {
                    for (const auto& bine_b : bine_guestBuffers) {
                        if (bine_b.base_address >= bine_range.begin && bine_b.base_address < bine_range.end) {
                            W().in_place_streams.push_back({bine_b.base_address, bine_b.GetStride(), bine_b.GetSize()});
                        }
                    }
                }
                if (buffer_cache.VertexReadCopyOn() && read_draw.pipeline == bine_pipeline && bine_pipeline &&
                    bine_size == bine_range.end - bine_range.begin) {
                    // Only what the draw reads: its vertex range of the per-vertex streams, the whole
                    // of the others (per instance, or one element for all).
                    if (!bine_verticesTried) {
                        bine_verticesTried = true;
                        bine_readVertices = DrawVertexRange(bine_regs, *bine_pipeline, read_draw.is_indexed,
                                                        read_draw.index_offset, buffer_cache, *memory);
                    }
                    u64 bine_lo = ~0ull, bine_hi = 0;
                    for (size_t bine_i = 0; bine_readVertices && bine_i < bine_guestBuffers.size(); ++bine_i) {
                        const auto& bine_b = bine_guestBuffers[bine_i];
                        if (bine_b.base_address < bine_range.begin || bine_b.base_address >= bine_range.end ||
                            bine_b.GetSize() == 0) {
                            continue;
                        }
                        const u64 bine_rel = bine_b.base_address - bine_range.begin, bine_streamSize = bine_b.GetSize();
                        const u64 bine_stride = bine_b.GetStride();
                        u64 bine_begin = 0, bine_end = bine_streamSize;
                        if (bine_i < bine_bindings.size() && bine_bindings[bine_i].inputRate == vk::VertexInputRate::eVertex &&
                            bine_stride != 0) {
                            u32 bine_lastOffset = 0;
                            for (const auto& bine_attribute : bine_attributes) {
                                if (bine_attribute.binding == bine_bindings[bine_i].binding) {
                                    bine_lastOffset = std::max(bine_lastOffset, bine_attribute.offset);
                                }
                            }
                            bine_begin = u64(bine_readVertices->first) * bine_stride;
                            bine_end = (u64(bine_readVertices->first) + bine_readVertices->count) * bine_stride +
                                  bine_lastOffset + 16;
                        }
                        bine_begin = std::min(bine_begin, bine_streamSize);
                        bine_end = std::min(bine_end, bine_streamSize);
                        if (bine_begin < bine_end) {
                            bine_lo = std::min(bine_lo, bine_rel + bine_begin);
                            bine_hi = std::max(bine_hi, std::min(bine_rel + bine_end, bine_size));
                        }
                    }
                    if (const auto bine_copy = bine_readVertices && bine_lo < bine_hi
                                              ? buffer_cache.HotVertexCopySpan(bine_range.begin, bine_size, bine_lo, bine_hi)
                                              : std::nullopt) {
                        std::tie(bine_range.buffer, bine_range.offset) = *bine_copy;
                    }
                } else if (const auto bine_copy = buffer_cache.HotVertexCopy(bine_range.begin, bine_size)) {
                    std::tie(bine_range.buffer, bine_range.offset) = *bine_copy;
                }
            }
            if (bine_entry != nullptr) {
                // The stream ring is per submission: its offset must not outlive the submission.
                if (bine_size != 0 && bine_range.buffer != &bine_vbStream &&
                    buffer_cache.IsReadBindingReusable(bine_range.buffer, bine_range.begin,
                                                       bine_size)) {
                    *bine_entry = {bine_range.begin,
                                   bine_size,
                                   bine_range.buffer,
                                   bine_range.offset,
                                   bine_vbPassGen,
                                   bine_vbCacheGen,
                                   bine_preStamp.Finalize(bine_range.begin, bine_size),
                                   bine_vbTick,
                                   bine_vbSecond,
                                   true};
                } else {
                    bine_entry->valid = false;
                }
            }
        }
        if (bine_lightRangesOk) {
            if (bine_entry != nullptr && bine_entry->valid &&
                bine_range.buffer != &bine_vbStream &&
                bine_lightRangeCount < MaxVertexBufferCount) {
                bine_lightRanges[bine_lightRangeCount++] = *bine_entry;
            } else {
                bine_lightRangesOk = false;
            }
        }
        BbStats::vertex_bytes[bine_range.buffer->mem_type == VideoCore::MemoryType::HostCached ? 0 : 1]
            .fetch_add(bine_size, std::memory_order_relaxed);
        if (InPlaceReads::Enabled()) {
            InPlaceReads::Note(bine_range.begin, bine_size, scheduler.CurrentTick(), 0, 2);
        }
        if (const auto* bine_vs = bine_pipeline ? bine_pipeline->GetStages()[u32(Shader::SwStage::Vertex)] : nullptr) {
            TraceShaderBinding(*bine_vs, bine_range.begin, bine_size, false, buffer_cache, bine_range.buffer);
            // BB_TRACE_SHADER: the draw's counts and streams too, once a second.
            static const char* bine_traced = bb_env("BB_TRACE_SHADER");
            // BB_TRACE_VERTEX_DATA=1 with BB_TRACE_SHADER: the stream bytes whenever they differ
            // from the traced shader's previous draw (what it reads when this copy is taken).
            static const bool bine_traceData = bb_env("BB_TRACE_VERTEX_DATA") != nullptr;
            if (bine_traced && bine_traceData && std::strtoull(bine_traced, nullptr, 16) == bine_vs->pgm_hash &&
                bine_size <= 256) {
                static std::array<u8, 256> bine_last{};
                static u32 bine_dataPrints = 0;
                std::array<u8, 256> bine_now{};
                std::memcpy(bine_now.data(), reinterpret_cast<const void*>(bine_range.begin), bine_size);
                if (bine_now != bine_last && bine_dataPrints++ < 3000) {
                    std::string bine_text;
                    const auto* bine_f = reinterpret_cast<const float*>(bine_now.data());
                    for (u64 bine_i = 0; bine_i < bine_size / 4 && bine_i < 24; ++bine_i) {
                        bine_text += fmt::format(" {:g}", bine_f[bine_i]);
                    }
                    std::printf("Vertex data: gpu frame %llu %#llx+%#llx:%s\n",
                                (unsigned long long)BbStats::gpu_frames.load(std::memory_order_relaxed),
                                (unsigned long long)bine_range.begin, (unsigned long long)bine_size,
                                bine_text.c_str());
                    bine_last = bine_now;
                }
            }
            static std::atomic<u32> bine_printed{0};
            const u32 bine_second = BbStats::coarse_second.load(std::memory_order_relaxed);
            if (bine_traced && std::strtoull(bine_traced, nullptr, 16) == bine_vs->pgm_hash &&
                bine_printed.exchange(bine_second) != bine_second) {
                std::printf("Draw vs %016llx: %u indices, %u instances, range %#llx+%#llx",
                            (unsigned long long)bine_vs->pgm_hash, bine_regs.num_indices,
                            bine_regs.num_instances.NumInstances(), (unsigned long long)bine_range.begin,
                            (unsigned long long)bine_size);
                for (const auto& bine_b : bine_guestBuffers) {
                    std::printf("; stream %#llx size %#llx stride %u",
                                (unsigned long long)bine_b.base_address,
                                (unsigned long long)bine_b.GetSize(), bine_b.GetStride());
                }
                std::printf("%s\n", bine_ready ? " (prepared)" : "");
            }
        }
        bine_needsBarrier |= runtime.IsBufferAccessed(bine_range.buffer, bine_range.offset, bine_size);
    }

    // Each stream at its offset in its range's buffer (null for streams without memory).
    u32 bine_streamWithMemory = 0;
    for (const auto& bine_buffer : bine_guestBuffers) {
        if (bine_buffer.base_address != 0 && bine_buffer.GetSize() > 0) {
            const auto bine_range =
                bine_ready ? bine_ranges.begin() + bine_ready->range_index[bine_streamWithMemory++]
                : bine_layout != nullptr
                    ? bine_ranges.begin() + bine_layout->range_index[bine_streamWithMemory++]
                    : std::ranges::find_if(bine_ranges, [&](const Range& bine_r) {
                          return bine_buffer.base_address >= bine_r.begin &&
                                 bine_buffer.base_address < bine_r.end;
                      });
            ASSERT(bine_range != bine_ranges.end());
            bine_v.host_buffers.push_back(bine_range->buffer->Handle());
            bine_v.host_offsets.push_back(bine_range->offset + bine_buffer.base_address - bine_range->begin);
        } else {
            bine_v.host_buffers.push_back(VK_NULL_HANDLE);
            bine_v.host_offsets.push_back(0);
        }
        bine_v.host_sizes.push_back(bine_buffer.GetSize());
        bine_v.host_strides.push_back(bine_buffer.GetStride());
    }
    bine_v.num_buffers = static_cast<u32>(bine_guestBuffers.size());
    if (bine_lightRangesOk && bine_layout != nullptr && bine_lightRangeCount != 0 &&
        bine_lightRangeCount == bine_ranges.size()) {
        auto* bine_memo = LightVertexMemoGet();
        if (!bine_memo->SameKey(bine_pipeline, bine_regs.vgt_instance_step_rate_0,
                                bine_regs.vgt_instance_step_rate_1, bine_sharps)) {
            bine_memo->StoreKey(bine_pipeline, bine_regs.vgt_instance_step_rate_0,
                                bine_regs.vgt_instance_step_rate_1, bine_sharps);
            bine_memo->layout = *bine_layout;
        }
        bine_memo->num_buffers = bine_v.num_buffers;
        for (u32 bine_i = 0; bine_i < bine_v.num_buffers; ++bine_i) {
            bine_memo->buffers[bine_i] = bine_v.host_buffers[bine_i];
            bine_memo->offsets[bine_i] = bine_v.host_offsets[bine_i];
            bine_memo->sizes[bine_i] = bine_v.host_sizes[bine_i];
            bine_memo->strides[bine_i] = bine_v.host_strides[bine_i];
        }
        bine_memo->num_ranges = bine_lightRangeCount;
        for (u32 bine_i = 0; bine_i < bine_lightRangeCount; ++bine_i) {
            bine_memo->ranges[bine_i] = bine_lightRanges[bine_i];
        }
        PassLight::NoteVertexMemo(false);
    }
}

void Rasterizer::BindIndexBuffer(u32 bine_indexOffset, DrawBindingContext& bine_ctx) {
    ResolveIndexBuffer(bine_indexOffset, bine_ctx);
    EmitIndexBuffer(bine_ctx);
}

void Rasterizer::EmitIndexBuffer(const DrawBindingContext& bine_ctx) {
    const u64 bine_offset = bine_ctx.emit_index_offset != ~0ull ? bine_ctx.emit_index_offset
                                                                : bine_ctx.index_bind.offset;
    if (MultiDrawSkipIndexBuffer(scheduler, bine_ctx.index_bind.handle, bine_offset,
                                 bine_ctx.index_bind.type)) {
        return;
    }
    scheduler.Record([bine_handle = bine_ctx.index_bind.handle, bine_offset,
                      bine_type = bine_ctx.index_bind.type](vk::CommandBuffer bine_cmdbuf) {
        bine_cmdbuf.bindIndexBuffer(bine_handle, bine_offset, bine_type);
    });
}

void Rasterizer::ResolveIndexBuffer(u32 bine_indexOffset, DrawBindingContext& bine_ctx) {
    BB_SECTION(ResolveIndexBuffer);
    bine_ctx.emit_index_offset = ~0ull;
    const auto& bine_regs = Regs();
    const bool bine_index16 = bine_regs.index_buffer_type.index_type == Gcn::IndexType::Index16;
    const u32 bine_indexSize = bine_index16 ? sizeof(u16) : sizeof(u32);
    const VAddr bine_address = bine_regs.index_base_address.Address<VAddr>() + u64(bine_indexOffset) * bine_indexSize;
    const u32 bine_size = bine_regs.num_indices * bine_indexSize;
    bine_ctx.census_guest_index = bine_address;
    // BB_VB_IB_RANGE_MEMO: the next draw's index range over the same bytes reuses the lookup.
    const bool bine_ibMemo = VbIbMemo::Enabled() && bine_size != 0;
    const u64 bine_ibPassGen = bine_ibMemo ? PassGeneration() : 0;
    u64 bine_ibTick = 0;
    u32 bine_ibSecond = 0;
    u64 bine_ibCacheGen = 0;
    if (bine_ibMemo) {
        // The v2 buffer memo's order: settle the residency lookups, then read the generation. A
        // secondary capture cannot carry the copies that housekeeping records, and running it
        // here would burn the queues the inline replay needs: it refuses before any of it.
        if (scheduler.InSecondary()) {
            if (buffer_cache.HasPendingMaintenanceForSecondary()) {
                scheduler.RefuseSecondary(VkGameSecondaries::AbortReason::Transfer);
                return;
            }
        } else {
            buffer_cache.PrepareBindingLookups();
        }
        bine_ibTick = scheduler.CurrentTick();
        bine_ibCacheGen = buffer_cache.BindingGeneration();
        bine_ibSecond = BbStats::coarse_second.load(std::memory_order_relaxed);
    }
    const VideoCore::Buffer* buffer = nullptr;
    u64 offset = 0;
    bool bine_memoHit = false;
    VbIbMemo::Entry* bine_entry = bine_ibMemo ? VbIbMemo::Slot(bine_address, bine_size) : nullptr;
    if (bine_entry != nullptr && bine_entry->buffer != &buffer_cache.GetStreamBuffer() &&
        bine_entry->Holds(bine_address, bine_size, bine_ibPassGen, bine_ibCacheGen, bine_ibTick,
                          bine_ibSecond) &&
        PassEpochHolds(bine_entry->chunk_stamp, bine_address, bine_size) &&
        !buffer_cache.IsRegionGpuModified(bine_address, bine_size)) {
        buffer = bine_entry->buffer;
        offset = bine_entry->offset;
        bine_entry->tick = bine_ibTick;
        bine_entry->second = bine_ibSecond;
        buffer_cache.NoteBoundBufferRead(buffer, bine_address, bine_size);
        bine_memoHit = true;
    }
    if (!bine_memoHit) {
        if (scheduler.InSecondary()) {
            // No ObtainBuffer in a capture: it may promote, demote, upload or copy, and a refusal
            // after those moves leaves the cache's CPU state ahead of what the GPU has. Bind the
            // range read-only where the cache already has it, or abandon the pass.
            const auto bine_readOnly = buffer_cache.TryObtainReadOnly(bine_address, bine_size);
            if (!bine_readOnly) {
                scheduler.RefuseSecondary(VkGameSecondaries::AbortReason::Transfer);
                return;
            }
            std::tie(buffer, offset) = *bine_readOnly;
            buffer_cache.NoteBoundBufferRead(buffer, bine_address, bine_size);
        } else {
            const auto bine_preStamp = bine_ibMemo ? BbMem::ChunkEpoch::CaptureStamp(bine_address, bine_size)
                                                   : BbMem::ChunkEpoch::Stamp{};
            std::tie(buffer, offset) = buffer_cache.ObtainBuffer(bine_address, bine_size, false);
            if (bine_entry != nullptr) {
                // The stream ring is per submission: its offset must not outlive the submission.
                if (buffer != &buffer_cache.GetStreamBuffer() &&
                    buffer_cache.IsReadBindingReusable(buffer, bine_address, bine_size)) {
                    *bine_entry = {bine_address,
                                   bine_size,
                                   buffer,
                                   offset,
                                   bine_ibPassGen,
                                   bine_ibCacheGen,
                                   bine_preStamp.Finalize(bine_address, bine_size),
                                   bine_ibTick,
                                   bine_ibSecond,
                                   true};
                } else {
                    bine_entry->valid = false;
                }
            }
        }
    }
    BbStats::index_bytes[buffer->mem_type == VideoCore::MemoryType::HostCached ? 0 : 1]
        .fetch_add(bine_size, std::memory_order_relaxed);
    BbStats::geometry_draws.fetch_add(1, std::memory_order_relaxed);
    bine_ctx.needs_barrier |= runtime.IsBufferAccessed(buffer, offset, bine_size);
    if (InPlaceReads::Enabled()) {
        InPlaceReads::Note(bine_address, bine_size, scheduler.CurrentTick(), 0, 3);
    }
    // Tracked as a graphics read after the draw (ResetBindings): an upload into a mirrored index
    // range must not overtake the draw's fixed-function index fetches.
    bine_ctx.bound_buffers.emplace_back(buffer, offset, bine_size, false);
    bine_ctx.index_bind = {buffer->Handle(), offset, bine_index16 ? vk::IndexType::eUint16 : vk::IndexType::eUint32};
}

u64 Rasterizer::PassGeneration() const {
    return PassMt::GenerationNow(buffer_cache.UnmapsQueued(), buffer_cache.LayerGeneration(),
                                 BbLayer::GpuMemory::Get().SourceVersion());
}

bool Rasterizer::PassEpochHolds(u64 bine_stored, VAddr bine_address, u64 bine_size) const {
    if (PassMt::Enabled() && PassMt::PreflightActive() &&
        PassMt::PreflightHolds(bine_stored, bine_address, bine_size, PassGeneration())) {
        return true;
    }
    return BbMem::ChunkEpoch::StampHolds(bine_stored, bine_address, bine_size);
}

void Rasterizer::ResetBindings(bool bine_isCompute, DrawBindingContext& bine_ctx) {
    // BB_PASS_MT: the pass's read slices, stamped for the next pass's preflight (pass_mt.cpp).
    // Only the game's memory has a ChunkEpoch stamp; ring copies do not (guest == 0 there).
    // PreflightActive() is false without BB_PASS_WORKERS (the default): no mutex, no slices.
    if (PassMt::Enabled() && PassMt::PreflightActive() && !bine_isCompute &&
        !bine_ctx.bound_buffers.empty()) {
        const u64 bine_generation = PassMt::GenerationNow(
            buffer_cache.UnmapsQueued(), buffer_cache.LayerGeneration(),
            BbLayer::GpuMemory::Get().SourceVersion());
        for (const auto& bine_bound : bine_ctx.bound_buffers) {
            if (bine_bound.guest != 0 && !bine_bound.is_written) {
                PassMt::NoteSlice(bine_bound.guest, bine_bound.size, bine_generation);
            }
        }
    }
    for (auto& bine_imageId : bine_ctx.bound_images) {
        texture_cache.GetImage(bine_imageId).BindingState() = {};
    }
    for (const auto [buffer, offset, size, is_written, guest] : bine_ctx.bound_buffers) {
        const auto bine_dstStage = bine_isCompute ? vk::PipelineStageFlagBits2::eComputeShader
                                          : vk::PipelineStageFlagBits2::eAllGraphics;
        const auto bine_writeFlag =
            is_written ? vk::AccessFlagBits2::eShaderWrite : vk::AccessFlagBits2::eNone;
        if (!buffer) {
            // bbport BB_LAYER_MEMORY: a paged binding (any buffer of the game's memory). A write
            // of unknown range there makes every VRAM copy of GPU writes stale; the copy shader
            // with its destinations known renews those itself (ShadowGpuWrites).
            runtime.AccessGlobal(bine_dstStage, vk::AccessFlagBits2::eShaderRead | bine_writeFlag);
            if (is_written && !W().paged_writes_known) {
                buffer_cache.DropWriteShadows();
            }
            continue;
        }
        if (guest != 0) {
            runtime.AccessGuestBuffer(buffer, offset, size, bine_dstStage,
                                      vk::AccessFlagBits2::eShaderRead | bine_writeFlag, guest);
            continue;
        }
        runtime.AccessBuffer(buffer, offset, size, bine_dstStage,
                             vk::AccessFlagBits2::eShaderRead | bine_writeFlag);
    }
    bine_ctx.bound_images.clear();
    bine_ctx.bound_buffers.clear();
    bine_ctx.needs_barrier = false;
    // BB_V2_GPU_FLAT_PREP: the prep state is consumed by the draw that prepared it; a draw that
    // never runs the Ready gate (or one recorded without DrawRecord) must not inherit it.
    bine_ctx.gpu_prep = {};
}

void Rasterizer::DiscardAbortedDrawBindings(DrawBindingContext& bine_ctx) {
    // A capture holds only commands it can end: one that a binding, a publish or a transfer
    // refused leaves host state describing a draw that was never emitted, and the pass is
    // replayed inline afterwards. The replay binds its own images, so a leftover binding state
    // would make it look like a feedback loop (or a transit the replay does not need). The
    // runtime's accesses and the pass-mt slices are deliberately not touched: no command spent
    // them, and the replay must record them itself.
    for (auto& bine_imageId : bine_ctx.bound_images) {
        texture_cache.GetImage(bine_imageId).BindingState() = {};
    }
    bine_ctx.bound_images.clear();
    bine_ctx.bound_buffers.clear();
    bine_ctx.needs_barrier = false;
    bine_ctx.bind_prepared = nullptr;
    bine_ctx.draw_inputs = {};
    read_draw = {};
}

namespace {
// bbport: BB_TRACE_SHADER=hash[,hash...] (diagnostics) — the buffers those shaders bind: address,
// size, written or read, where the data is (in place: the game's memory over PCIe on a discrete
// GPU; VRAM; partly), how often; printed every 5 s.
void TraceShaderBinding(const Shader::Info& bine_stage, VAddr bine_addr, u64 bine_size, bool bine_written,
                        const VideoCore::BufferCache& bine_cache, const VideoCore::Buffer* bine_bound) {
    static const std::vector<u64> bine_hashes = [] {
        std::vector<u64> bine_out;
        const char* bine_env = bb_env("BB_TRACE_SHADER");
        for (const char* bine_at = bine_env; bine_at && *bine_at;) {
            char* bine_end = nullptr;
            bine_out.push_back(std::strtoull(bine_at, &bine_end, 16));
            bine_at = bine_end && *bine_end == ',' ? bine_end + 1 : nullptr;
        }
        return bine_out;
    }();
    if (bine_hashes.empty() || std::ranges::find(bine_hashes, bine_stage.pgm_hash) == bine_hashes.end()) {
        return;
    }
    const bool bine_inPlace = bine_cache.IsInPlace(bine_addr, bine_size);
    const bool bine_anyInPlace = bine_cache.IsAnyInPlace(bine_addr, bine_size);
    struct Key {
        u64 hash, addr, size;
        bool written;
        const char* bound;
        auto operator<=>(const Key&) const = default;
    };
    struct Entry {
        u64 count = 0;
        int place = 0; // 0 VRAM, 1 in place, 2 partly
    };
    static std::mutex bine_mutex;
    static std::map<Key, Entry> bine_entries;
    static auto bine_report = std::chrono::steady_clock::now();
    std::scoped_lock bine_lk{bine_mutex};
    auto& bine_entry = bine_entries[{bine_stage.pgm_hash, bine_addr, bine_size, bine_written, bine_cache.BoundPlace(bine_bound)}];
    ++bine_entry.count;
    bine_entry.place = bine_inPlace ? 1 : bine_anyInPlace ? 2 : 0;
    const auto bine_now = std::chrono::steady_clock::now();
    if (bine_now - bine_report < std::chrono::seconds(5)) {
        return;
    }
    bine_report = bine_now;
    static constexpr const char* bine_places[] = {"VRAM", "in place", "partly in place"};
    for (const auto& [key, value] : bine_entries) {
        std::printf("Shader %016llx binds %#llx+%#llx %s, %s, bound: %s, x%llu (uses_dma %d)\n",
                    (unsigned long long)key.hash, (unsigned long long)key.addr,
                    (unsigned long long)key.size, key.written ? "written" : "read",
                    bine_places[value.place], key.bound, (unsigned long long)value.count, int(bine_stage.uses_dma));
    }
    bine_entries.clear();
}
} // namespace

namespace {
/// BB_LAYER_PAGED_STATS=1 (diagnostics): paged bindings per shader, every 5 s.
void NotePagedBinding(u64 bine_pgmHash, const Gcn::Buffer& bine_vsharp, bool bine_written) {
    static const bool bine_enabled = bb_env("BB_LAYER_PAGED_STATS") != nullptr;
    if (!bine_enabled) {
        return;
    }
    static std::map<std::pair<u64, u64>, std::pair<u64, u64>> bine_counts;
    static u32 bine_printed = 0;
    auto& bine_count = bine_counts[{bine_pgmHash, (bine_vsharp.base_address << 1) | u64(bine_written)}];
    ++bine_count.first;
    bine_count.second = bine_vsharp.GetSize();
    const u32 bine_now = BbStats::coarse_second.load(std::memory_order_relaxed);
    if (bine_now - bine_printed < 5) {
        return;
    }
    bine_printed = bine_now;
    for (const auto& [key, value] : bine_counts) {
        std::printf("Paged binding: shader %016llx buffer %#llx+%#llx %s: %llu in 5 s\n",
                    (unsigned long long)key.first, (unsigned long long)(key.second >> 1),
                    (unsigned long long)value.second, (key.second & 1) ? "written" : "read",
                    (unsigned long long)value.first);
    }
    bine_counts.clear();
}
} // namespace

void Rasterizer::BindSpecialBuffer(const Shader::BufferResource& bine_desc, const Shader::Info& bine_stage,
                                   u32 bine_slot, u64 bine_alignment, DrawBindingContext& bine_ctx) {
    auto& bine_bufferInfos = bine_ctx.buffer_infos;
    auto& bine_needsBarrier = bine_ctx.needs_barrier;
    switch (bine_desc.buffer_type) {
    case Shader::BufferType::GdsBuffer: {
        const auto* bine_gds = buffer_cache.GetGdsBuffer();
        bine_bufferInfos.emplace_back(bine_gds->Handle(), 0, bine_gds->SizeBytes());
        bine_needsBarrier |= runtime.IsBufferAccessed(bine_gds, 0, bine_gds->SizeBytes());
        break;
    }
    case Shader::BufferType::Flatbuf: {
        // The flattened user data (ReadConst), copied into the stream buffer.
        const auto bine_flat = bine_stage.FlatUserData();
        const u32 bine_size = bine_flat.size() * sizeof(u32);
        if (FrameCapture::Active()) {
            FrameCapture::Buffer(bine_stage.pgm_hash, bine_slot, 0, bine_flat.data(), bine_size);
        }
        auto& bine_stream = buffer_cache.GetStreamBuffer();
        const u64 bine_offset = bine_stream.Copy(bine_flat.data(), bine_size, bine_alignment);
        bine_bufferInfos.emplace_back(bine_stream.Handle(), bine_offset, bine_size);
        break;
    }
    case Shader::BufferType::ClipPlanes: {
        // Permutations compiled without enabled planes never read the buffer: a null
        // descriptor satisfies the binding.
        if (Regs().clipper_control.user_clip_plane_enable == 0) {
            bine_bufferInfos.emplace_back(VK_NULL_HANDLE, 0, VK_WHOLE_SIZE);
            break;
        }
        std::array<float, Gcn::NUM_CLIP_PLANES * 4> bine_planes{};
        for (u32 bine_i = 0; bine_i < Gcn::NUM_CLIP_PLANES; ++bine_i) {
            const auto& bine_plane = Regs().clip_user_data[bine_i];
            bine_planes[bine_i * 4 + 0] = std::bit_cast<float>(bine_plane.data_x);
            bine_planes[bine_i * 4 + 1] = std::bit_cast<float>(bine_plane.data_y);
            bine_planes[bine_i * 4 + 2] = std::bit_cast<float>(bine_plane.data_z);
            bine_planes[bine_i * 4 + 3] = std::bit_cast<float>(bine_plane.data_w);
        }
        auto& bine_stream = buffer_cache.GetStreamBuffer();
        const u32 bine_size = static_cast<u32>(sizeof(bine_planes));
        const u64 bine_offset = bine_stream.Copy(bine_planes.data(), bine_size, bine_alignment);
        bine_bufferInfos.emplace_back(bine_stream.Handle(), bine_offset, bine_size);
        break;
    }
    case Shader::BufferType::BdaPagetable: {
        const auto* bine_table = buffer_cache.GetBdaPageTableBuffer();
        bine_bufferInfos.emplace_back(bine_table->Handle(), 0, bine_table->SizeBytes());
        break;
    }
    case Shader::BufferType::FaultBuffer: {
        const auto* bine_faults = buffer_cache.GetFaultBuffer();
        bine_bufferInfos.emplace_back(bine_faults->Handle(), 0, bine_faults->SizeBytes());
        break;
    }
    case Shader::BufferType::SharedMemory: {
        // LDS as a storage buffer: zeroed, one block per workgroup.
        auto& bine_stream = buffer_cache.GetStreamBuffer();
        const auto& bine_cs = CsRegs();
        const auto bine_size = bine_cs.SharedMemSize() * bine_cs.NumWorkgroups();
        const auto [data, offset] = bine_stream.Map(bine_size, bine_alignment);
        std::memset(data, 0, bine_size);
        bine_stream.Commit();
        bine_bufferInfos.emplace_back(bine_stream.Handle(), offset, bine_size);
        break;
    }
    default:
        UNREACHABLE_MSG("Unexpected buffer type {}", u32(bine_desc.buffer_type));
    }
}

void Rasterizer::BindGuestBuffer(const Shader::BufferResource& bine_desc, const Gcn::Buffer& bine_vsharp,
                                 const Shader::Info& bine_stage, u32 bine_slot, Shader::PushData& bine_pushData,
                                 u64 bine_alignment, DrawBindingContext& bine_ctx) {
    auto& bine_bufferInfos = bine_ctx.buffer_infos;
    auto& bine_boundBuffers = bine_ctx.bound_buffers;
    auto& bine_needsBarrier = bine_ctx.needs_barrier;
    const VAddr bine_address = bine_vsharp.base_address;
    if (BbGnmObjects::Enabled()) {
        BbGnmObjects::CountVsharp(bine_address, u32(bine_vsharp.GetDataFmt()), bine_vsharp.GetStride(),
                                  bine_vsharp.num_records);
    }
    const u32 camera_ubo_size = camera_motion ? camera_motion->CameraUboSize() : 0;
    if (camera_ubo_size != 0 && bine_vsharp.GetSize() == camera_ubo_size && gbuffer_draw &&
        (!V2JitterShader::Enabled() ||
         (!camera_motion->HasPassCamera() && !camera_motion->IsSidePass())) &&
        memory->IsValidGpuMapping(bine_address, 0)) {
        camera_motion->OnConstants(reinterpret_cast<const float*>(bine_address)); // the main camera
    }
    if (bine_vsharp.GetSize() == 240 && V2JitterShader::Enabled() && b_scene_jitter.camera_draw &&
        bine_address != 0 && InOrder()) {
        ProbeStageBSceneCamera(bine_stage, (1u << 16) | bine_slot, bine_address, 240, nullptr);
    }
    // BB_INF_CAM_LOG: inFAMOUS's 240-byte camera buffer when it is not in the constant ring. The
    // size is checked first: with the switch off this costs the other bindings a compare.
    // gbuffer_draw keeps the scene's camera: the same matrix is bound for other views too, with
    // their own position in words 48-50. The bytes are copied the way the constant ring copies
    // them, not read through a raw pointer (a page may still be with the GPU).
    if (bine_vsharp.GetSize() == 240 && gbuffer_draw && InfCamLog::Enabled() &&
        memory->IsValidGpuMapping(bine_address, 0)) {
        alignas(4) u8 bine_bytes[240];
        memory->CopySparseMemory(bine_address, bine_bytes, sizeof(bine_bytes));
        InfCamLog::OnConstant(bine_bytes, sizeof(bine_bytes));
    }
    if (FrameCapture::Active()) {
        const bool bine_mapped = bine_address != 0 && memory->IsValidGpuMapping(bine_address, 0);
        // Object motion research: the vertex shader buffers of G-buffer draws.
        if (gbuffer_draw && bine_stage.sw_stage == Shader::SwStage::Vertex && bine_mapped) {
            const auto* bine_f = reinterpret_cast<const float*>(bine_address);
            char bine_note[192];
            std::snprintf(bine_note, sizeof(bine_note),
                          "\n  gb vs %08x slot %u at %#llx size %u stride %u: %g %g %g %g",
                          u32(bine_stage.pgm_hash), bine_slot, (unsigned long long)bine_address,
                          u32(bine_vsharp.GetSize()), u32(bine_vsharp.GetStride()), bine_f[0], bine_f[1], bine_f[2], bine_f[3]);
            FrameCapture::Note(bine_note);
        }
        if (bine_mapped && bine_vsharp.GetSize() != 0) {
            FrameCapture::Buffer(bine_stage.pgm_hash, bine_slot, bine_address,
                                 reinterpret_cast<const void*>(bine_address),
                                 memory->ClampRangeSize(bine_address, bine_vsharp.GetSize()));
        }
    }
    if (bine_address == 0 || bine_vsharp.GetSize() == 0) {
        bine_bufferInfos.emplace_back(VK_NULL_HANDLE, 0, VK_WHOLE_SIZE);
        return;
    }
    if (!ShaderReplace::Replaced(bine_stage.pgm_hash) &&
        Shader::IsPagedBuffer(VideoCore::BufferCache::LayerPagedActive(), bine_vsharp,
                              bine_desc.is_formatted, bine_stage.pgm_hash)) {
        // BB_LAYER_MEMORY: nearly all memory as one buffer. The shader reaches it through the
        // page table and the descriptor holds its record; it may touch any buffer of the game's
        // memory: a barrier before it when it writes (after any access) or when a write waits
        // (any range), and after it if it writes.
        const auto [record, record_offset] =
            buffer_cache.LayerPagedRecord(bine_address, bine_vsharp.GetSize(), bine_desc.is_written);
        NotePagedBinding(bine_stage.pgm_hash, bine_vsharp, bine_desc.is_written);
        // A texel buffer bound in place reads an image there from VRAM
        // (SynchronizeMemoryFromImage); paged (across imports of the game's memory) it reads the
        // game's memory: counted, to see whether that happens.
        if (bine_desc.is_formatted && !bine_desc.is_written && bine_vsharp.GetSize() < (u64{64} << 20) &&
            texture_cache.FindImageFromRange(bine_address, bine_vsharp.GetSize())) {
            static std::atomic<u32> bine_told{0};
            if (bine_told.fetch_add(1, std::memory_order_relaxed) < 20) {
                std::printf("Paged texel buffer over an image: shader %#llx %#llx+%u\n",
                            (unsigned long long)bine_stage.pgm_hash, (unsigned long long)bine_address,
                            u32(bine_vsharp.GetSize()));
            }
        }
        if (!bine_desc.is_written && InPlaceReads::Enabled()) {
            InPlaceReads::Note(bine_address, bine_vsharp.GetSize(), scheduler.CurrentTick(), bine_stage.pgm_hash, 1);
        }
        bine_pushData.AddOffset(bine_slot, 0);
        bine_bufferInfos.emplace_back(record->Handle(), record_offset, 32);
        bine_boundBuffers.emplace_back(nullptr, 0, 0, bine_desc.is_written);
        if (bine_desc.is_written) {
            texture_cache.InvalidateMemoryFromGPU(
                bine_address, memory->ClampRangeSize(bine_address, bine_vsharp.GetSize()));
        }
        // A read after reads needs no barrier: every one here ended the render pass and drained
        // the GPU (G-buffer passes cut ~45 times a frame, the GPU idle at lower power; Old
        // Yharnam 2026-10-28). Experiment bit 64: always, as before.
        bine_needsBarrier |= bine_desc.is_written ||
                         runtime.PagedReadNeedsBarrier(bine_address, bine_vsharp.GetSize()) ||
                         BbToggle::Experiment(64);
        return;
    }
    const u64 bine_size = memory->ClampRangeSize(bine_address, bine_vsharp.GetSize());
    if (bine_size != bine_vsharp.GetSize()) {
        LOG_ERROR(Render, "Clamped size from {} to {} for stage {:#x}", bine_vsharp.GetSize(), bine_size,
                  bine_stage.pgm_hash);
    }
    // BB_BIG_BINDINGS=bytes (diagnostics): bindings at least that large, by shader and slot,
    // every 10 s (inFAMOUS binds hundreds of MiB a draw).
    static const u64 bine_bigBindings = [] {
        const char* bine_env = bb_env("BB_BIG_BINDINGS");
        return bine_env ? std::strtoull(bine_env, nullptr, 0) : 0ull;
    }();
    if (bine_bigBindings && bine_size >= bine_bigBindings) {
        struct Key {
            u64 pgm, size;
            u32 slot, stride, flags;
            auto operator<=>(const Key&) const = default;
        };
        static std::map<Key, u64> bine_seen;
        static u32 bine_printed = BbStats::coarse_second.load(std::memory_order_relaxed);
        ++bine_seen[{bine_stage.pgm_hash, bine_size, bine_slot, u32(bine_vsharp.GetStride()),
                u32(bine_desc.is_written) | u32(bine_desc.is_formatted) << 1}];
        if (const u32 bine_now = BbStats::coarse_second.load(std::memory_order_relaxed);
            bine_now - bine_printed >= 10) {
            bine_printed = bine_now;
            std::vector<std::pair<u64, Key>> bine_top;
            for (const auto& [k, n] : bine_seen) {
                bine_top.emplace_back(n, k);
            }
            std::ranges::sort(bine_top, std::greater{}, &std::pair<u64, Key>::first);
            std::printf("Big bindings (10 s, >= %llu bytes): %zu kinds\n",
                        (unsigned long long)bine_bigBindings, bine_top.size());
            for (size_t bine_i = 0; bine_i < std::min<size_t>(12, bine_top.size()); ++bine_i) {
                const auto& bine_k = bine_top[bine_i].second;
                std::printf("  shader %016llx slot %u: %llu MiB stride %u %s%s, %llu binds\n",
                            (unsigned long long)bine_k.pgm, bine_k.slot, (unsigned long long)(bine_k.size >> 20),
                            bine_k.stride, bine_k.flags & 1 ? "written" : "read",
                            bine_k.flags & 2 ? " formatted" : "",
                            (unsigned long long)bine_top[bine_i].first);
            }
            bine_seen.clear();
        }
    }
    // BB_TILE_BACK_LOG: which shader the next "Tile back" line is for.
    static const bool bine_tileBackLog = bb_env("BB_TILE_BACK_LOG") != nullptr;
    if (bine_tileBackLog && bine_desc.is_formatted && !bine_desc.is_written && bine_size >= (1u << 20)) {
        static std::atomic<u32> bine_told{0};
        if (bine_told.fetch_add(1) < 3000) {
            std::printf("Texel read: shader %#llx stage %u %#llx+%llu fmt %u/%u stride %u\n",
                        (unsigned long long)bine_stage.pgm_hash, u32(bine_stage.hw_stage), (unsigned long long)bine_address,
                        (unsigned long long)bine_size, u32(bine_vsharp.GetDataFmt()), u32(bine_vsharp.GetNumberFmt()),
                        bine_vsharp.GetStride());
        }
    }
    const auto [buffer, offset] =
        buffer_cache.ObtainBuffer(bine_address, bine_size, bine_desc.is_written, bine_desc.is_formatted);
    if (!bine_desc.is_written && InPlaceReads::Enabled()) {
        InPlaceReads::Note(bine_address, bine_size, scheduler.CurrentTick(), bine_stage.pgm_hash, 0);
    }
    TraceShaderBinding(bine_stage, bine_address, bine_size, bine_desc.is_written, buffer_cache, buffer);
    // Bound at the storage alignment below; the shader adds the rest (PushData::buf_offsets).
    const u64 bine_offsetAligned = Common::AlignDown(offset, bine_alignment);
    const u64 bine_adjust = offset - bine_offsetAligned;
    if (bine_adjust % 4 != 0) {
        LOG_WARNING(Render_Vulkan, "Buffer binding in shader {:#x} isn't dword aligned",
                    bine_stage.pgm_hash);
    }
    bine_pushData.AddOffset(bine_slot, bine_adjust);
    // BB_LAYER_MEMORY: a huge binding may end at the end of its guest chunk's buffer.
    bine_bufferInfos.emplace_back(buffer->Handle(), bine_offsetAligned,
                              std::min<u64>(bine_size + bine_adjust, buffer->SizeBytes() - bine_offsetAligned));
    bine_boundBuffers.emplace_back(buffer, offset, bine_size, bine_desc.is_written, bine_address);
    if (bine_desc.is_written) {
        // Raw storage-buffer writes can also make an aliased cached image stale.
        texture_cache.InvalidateMemoryFromGPU(bine_address, bine_size);
    }
    // BB_BARRIER_WHY=hash (diagnostics): the bindings that make that shader's draws wait.
    static const u64 bine_barrierWhy = [] {
        const char* bine_env = bb_env("BB_BARRIER_WHY");
        return bine_env ? std::strtoull(bine_env, nullptr, 16) : 0ull;
    }();
    // =1: every shader, counted (the top 12 every 10 s).
    if (bine_barrierWhy == 1 && !bine_needsBarrier) {
        const bool bine_w = runtime.IsBufferAccessed(buffer, offset, bine_size, false);
        const bool bine_r = !bine_w && bine_desc.is_written && runtime.IsBufferAccessed(buffer, offset, bine_size, true);
        if (bine_w || bine_r) {
            static std::map<std::tuple<u64, bool, bool>, u64> bine_counts;
            static u32 bine_printed = BbStats::coarse_second.load(std::memory_order_relaxed);
            ++bine_counts[{bine_stage.pgm_hash, bine_desc.is_written, bine_w}];
            if (const u32 bine_now = BbStats::coarse_second.load(std::memory_order_relaxed);
                bine_now - bine_printed >= 10) {
                bine_printed = bine_now;
                std::vector<std::pair<u64, std::tuple<u64, bool, bool>>> bine_top;
                for (const auto& [k, n] : bine_counts) {
                    bine_top.emplace_back(n, k);
                }
                std::ranges::sort(bine_top, std::greater{}, &decltype(bine_top)::value_type::first);
                std::printf("Barrier why (10 s, buffer bindings):");
                for (size_t bine_i = 0; bine_i < std::min<size_t>(12, bine_top.size()); ++bine_i) {
                    const auto& [hash, written, after_write] = bine_top[bine_i].second;
                    std::printf(" [%016llx %s after %s: %llu]", (unsigned long long)hash,
                                written ? "write" : "read", after_write ? "write" : "read",
                                (unsigned long long)bine_top[bine_i].first);
                }
                std::printf("\n");
                bine_counts.clear();
            }
        }
    }
    if (bine_barrierWhy > 1 && bine_stage.pgm_hash == bine_barrierWhy && !bine_needsBarrier) {
        static u32 bine_told = 0;
        const bool bine_w = runtime.IsBufferAccessed(buffer, offset, bine_size, false);
        const bool bine_r = bine_desc.is_written && runtime.IsBufferAccessed(buffer, offset, bine_size, true);
        if ((bine_w || bine_r) && bine_told++ < 40) {
            std::printf("Barrier why %016llx: slot %u %#llx+%llu %s: after a %s (buffer %p+%llu)\n",
                        (unsigned long long)bine_stage.pgm_hash, bine_slot, (unsigned long long)bine_address,
                        (unsigned long long)bine_size, bine_desc.is_written ? "written" : "read",
                        bine_w ? "write" : "read", (const void*)buffer, (unsigned long long)offset);
        }
    }
    // Experiment bit 262144 (measurement only, unsafe): a compute stage's write over an earlier
    // write does not wait (what the barriers between inFAMOUS's small dispatches cost).
    if (bine_desc.is_written && bine_stage.sw_stage == Shader::SwStage::Compute &&
        BbToggle::Experiment(262144)) {
        bine_needsBarrier |= runtime.IsBufferAccessed(buffer, offset, bine_size, true) &&
                         !runtime.IsBufferAccessed(buffer, offset, bine_size, false);
    } else {
        bine_needsBarrier |= runtime.IsBufferAccessed(buffer, offset, bine_size, bine_desc.is_written);
    }
}

void Rasterizer::BindBuffers(const Shader::Info& bine_stage, const PreparedStage* bine_prepared,
                             Shader::Backend::Bindings& bine_binding,
                             Shader::PushData& bine_pushData, u32& bine_writeIndex,
                             DrawBindingContext& bine_ctx) {
    auto& bine_bufferInfos = bine_ctx.buffer_infos;
    auto& bine_needsBarrier = bine_ctx.needs_barrier;
    auto& bine_setWrites = bine_ctx.set_writes;
    BB_SECTION(BindBuffers);
    const u64 bine_alignment = instance.StorageMinAlignment();
    for (u32 bine_index = 0; bine_index < bine_stage.buffers.size(); ++bine_index) {
        const auto& bine_desc = bine_stage.buffers[bine_index];
        const u32 bine_slot = Shader::Backend::TakeSlot(bine_binding.buffer); // its push data offset
        if (bine_index == 0 && copy_control.buffer && bine_stage.sw_stage == Shader::SwStage::Compute) {
            // The copy shader's control list without the copies that change nothing.
            bine_pushData.AddOffset(bine_slot, 0);
            bine_bufferInfos.emplace_back(copy_control.buffer->Handle(), copy_control.offset,
                                      copy_control.size);
        } else if (const RingBinding* bine_ring = W().num_ring_stages ? FindRingBinding(bine_stage, bine_index) : nullptr) {
            // Copied into the constant ring by the GPU command thread (read-only), or
            // BB_GNM_DIRECT_CONSTS: the guest range itself, resolved by stage A.
            const u64 bine_offset = bine_ring->direct != nullptr ? bine_ring->direct_offset : bine_ring->offset;
            const u64 bine_offsetAligned = bine_ring->direct != nullptr
                                           ? Common::AlignDown(bine_ring->direct_offset, bine_alignment)
                                           : bine_ring->offset;
            const u64 bine_adjust = bine_ring->direct != nullptr ? bine_ring->direct_offset - bine_offsetAligned : 0;
            if (!bine_desc.IsSpecial()) {
                const u32 camera_ubo_size = camera_motion ? camera_motion->CameraUboSize() : 0;
                if (camera_ubo_size != 0 && bine_ring->size == camera_ubo_size && gbuffer_draw &&
                    (!V2JitterShader::Enabled() ||
                     (!camera_motion->HasPassCamera() && !camera_motion->IsSidePass())) &&
                    memory->IsValidGpuMapping(bine_ring->address, 0)) {
                    camera_motion->OnConstants(reinterpret_cast<const float*>(bine_ring->address));
                }
                if (bine_ring->size == 240 && V2JitterShader::Enabled() &&
                    b_scene_jitter.camera_draw && InOrder()) {
                    const void* bine_staged =
                        bine_ring->direct != nullptr
                            ? nullptr
                            : (bine_ring->ring == 0
                                   ? constant_ring->Data(bine_ring->offset)
                                   : worker_rings[bine_ring->ring - 1]->Data(bine_ring->offset));
                    ProbeStageBSceneCamera(bine_stage, (1u << 16) | bine_slot, bine_ring->address,
                                           bine_ring->size, bine_staged);
                }
                // BB_INF_CAM_LOG: the ring's copy is what the GPU reads (the game may overwrite
                // the guest bytes before this thread reaches the draw); the worker's ring for a
                // binding a resolve worker copied; a direct binding reads the guest bytes.
                // gbuffer_draw keeps the scene's camera: other views bind the same matrix with
                // another position in words 48-50.
                if (bine_ring->size == 240 && gbuffer_draw && InfCamLog::Enabled()) {
                    const u8* bine_data =
                        bine_ring->direct != nullptr
                            ? reinterpret_cast<const u8*>(bine_ring->address)
                            : (bine_ring->ring == 0 ? constant_ring->Data(bine_ring->offset)
                                               : worker_rings[bine_ring->ring - 1]->Data(bine_ring->offset));
                    InfCamLog::OnConstant(bine_data, bine_ring->size);
                }
                bine_pushData.AddOffset(bine_slot, bine_adjust);
            }
            if (bine_ring->direct != nullptr) {
                const VideoCore::Buffer* bine_buffer = bine_ring->direct;
                bine_bufferInfos.emplace_back(
                    bine_buffer->Handle(), bine_offsetAligned,
                    std::min<u64>(bine_ring->size + bine_adjust, bine_buffer->SizeBytes() - bine_offsetAligned));
                bine_ctx.bound_buffers.emplace_back(bine_buffer, bine_offset, bine_ring->size, false, bine_ring->address);
                bine_ctx.needs_barrier |=
                    runtime.IsBufferAccessed(bine_buffer, bine_offset, bine_ring->size, false) ||
                    runtime.PagedReadNeedsBarrier(bine_ring->address, bine_ring->size);
                if (InPlaceReads::Enabled()) {
                    InPlaceReads::Note(bine_ring->address, bine_ring->size, scheduler.CurrentTick(),
                                       bine_stage.pgm_hash, 0);
                }
                bine_setWrites[bine_writeIndex++] = vk::WriteDescriptorSet{
                    .dstBinding = bine_binding.unified++,
                    .dstArrayElement = 0,
                    .descriptorCount = 1,
                    .descriptorType = vk::DescriptorType::eStorageBuffer,
                    .pBufferInfo = &bine_bufferInfos.back(),
                };
                continue;
            }
            if (bine_ring->shadow != 0) {
                if ((bine_ring->shadow & BbGnmConsts::ShadowIdBit) != 0) {
                    // BB_GNM_DIRECT_CONSTS=shadow: check the dry-run classification with the copy.
                    BbGnmConsts::OnShadowBind(bine_ring->shadow, scheduler.CurrentTick(),
                                              [this](std::function<void()> bine_check) {
                                                  SignalAfterGpu(std::move(bine_check));
                                              });
                } else {
                    // BB_SUBM_CONSTS=shadow: this copy's sample is checked now and at the EOP.
                    SubmConsts::OnBind(*memory, bine_ring->shadow, scheduler.CurrentTick(),
                                       [this](std::function<void()> bine_check) {
                                           SignalAfterGpu(std::move(bine_check));
                                       });
                }
            }
            bine_bufferInfos.emplace_back(RingHandle(bine_ring->ring), bine_offset, bine_ring->size);
        } else if (bine_desc.IsSpecial()) {
            BindSpecialBuffer(bine_desc, bine_stage, bine_slot, bine_alignment, bine_ctx);
        } else {
            const auto bine_vsharp = bine_prepared ? bine_prepared->buffer_sharps[bine_index] : bine_desc.GetSharp(bine_stage);
            // BB_SUBM_CONSTS=1: stage A checked this small constant and noted its read.
            const bool bine_direct = W().num_ring_stages && IsInPlaceDirect(bine_stage, bine_index);
            buffer_cache.in_place_direct = bine_direct;
            BindGuestBuffer(bine_desc, bine_vsharp, bine_stage, bine_slot, bine_pushData, bine_alignment, bine_ctx);
            buffer_cache.in_place_direct = false;
        }
        bine_setWrites[bine_writeIndex++] = vk::WriteDescriptorSet{
            .dstBinding = bine_binding.unified++,
            .dstArrayElement = 0,
            .descriptorCount = 1,
            .descriptorType = vk::DescriptorType::eStorageBuffer,
            .pBufferInfo = &bine_bufferInfos.back(),
        };
    }
}

} // namespace Vulkan
