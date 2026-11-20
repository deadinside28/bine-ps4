// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_GAME_VK_DIRECT: the lock-free names the game threads and the GPU thread share. A pipeline
// the GPU thread has already selected and created is published here once, keyed by its two
// program addresses plus the register state baked into it; the game's GX threads read an entry
// without a lock while the GPU thread publishes the next ones. A second, coarser table remembers
// which (vs, ps) pair is unambiguous when a worker's DCB slice never wrote the render-target
// registers, and a seqlock carries the current Set 1/Set 2, tables and push layout.
#pragma once

#include <atomic>
#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include "common/types.h"
#include "render/game_vk_state.h"
#include "render/pipeline_rendering_formats.h"
#include "vulkan/vk_common.h"

namespace Vulkan {

class GraphicsPipeline;

namespace GameVkDirect {

inline constexpr u32 kDirectorySlots = 4096;
inline constexpr u32 kTemplateSlots = 1024;
/// A (vs, ps) pair usually has a handful of fixed-function variants (formats, blend, topology).
/// The template table keeps them all so a sliced DCB can pick by the words its slice wrote.
inline constexpr u32 kMaxTemplateVariants = 8;
/// plan ids are 0-based: an entry without one must not be mistaken for plan 0.
inline constexpr u32 kInvalidPlanId = ~0u;

/// What a published pipeline names; immutable after publication.
struct PublishedPipeline {
    vk::Pipeline handle{};
    const GraphicsPipeline* pipeline = nullptr;
    u32 plan_id = kInvalidPlanId;
    bool multistage = false;
    bool eligible = false; ///< no fixed-function vertex bindings, single-stage Ready
    /// Why `eligible` is false (0 for an eligible entry): 1 formats, 2 no plan, 4 a
    /// fixed-function vertex input, 8 a Ready pipeline that does not pull its attributes.
    u8 ineligible_flags = 0;
    PipelineRenderingFormats formats{};
    u64 formats_hash = 0;
    u64 static_regs_hash = 0; ///< HashGamePipelineStaticState (includes the formats)
    u64 plain_static_hash = 0; ///< HashGamePipelineStaticStateNoFormats (the template key)
    u64 inherited_state_hash = 0;
    u64 dynamic_base_hash = 0;
    u32 prim_topology = 0;
    u8 vgt_shader_stages_en = 0;
    u64 vs_pgm_addr = 0;
    u64 ps_pgm_addr = 0;
    /// The registers the pipeline's static state and a secondary's dynamic state were derived
    /// from; a sliced DCB seeds its shadow from this.
    PipelineRegSnapshot snapshot{};
    /// The colour write masks the pipeline was compiled with (the dynamic state its layout
    /// carries); the recorder emits them with the rest of the dynamic state.
    std::array<vk::ColorComponentFlags, Gcn::NUM_COLOR_BUFFERS> write_masks{};
};

/// Set 1/Set 2, table epoch and push layout read by a recording thread. Written whole by the
/// GPU thread under a seqlock; readers retry, never block.
struct PassEnv {
    vk::PipelineLayout ready_layout{};
    vk::DescriptorSet bindless_set{};
    vk::DescriptorSet ready_set{};
    u32 table_epoch = 0;
    u32 table_masks = 0;
    u64 zero_bda = 0;
    u64 single_rows_base = 0;
    u32 page_shift = 0;
    u32 scene_size = 0;
    u32 ui_motion_param = 0; ///< UiComposition::EdgeParam of the open pass (0: none)
    float target_scale[2] = {1.0f, 1.0f};
    bool jitter_zero = true;
    u64 invalidation_epoch = 0;
    DynamicDeviceCaps caps{};
};

void Initialize() noexcept;
void Shutdown() noexcept;

/// GPU thread: publishes the pass environment (once per change).
void PublishPassEnv(const PassEnv& env) noexcept;
/// Any thread: copies the current environment; false when none was published yet.
[[nodiscard]] bool ReadPassEnv(PassEnv& out) noexcept;

/// GPU thread: adds an entry (a repeat of the same key is ignored). The template table learns
/// the (vs, ps) pair and its ambiguity from every publication, eligible or not.
void PublishPipeline(std::unique_ptr<PublishedPipeline> entry);
/// Exact key lookup.
[[nodiscard]] const PublishedPipeline* FindPipeline(u64 vs_pgm_addr, u64 ps_pgm_addr,
                                                    u64 static_regs_hash) noexcept;
/// Whether the exact key already has an eligible entry the draw may use without a publication:
/// it was recorded with this dynamic state, or its bounded snapshot refresh budget is spent (the
/// directory then keeps the last snapshot). Lock-free, no allocation.
[[nodiscard]] bool HasStableEntry(u64 vs_pgm_addr, u64 ps_pgm_addr, u64 static_regs_hash,
                                  u64 dynamic_base_hash) noexcept;
/// The unique (vs, ps) template whose non-format static state agrees with `plain_static_hash`;
/// null when the pair never appeared, is ambiguous, or its state differs.
[[nodiscard]] const PublishedPipeline* FindTemplate(u64 vs_pgm_addr, u64 ps_pgm_addr,
                                                    u64 plain_static_hash) noexcept;
/// Every distinct variant published for a (vs, ps) pair (at most kMaxTemplateVariants); 0 when
/// the pair is unknown or overflowed. A sliced DCB filters them by the static words it wrote.
[[nodiscard]] u32 FindCandidates(
    u64 vs_pgm_addr, u64 ps_pgm_addr,
    std::array<const PublishedPipeline*, kMaxTemplateVariants>& out) noexcept;

/// Statistics.
struct DirectoryCounters {
    u64 published = 0;
    u64 templates = 0;
    u64 ambiguous = 0;
    u64 full = 0;
};
[[nodiscard]] DirectoryCounters GetDirectoryCounters() noexcept;

} // namespace GameVkDirect
} // namespace Vulkan
