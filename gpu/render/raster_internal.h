// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: what the Rasterizer's source files share (render/raster_*.cpp): includes, the
// register accessors of the draw being recorded, small helpers.
#pragma once

#include <dlfcn.h>
#include <x86intrin.h>

#include <bit>
#include <csetjmp>
#include <map>
#include <unordered_set>

#include <magic_enum/magic_enum.hpp>
#include <xxhash.h>

#include "bbport_ce_stats.h"
#include "bbport_free_check.h"
#include "bbport_guest_memory.h"
#include "bbport_sections.h"
#include "bbport_threads.h"
#include "bbport_timeline.h"
#include "bbport_toggles.h"
#include "bbport_write_log.h"
#include "buffers/buffer.h"
#include "buffers/buffer_cache.h"
#include "common/hash.h"
#include "core/emulator_settings.h"
#include "core/memory.h"
#include "cp/command_processor.h"
#include "cp/cp_diagnostics.h"
#include "game_profile.h"
#include "render/gcn_to_vk.h"
#include "render/pipeline_cache.h"
#include "render/rasterizer.h"
#include "render/runtime.h"
#include "render/scheduler.h"
#include "render/draw_census.h"
#include "render/shader_hle.h"
#include "render/vk_button_prompts.h"
#include "render/vk_frame_capture.h"
#include "render/vk_gpu_labels.h"
#include "render/vk_gpu_profiler.h"
#include "render/vk_indirect_guard.h"
#include "render/vk_occlusion.h"
#include "render/vk_timestamps.h"
#include "shader/runtime_info.h"
#include "textures/image_view.h"
#include "textures/texture_cache.h"
#include "upscale/ui_composition.h"
#include "vulkan/instance.h"

namespace Vulkan {

inline const Gcn::Regs& Rasterizer::Regs() const {
    return stage_regs ? *stage_regs : liverpool->regs;
}

inline Gcn::CbDbExtent Rasterizer::CbExtent(u32 index) const {
    if (post_cb_extent != nullptr) {
        return (*post_cb_extent)[index];
    }
    return stage_regs ? W().pipe_cb_extent[index] : liverpool->last_cb_extent[index];
}

inline const Gcn::ComputeProgram& Rasterizer::CsRegs() const {
    return stage_cs ? *stage_cs : liverpool->GetCsRegs();
}

inline Gcn::CbDbExtent Rasterizer::DbExtent() const {
    if (post_db_extent != nullptr) {
        return *post_db_extent;
    }
    return stage_regs ? W().pipe_db_extent : liverpool->last_db_extent;
}

/// Whether the formats are ones the hardware defines (magic_enum::enum_contains from a table:
/// that scans every enumerator, per texture per draw).
/// BB_VERTEX_IN_PLACE (diagnostics): also what draws read of the vertex data bound in place.
inline bool VertexInPlaceDiag() {
    static const bool on = bb_env("BB_VERTEX_IN_PLACE") &&
                           std::strtoull(bb_env("BB_VERTEX_IN_PLACE"), nullptr, 0) != 0;
    return on;
}

inline bool IsKnownFormat(Gcn::DataFormat data_fmt, Gcn::NumberFormat num_fmt) {
    static const auto tables = [] {
        std::pair<std::array<bool, 256>, std::array<bool, 256>> t{};
        for (const auto value : magic_enum::enum_values<Gcn::DataFormat>()) {
            if (static_cast<u32>(value) < 256) {
                t.first[static_cast<u32>(value)] = true;
            }
        }
        for (const auto value : magic_enum::enum_values<Gcn::NumberFormat>()) {
            if (static_cast<u32>(value) < 256) {
                t.second[static_cast<u32>(value)] = true;
            }
        }
        return t;
    }();
    const u32 d = static_cast<u32>(data_fmt), n = static_cast<u32>(num_fmt);
    return d < 256 && n < 256 && tables.first[d] && tables.second[n];
}

/// The draw's vertex/instance base offsets: the registers' index offset and the fetch shader's
/// user-data SGPRs (an indirect draw's base vertex/instance). Shared by DrawRecord and the
/// census/diagnostic paths in raster_census.cpp.
inline std::pair<u32, u32> GetDrawOffsets(
    const Gcn::Regs& regs, const Shader::Info& info,
    const std::optional<const Shader::Gcn::FetchShaderData>& fetch_shader) {
    u32 vertex_offset = regs.index_offset;
    u32 instance_offset = 0;
    if (fetch_shader) {
        if (vertex_offset == 0 && fetch_shader->vertex_offset_sgpr != -1) {
            vertex_offset = info.UserData()[fetch_shader->vertex_offset_sgpr];
        }
        if (fetch_shader->instance_offset_sgpr != -1) {
            instance_offset = info.UserData()[fetch_shader->instance_offset_sgpr];
        }
    }
    return {vertex_offset, instance_offset};
}

/// BB_TIMELINE: the address FlushCaller events are relative to (raster_census.cpp's
/// FlushAnchor; Rasterizer::Flush subtracts it).
u64 FlushAnchorOffset();

/// BB_SKIP_NOOP_DRAWS: a draw that changes nothing (raster_census.cpp).
bool IsNoopDraw(const Gcn::Regs& regs, const GraphicsPipeline* pipeline);

/// The guest memory a draw reads, in its breadcrumb (raster_census.cpp).
void NoteCrumbReads(Breadcrumbs::Crumb& crumb, const GraphicsPipeline* pipeline,
                    const Gcn::Regs& regs, bool is_indexed, u32 index_offset);

/// BB_PASS_LIGHT_VERTEX=memo: the last light draw's resolved vertex streams (raster_bind_stage.cpp)
/// are only valid inside the open pool pass, with its buffers, layout and command segment.
void ResetLightVertexMemo();

/// BB_INPLACE_READ_CHECK=1 (diagnostics): reads the GPU makes of the game's memory when it runs a
/// draw (stage B bindings not copied by stage A), with the tick they run in; a constant RAM dump
/// checks after its waits that none over its bytes is still pending (a missed wait).
namespace InPlaceReads {
bool Enabled();
void Note(VAddr address, u64 size, u64 tick, u64 hash, u32 kind);
void CheckDump(VAddr address, u64 size, const std::function<bool(u64)>& tick_done);
} // namespace InPlaceReads

} // namespace Vulkan
