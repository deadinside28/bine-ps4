// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2, compute slice: BB_SHADER_V2=on (and BB_SHADER_V2_COMPUTE not =0) routes
// a dispatch through a v2 compute module. The module is translated with the dispatch's
// COMPUTE_* state (LocalSize, the TGID SGPRs, the user-data count and the LDS window), and the
// gate accepts only the plan resources the compute binder can rebuild from the user data the way
// the old compute path binds them: V# buffers (also table descriptors), store-only storage
// images, the GDS window, sampled images/samplers, LDS (Workgroup storage, no descriptor) and
// constant tables. Everything else keeps the old pipeline, counted by reason.
#pragma once

#include <span>
#include <vector>

#include "common/types.h"
#include "render/compute_dispatch_cache.h"
#include "render/shader_v2.h"
#include "vulkan/vk_common.h"

namespace Gcn {
struct ComputeProgram;
}

namespace Shader {
struct Profile;
}

namespace Vulkan {

class Instance;
struct PipelineSelection;

namespace ShaderV2Compute {

/// BB_SHADER_V2=on (unless disabled by BB_SHADER_V2_COMPUTE=0 or profile hint): translate the dispatch's program with v2 and,
/// when the plan is bindable, replace the selection's module and descriptor list and give
/// `compute_key` a value distinct from the old pipeline's (so both pipelines live in the cache
/// side by side).
/// A refusal leaves the selection alone; refusals are counted once per program and state.
[[nodiscard]] bool CanMemoizeCompute(const Shader::Info& info,
                                     std::span<const u32> code) noexcept;

/// Builds a compact ComputeSpecWitnessDesc for a V2 compute pipeline's descriptors so
/// ComputePipelineMemo can validate format/image/sampler/paged specializations in O(1).
[[nodiscard]] bool BuildComputeSpecWitness(
    const Shader::Info& info, std::span<const ShaderV2::DescriptorBinding> descriptors,
    DirectCompute::ComputeSpecWitnessDesc& out, const char** out_reason = nullptr) noexcept;

/// Evaluates Shader::IsPagedBuffer for a 4-dword V# sharp (callback for ComputeSpecWitness).
[[nodiscard]] bool IsComputeSharpPaged(const std::array<u32, 4>& sharp_dwords,
                                       u64 pgm_hash) noexcept;

void TryStage(PipelineSelection& selection, const Gcn::ComputeProgram& cs,
              std::span<const u32> code, const Instance& instance,
              const Shader::Profile& profile, u64& compute_key);

/// The dispatch counters and the per-program refusal reasons (the exit summary).
void PrintSummary();

/// BB_SHADER_V2 compute: a module preloaded from the store (pipeline_store_v2.cpp) made
/// available to TryStage, so the first dispatch does not translate it again. The handle stays
/// owned by PipelineCache::v2_modules; ForgetCachedModules drops the borrowed entries before
/// that cache is cleared or rebuilt.
void AdoptCachedModule(u64 pgm_hash, u64 stage_state, vk::ShaderModule module,
                       const std::vector<ShaderV2::DescriptorBinding>& descriptors,
                       u32 subgroup_size, bool auto_wave32);
void ForgetCachedModules();

/// Builds the descriptor binding list for a translated V2 compute plan (shared by startup
/// compute precompilation).
[[nodiscard]] std::vector<ShaderV2::DescriptorBinding> BuildComputeDescriptors(
    const GcnV2::Plan::Plan& plan, u64 paged_buffer_mask, const GcnV2::Ps4Abi::IrProgram* ir);

} // namespace ShaderV2Compute
} // namespace Vulkan
