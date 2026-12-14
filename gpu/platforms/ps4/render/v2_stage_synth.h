// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <array>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "platform/ps4_core_api.h"
#include "render/shader_scan.h"
#include "render/v2_frontend_cache.h"
#include "shader/abi_v2/spec_constants.h"
#include "shader/v2/pipeline.h"
#include "shader/v2/spirv/spirv.h"

namespace Shader {
struct Profile;
} // namespace Shader

namespace Vulkan::ShaderV2 {

/// Canonical 56-dword AbiV2 specialization constants for standard ABGR_32 MRTs with identity
/// swizzle and no number conversion.
/// Returns true when FragmentShader GPL stage libraries still use Vulkan color-export
/// specialization constants (BB_GPL_FS_DYNAMIC_SPEC=0), false when dynamic FS color export is on.
[[nodiscard]] bool ShouldUseFragmentColorSpecConstants() noexcept;

[[nodiscard]] std::array<u32, Shader::AbiV2::SpecConstantCount> IdentityColorSpecConstants();

/// Bitmask (bits 0..7) of color MRT targets exported by `front` (`EXP MRT0..7` with `en != 0`).
[[nodiscard]] u32 SynthesizeFragmentActiveMrtMask(const GcnV2::FrontEnd& front) noexcept;

/// Counts `Shader::Info::buffers` entries discovered from `front.plan` for `RdyStageStateHash`.
[[nodiscard]] u32 CountSynthesizedInfoBuffers(const GcnV2::FrontEnd& front) noexcept;

/// Builds canonical color specialization constants for `active_mrt_mask` using FP16 export
/// (or per-MRT nibbles of `spi_shader_col_format` when `use_col_format_reg` is true).
[[nodiscard]] std::array<u32, Shader::AbiV2::SpecConstantCount> MakeCanonicalMrtColorSpecConstants(
    u32 active_mrt_mask, u32 spi_shader_col_format, bool use_col_format_reg) noexcept;

/// Builds a canonical `GcnV2::Spirv::ReadyInfo` from `profile` and the requested Ready variant
/// flags (`flat_only`, `index_only`, `slim_6mrt`), without consulting any live draw state.
[[nodiscard]] GcnV2::Spirv::ReadyInfo MakeCanonicalReadyInfo(const Shader::Profile& profile,
                                                               bool flat_only = false,
                                                               bool index_only = true,
                                                               bool slim_6mrt = true);

/// Game-agnostic synthesis of `FragmentStageInfo` directly from `GcnV2::FrontEnd` (VINTRP
/// attributes, barycentric source VGPRs, FragCoord/FrontFacing entry VGPRs, Cube/3D image dims).
[[nodiscard]] GcnV2::Spirv::FragmentStageInfo SynthesizeCanonicalFragmentStageInfo(
    const GcnV2::FrontEnd& front, const Shader::Profile& profile,
    const BbShaderScan::PsShaderMeta* ps_meta = nullptr);

/// Game-agnostic synthesis of `VertexStageInfo` directly from `GcnV2::FrontEnd` (entry VGPRs
/// v0..v3, `S_SWAPPC_B64` attribute groups or Gnmx VertexInputSemantic table, and Cube/3D).
[[nodiscard]] GcnV2::Spirv::VertexStageInfo SynthesizeCanonicalVertexStageInfo(
    const GcnV2::FrontEnd& front, const Shader::Profile& profile, bool pulled = false,
    const BbShaderScan::VsShaderMeta* vs_meta = nullptr);

/// Game-agnostic synthesis of `ComputeInfo` directly from `GcnV2::FrontEnd` (Gnmx `CsShaderMeta`
/// registers when available, else canonical {64,1,1} workgroup size, LDS size from shared memory
/// ops, user-data dwords, Cube/3D/atomic image specs).
[[nodiscard]] GcnV2::Spirv::ComputeInfo SynthesizeCanonicalComputeInfo(
    const GcnV2::FrontEnd& front, std::span<const u32> code,
    std::optional<std::array<u32, 3>> num_thread_override = std::nullopt,
    const BbShaderScan::CsShaderMeta* cs_meta = nullptr,
    const Shader::Profile* profile = nullptr, u64 program_hash = 0);

struct CanonicalStageCompileResult {
    bool ok = false;
    std::string reason;
    std::string detail;
    GcnV2::Spirv::Stage stage = GcnV2::Spirv::Stage::Fragment;
    u32 subgroup_size = 64;
    bool requires_wave64 = true;
    std::vector<u32> spirv;
    std::optional<GcnV2::Spirv::VertexStageInfo> vertex_info;
    std::optional<GcnV2::Spirv::FragmentStageInfo> fragment_info;
    std::optional<GcnV2::Spirv::ComputeInfo> compute_info;
    GcnV2::Spirv::ReadyInfo ready_info{};
    GcnV2::Spirv::FloatModes float_modes{};
    std::optional<GcnV2::Translation> translation;
};

/// Synthesizes canonical StageInfo from `front` and compiles a standalone SPIR-V module for
/// `stage` (`Vertex`, `Fragment`, or `Compute`).
[[nodiscard]] CanonicalStageCompileResult TryCompileCanonicalStageSpirv(
    const GcnV2::FrontEnd& front, GcnV2::Spirv::Stage stage, const Shader::Profile& profile,
    const GcnV2::Spirv::ReadyInfo& ready_info, u64 program_hash = 0, u32 subgroup_size = 0,
    std::optional<std::array<u32, 3>> compute_num_thread = std::nullopt,
    const BbShaderScan::VsShaderMeta* vs_meta = nullptr,
    const BbShaderScan::PsShaderMeta* ps_meta = nullptr,
    bool force_clip_disabled = false,
    const BbShaderScan::CsShaderMeta* cs_meta = nullptr);

/// Convenience overload using a `CachedFrontEnd` from `V2FrontEndCache`.
[[nodiscard]] CanonicalStageCompileResult TryCompileCanonicalStageSpirv(
    const CachedFrontEnd& cached, const Shader::Profile& profile,
    const GcnV2::Spirv::ReadyInfo& ready_info,
    std::optional<std::array<u32, 3>> compute_num_thread = std::nullopt,
    const BbShaderScan::VsShaderMeta* vs_meta = nullptr,
    const BbShaderScan::PsShaderMeta* ps_meta = nullptr,
    bool force_clip_disabled = false,
    const BbShaderScan::CsShaderMeta* cs_meta = nullptr);

/// Returns true when `front` is eligible for a second canonical `motion_vectors = true` Ready
/// variant during `ShaderScanner::RunStartupPrecompile`.
[[nodiscard]] bool CanSynthesizeMotionVariant(
    const GcnV2::FrontEnd& front, GcnV2::Spirv::Stage stage,
    const GcnV2::Spirv::VertexStageInfo* canonical_vs,
    const GcnV2::Spirv::FragmentStageInfo* canonical_fs) noexcept;

/// Compiles the `motion_vectors = true` twin of a canonical `Vertex` or `Fragment` program.
[[nodiscard]] CanonicalStageCompileResult TryCompileCanonicalMotionStageSpirv(
    const GcnV2::FrontEnd& front, GcnV2::Spirv::Stage stage, const Shader::Profile& profile,
    const GcnV2::Spirv::ReadyInfo& ready_info, u64 program_hash = 0, u32 subgroup_size = 0,
    const BbShaderScan::VsShaderMeta* vs_meta = nullptr,
    const BbShaderScan::PsShaderMeta* ps_meta = nullptr);

[[nodiscard]] CanonicalStageCompileResult TryCompileCanonicalMotionStageSpirv(
    const CachedFrontEnd& cached, const Shader::Profile& profile,
    const GcnV2::Spirv::ReadyInfo& ready_info,
    const BbShaderScan::VsShaderMeta* vs_meta = nullptr,
    const BbShaderScan::PsShaderMeta* ps_meta = nullptr);

} // namespace Vulkan::ShaderV2
