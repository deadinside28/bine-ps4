// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2: BB_V2_GPU_FLAT_PREP, the compute-side half of the Ready ABI. A compact
// 52-byte push block names the pass constants once and the draw's row with a 4-byte id; a compute
// shader builds that row (flat roots, V# slots, T#/S# bindless indices, user data) from an
// immutable per-pipeline plan, the draw's input record and the same Set 2 tables the graphics
// modules read. The row is device-local memory; the graphics module then reads everything but the
// pass constants from PhysicalStorageBuffer at row_bda.
#pragma once

#include <array>
#include <cstddef>

#include "platform/ps4_core_api.h"
#include "shader/abi_v2/ready.h"

namespace Shader::AbiV2 {

/// The compact push block: 48 bytes pushed once per pass (or when a pass field changes) and the
/// draw's row id at offset 48 (4 bytes, the only per-draw push constant).
struct ReadyCompactPassPush {
    float xoffset = 0.0f;
    float yoffset = 0.0f;
    float xscale = 1.0f;
    float yscale = 1.0f;
    u32 motion_param = 0;
    u32 scene_size = 0;
    u32 zero_bda_lo = 0;
    u32 zero_bda_hi = 0;
    u32 table_epoch = 1;
    u32 table_masks = 0;
    u32 rows_base_bda_lo = 0;
    u32 rows_base_bda_hi = 0;
};
static_assert(sizeof(ReadyCompactPassPush) == 48);
inline constexpr u32 ReadyCompactDrawIdOffset = 48;
inline constexpr u32 ReadyCompactPushBytes = 52;
/// A draw id of this value means "no row": the module keeps the page-table reader and a zero
/// user-data record (the CPU fallback path fills a real row instead, so this is only a guard).
inline constexpr u32 ReadyCompactNoRow = 0xFFFFFFFFu;

/// BB_PASS_PARAMS_BDA: 64-byte pass parameter record stored in the host-visible/device-local
/// PassParamsRing BDA buffer. Carries the exact 12 dwords of ReadyCompactPassPush plus 16 bytes
/// of padding so each slot occupies one 64-byte cache line and can be patched in-place on the
/// GPU thread before executing a recorded secondary command buffer.
struct alignas(64) ReadyCompactPassParamsBda {
    ReadyCompactPassPush pass{};
    std::array<u32, 4> reserved{};
};
static_assert(sizeof(ReadyCompactPassParamsBda) == 64);
static_assert(alignof(ReadyCompactPassParamsBda) == 64);
static_assert(offsetof(ReadyCompactPassParamsBda, pass) == 0);

/// BB_PASS_PARAMS_BDA: 12-byte (3-dword) inline push block so RADV on GFX10.3 keeps all push
/// constants in user SGPRs (inlined_all_push_consts = true, need_upload = false).
/// In SPIR-V this is emitted as { Offset 0: u64 pass_params_bda, Offset 8: u32 draw_id };
/// on the little-endian x86-64 host two u32 halves avoid 8-byte struct tail padding without
/// #pragma pack (preventing -Werror=address-of-packed-member).
struct ReadyInlineCompactPush {
    u32 pass_params_bda_lo = 0;       ///< offset 0..3: low 32 bits of PassParamsRing slot BDA
    u32 pass_params_bda_hi = 0;       ///< offset 4..7: high 32 bits of PassParamsRing slot BDA
    u32 draw_id = ReadyCompactNoRow;  ///< offset 8..11: per-draw ReadyGpuDrawRow index

    constexpr void SetPassParamsBda(u64 bda) noexcept {
        pass_params_bda_lo = u32(bda);
        pass_params_bda_hi = u32(bda >> 32);
    }
    [[nodiscard]] constexpr u64 PassParamsBda() const noexcept {
        return u64(pass_params_bda_lo) | (u64(pass_params_bda_hi) << 32);
    }
};
static_assert(sizeof(ReadyInlineCompactPush) == 12);
static_assert(alignof(ReadyInlineCompactPush) == 4);
static_assert(offsetof(ReadyInlineCompactPush, pass_params_bda_lo) == 0);
static_assert(offsetof(ReadyInlineCompactPush, draw_id) == 8);
inline constexpr u32 ReadyInlineCompactPassBdaOffset = 0;
inline constexpr u32 ReadyInlineCompactDrawIdOffset = 8;
inline constexpr u32 ReadyInlineCompactPushBytes = 12;

using UserClipPlanes = std::array<std::array<u32, 4>, 6>;

inline constexpr u32 ReadyPsExtIndexCount = 8u; ///< PS extended ordinals 8..15
inline constexpr u32 ReadyPsExtIndexWords = ReadyPsExtIndexCount / 2u; ///< 4 u32 = 8 u16

/// One device-local row of a single-stage Ready draw, 64-byte aligned. The first 512 bytes are
/// ReadyFlatArgs, so the existing flat-root/typed readers address it unchanged; the user data and
/// the packed T#/S# indices follow it.
struct alignas(64) ReadyGpuDrawRow {
    ReadyFlatArgs flat{};
    std::array<u32, 16> vs_ud{};
    std::array<u32, 16> ps_ud{};
    std::array<u32, ReadyIndexWords> image_index{};
    std::array<u32, ReadyIndexWords> sampler_index{};
    /// BB_V2_READY_TYPED_HW: the pulled vertex attributes' V#s and resolved base addresses.
    std::array<ReadyFlatPullAttr, ReadyFlatPullAttrCount> pull{};
    /// BB_GAME_VK_DIRECT_MOTION_DYNAMIC: per-draw object motion parameter (0: static/off).
    u32 motion_param = 0;
    std::array<u32, 3> pad_ps_ext_align{};
    /// BB_V2_READY_PS_EXT_INDICES: packed u16 fragment image/sampler indices for ordinals 8..15
    /// (packed as two indices per word).
    std::array<u32, ReadyPsExtIndexWords> ps_image_index_ext{};
    std::array<u32, ReadyPsExtIndexWords> ps_sampler_index_ext{};
    UserClipPlanes clip_planes{};
};
static_assert(offsetof(ReadyGpuDrawRow, vs_ud) == sizeof(ReadyFlatArgs));
static_assert(offsetof(ReadyGpuDrawRow, ps_ud) == sizeof(ReadyFlatArgs) + 64);
static_assert(offsetof(ReadyGpuDrawRow, image_index) == sizeof(ReadyFlatArgs) + 128);
static_assert(offsetof(ReadyGpuDrawRow, sampler_index) == sizeof(ReadyFlatArgs) + 160);
static_assert(offsetof(ReadyGpuDrawRow, pull) == 704);
static_assert(offsetof(ReadyGpuDrawRow, motion_param) == 960);
static_assert(offsetof(ReadyGpuDrawRow, ps_image_index_ext) == 976);
static_assert(offsetof(ReadyGpuDrawRow, ps_sampler_index_ext) == 992);
static_assert(offsetof(ReadyGpuDrawRow, clip_planes) == 1008);
static_assert(sizeof(ReadyGpuDrawRow) == 1152);
static_assert(sizeof(ReadyGpuDrawRow) == ReadyGpuDrawRowSize);
static_assert((sizeof(ReadyGpuDrawRow) % 64) == 0);
inline constexpr u32 ReadyFlatPullAttrRowOffsetSingle = offsetof(ReadyGpuDrawRow, pull);

/// The same row for BB_V2_READY_GEOM_TESS: base ReadyGpuDrawRow (0..1152) keeps identical
/// offsets for VS/PS fields so single-stage and multistage FS share the exact same SPIR-V,
/// followed by the 3 aux stage blocks (1152..2304).
struct alignas(64) ReadyGpuMultiDrawRow {
    ReadyFlatArgs flat{};
    std::array<u32, 16> vs_ud{};
    std::array<u32, 16> ps_ud{};
    std::array<u32, ReadyIndexWords> image_index{};
    std::array<u32, ReadyIndexWords> sampler_index{};
    /// BB_V2_READY_TYPED_HW: unused by a multistage (never pulled) pair; kept so one row stride
    /// covers both forms and the prep shader can write the array unconditionally.
    std::array<ReadyFlatPullAttr, ReadyFlatPullAttrCount> pull{};
    /// BB_GAME_VK_DIRECT_MOTION_DYNAMIC: per-draw object motion parameter (0: static/off).
    u32 motion_param = 0;
    std::array<u32, 3> pad_ps_ext_align{};
    std::array<u32, ReadyPsExtIndexWords> ps_image_index_ext{};
    std::array<u32, ReadyPsExtIndexWords> ps_sampler_index_ext{};
    UserClipPlanes clip_planes{};
    std::array<ReadyAuxStageArgs, 3> aux{};
};
static_assert(offsetof(ReadyGpuMultiDrawRow, vs_ud) == offsetof(ReadyGpuDrawRow, vs_ud));
static_assert(offsetof(ReadyGpuMultiDrawRow, ps_ud) == offsetof(ReadyGpuDrawRow, ps_ud));
static_assert(offsetof(ReadyGpuMultiDrawRow, image_index) == offsetof(ReadyGpuDrawRow, image_index));
static_assert(offsetof(ReadyGpuMultiDrawRow, sampler_index) == offsetof(ReadyGpuDrawRow, sampler_index));
static_assert(offsetof(ReadyGpuMultiDrawRow, pull) == offsetof(ReadyGpuDrawRow, pull));
static_assert(offsetof(ReadyGpuMultiDrawRow, motion_param) == offsetof(ReadyGpuDrawRow, motion_param));
static_assert(offsetof(ReadyGpuMultiDrawRow, ps_image_index_ext) ==
              offsetof(ReadyGpuDrawRow, ps_image_index_ext));
static_assert(offsetof(ReadyGpuMultiDrawRow, ps_sampler_index_ext) ==
              offsetof(ReadyGpuDrawRow, ps_sampler_index_ext));
static_assert(offsetof(ReadyGpuMultiDrawRow, clip_planes) == offsetof(ReadyGpuDrawRow, clip_planes));
static_assert(offsetof(ReadyGpuMultiDrawRow, aux) == sizeof(ReadyGpuDrawRow));
static_assert(sizeof(ReadyGpuMultiDrawRow) == 2304);
static_assert((sizeof(ReadyGpuMultiDrawRow) % 64) == 0);
inline constexpr u32 ReadyFlatPullAttrRowOffsetMulti = offsetof(ReadyGpuMultiDrawRow, pull);

[[nodiscard]] constexpr u32 ReadyFlatPullAttrRowOffset(bool multistage) noexcept {
    return multistage ? ReadyFlatPullAttrRowOffsetMulti : ReadyFlatPullAttrRowOffsetSingle;
}

[[nodiscard]] constexpr u32 ReadyGpuRowExtOffset(bool multistage) noexcept {
    return multistage ? u32(sizeof(ReadyGpuMultiDrawRow)) : u32(sizeof(ReadyGpuDrawRow));
}
[[nodiscard]] constexpr u32 ReadyGpuRowBytes(bool multistage, bool nested_srt = false) noexcept {
    return ReadyGpuRowExtOffset(multistage) + (nested_srt ? u32(sizeof(ReadyFlatExtArgs)) : 0u);
}
[[nodiscard]] constexpr u32 ReadyGpuRowVsUdOffset(bool multistage) noexcept {
    return multistage ? u32(offsetof(ReadyGpuMultiDrawRow, vs_ud))
                      : u32(offsetof(ReadyGpuDrawRow, vs_ud));
}
[[nodiscard]] constexpr u32 ReadyGpuRowPsUdOffset(bool multistage) noexcept {
    return multistage ? u32(offsetof(ReadyGpuMultiDrawRow, ps_ud))
                      : u32(offsetof(ReadyGpuDrawRow, ps_ud));
}
[[nodiscard]] constexpr u32 ReadyGpuRowImageIndexOffset(bool multistage) noexcept {
    return multistage ? u32(offsetof(ReadyGpuMultiDrawRow, image_index))
                      : u32(offsetof(ReadyGpuDrawRow, image_index));
}
[[nodiscard]] constexpr u32 ReadyGpuRowSamplerIndexOffset(bool multistage) noexcept {
    return multistage ? u32(offsetof(ReadyGpuMultiDrawRow, sampler_index))
                      : u32(offsetof(ReadyGpuDrawRow, sampler_index));
}
[[nodiscard]] constexpr u32 ReadyGpuRowClipPlanesOffset(bool multistage) noexcept {
    return multistage ? u32(offsetof(ReadyGpuMultiDrawRow, clip_planes))
                      : u32(offsetof(ReadyGpuDrawRow, clip_planes));
}

[[nodiscard]] constexpr u32 ReadyGpuRowMotionParamOffset(bool multistage) noexcept {
    return multistage ? u32(offsetof(ReadyGpuMultiDrawRow, motion_param))
                      : u32(offsetof(ReadyGpuDrawRow, motion_param));
}
[[nodiscard]] constexpr u32 ReadyGpuRowPsImageIndexExtOffset(bool multistage) noexcept {
    return multistage ? u32(offsetof(ReadyGpuMultiDrawRow, ps_image_index_ext))
                      : u32(offsetof(ReadyGpuDrawRow, ps_image_index_ext));
}
[[nodiscard]] constexpr u32 ReadyGpuRowPsSamplerIndexExtOffset(bool multistage) noexcept {
    return multistage ? u32(offsetof(ReadyGpuMultiDrawRow, ps_sampler_index_ext))
                      : u32(offsetof(ReadyGpuDrawRow, ps_sampler_index_ext));
}

/// The plan's descriptor resolve recipe: exactly the fields render/v2_bind_tables.cpp reads, so
/// the compute shader resolves a V#/T#/S# from the draw's user data and the guest table the same
/// way the recording CPU does.
inline constexpr u32 ReadyGpuPrepResolveWords = 8;
struct ReadyGpuPrepResolve {
    u32 dwords = 0;
    u32 table_mask = 0;
    std::array<u32, ReadyGpuPrepResolveWords> source{};
    std::array<u32, ReadyGpuPrepResolveWords> immediate{};
    std::array<u32, ReadyGpuPrepResolveWords> table_offset{};
};
static_assert(sizeof(ReadyGpuPrepResolve) ==
              2 * sizeof(u32) + 3 * ReadyGpuPrepResolveWords * sizeof(u32));

struct ReadyGpuPrepVSharp {
    u32 slot = 0;
    ReadyGpuPrepResolve resolve{};
};
static_assert(sizeof(ReadyGpuPrepVSharp) == sizeof(u32) + sizeof(ReadyGpuPrepResolve));

/// One T#/S# the stage reads through the Set 2 hash: the plan bakes the module's spec key, the
/// compute shader hashes the live sharp with it and walks the 8-way bucket.
inline constexpr u32 ReadyGpuPrepIndexApplySceneMipBias = 1u << 0;
inline constexpr u32 ReadyGpuPrepIndexForceDegamma = 1u << 1;
inline constexpr u32 ReadyGpuPrepIndexSampler = 1u << 2;
struct ReadyGpuPrepIndexSlot {
    u32 ordinal = 0;
    u32 spec_key = 0;
    u32 flags = 0;
    u32 pad = 0;
    ReadyGpuPrepResolve resolve{};
};
static_assert(sizeof(ReadyGpuPrepIndexSlot) == 4 * sizeof(u32) + sizeof(ReadyGpuPrepResolve));

inline constexpr u32 ReadyGpuPrepPlanVersion = 2;
inline constexpr u32 ReadyGpuPrepPlanMultistage = 1u << 0;
/// BB_V2_READY_TYPED_HW: the prep resolves the VS's pulled attributes (ReadyGpuPrepPull) and
/// keeps V# element spans to a bounded prefix instead of refusing a large or non-contiguous V#.
inline constexpr u32 ReadyGpuPrepPlanTypedHw = 1u << 1;
/// BB_V2_READY_NESTED_SRT: the prep resolves 2nd-level nested SRTs and V# slots 8..15.
inline constexpr u32 ReadyGpuPrepPlanNestedSrt = 1u << 2;
/// The contiguous prefix the prep (and the CPU row) resolves for one V# / pulled attribute.
/// Reads past it keep the page-table reader; a small window keeps the prep's page walk bounded.
inline constexpr u32 ReadyGpuPrepTypedHwPrefixBytes = 1u << 20;
inline constexpr u32 ReadyGpuPrepMaxStages = 5; ///< VS, FS, HS, DS, GS
inline constexpr u32 ReadyGpuPrepMaxVSharp = 8;
inline constexpr u32 ReadyGpuPrepMaxIndices = 8;
inline constexpr u32 ReadyGpuPrepMaxPulled = ReadyFlatPullAttrCount;

/// BB_V2_READY_TYPED_HW: one pulled attribute's V# source. The compute shader reads the V#
/// words through the page table at vs_ud[sgpr_base] + dword_offset * 4 for the draw's vertex
/// stage and writes the ReadyFlatPullAttr entry.
struct ReadyGpuPrepPullAttr {
    u32 sgpr_base = 0;
    u32 dword_offset = 0;
};
static_assert(sizeof(ReadyGpuPrepPullAttr) == 8);

/// One stage's immutable slice of the plan. `aux_slot` is ReadyAuxSlot* for HS/DS/GS (their
/// arguments live in ReadyMultiStageFlatArgs) and 0xFFFFFFFF for the VS/FS main stages.
struct ReadyGpuPrepStage {
    u32 root_mask = 0;
    u32 aux_slot = 0xFFFFFFFFu;
    std::array<u32, ReadyFlatRootsPerStage> root_bytes{};
    u32 vsharp_count = 0;
    std::array<ReadyGpuPrepVSharp, ReadyGpuPrepMaxVSharp> vsharp{};
    u32 image_count = 0;
    std::array<ReadyGpuPrepIndexSlot, ReadyGpuPrepMaxIndices> images{};
    u32 sampler_count = 0;
    std::array<ReadyGpuPrepIndexSlot, ReadyGpuPrepMaxIndices> samplers{};
};
static_assert(offsetof(ReadyGpuPrepStage, root_bytes) == 8);
static_assert(offsetof(ReadyGpuPrepStage, vsharp_count) == 72);
static_assert(offsetof(ReadyGpuPrepStage, vsharp) == 76);
static_assert(offsetof(ReadyGpuPrepStage, images) == 76 + ReadyGpuPrepMaxVSharp * sizeof(ReadyGpuPrepVSharp) + 4);
static_assert(sizeof(ReadyGpuPrepStage) < 4096);

/// BB_V2_READY_TYPED_HW: the vertex stage's pulled attributes, already resolved to the V#'s
/// table location by the CPU (the plan is immutable per pipeline).
struct ReadyGpuPrepPull {
    u32 count = 0;
    u32 stage = 0xFFFFFFFFu; ///< u32(Shader::SwStage::Vertex) when the pair is pulled
    std::array<ReadyGpuPrepPullAttr, ReadyGpuPrepMaxPulled> attr{};
};
static_assert(sizeof(ReadyGpuPrepPull) == 2 * sizeof(u32) + ReadyGpuPrepMaxPulled * 2 * sizeof(u32));

/// BB_V2_READY_NESTED_SRT: per-stage 2nd-level SRT pointer metadata and extra V# slots (8..15).
struct ReadyGpuPrepNestedSrtEntry {
    u32 root = 0;
    u32 ptr_offset = 0;
    u32 bytes = 0;
};
static_assert(sizeof(ReadyGpuPrepNestedSrtEntry) == 12);

struct ReadyGpuPrepNestedDesc {
    u32 nested_mask = 0;
    std::array<u32, ReadyGpuPrepResolveWords> ptr_offset{};
};
static_assert(sizeof(ReadyGpuPrepNestedDesc) == 36);

struct ReadyGpuPrepStageExt {
    u32 vsharp_ext_count = 0;
    u32 nested_srt_count = 0;
    std::array<ReadyGpuPrepVSharp, ReadyFlatVSharpExtSlots> vsharp_ext{};
    std::array<ReadyGpuPrepNestedSrtEntry, ReadyFlatNestedSrtSlots> nested_srt{};
    std::array<ReadyGpuPrepNestedDesc, ReadyFlatTotalVSharpSlots> vsharp_nested{};
    std::array<ReadyGpuPrepNestedDesc, ReadyGpuPrepMaxIndices> image_nested{};
    std::array<ReadyGpuPrepNestedDesc, ReadyGpuPrepMaxIndices> sampler_nested{};
};
static_assert(sizeof(ReadyGpuPrepStageExt) == 2120);

/// BB_V2_READY_PS_EXT_INDICES: fragment image/sampler resolve slots for ordinals 8..15.
struct ReadyGpuPrepPsExtIndices {
    u32 image_count = 0;
    u32 sampler_count = 0;
    std::array<ReadyGpuPrepIndexSlot, ReadyPsExtIndexCount> images{};
    std::array<ReadyGpuPrepIndexSlot, ReadyPsExtIndexCount> samplers{};
    std::array<ReadyGpuPrepNestedDesc, ReadyPsExtIndexCount> image_nested{};
    std::array<ReadyGpuPrepNestedDesc, ReadyPsExtIndexCount> sampler_nested{};
};
static_assert(sizeof(ReadyGpuPrepPsExtIndices) == 2504);

/// The whole plan. Plans live in one persistent host-visible buffer at a fixed 24 KiB stride so
/// a plan id is an array index the compute shader can scale without a table.
struct alignas(64) ReadyGpuPrepPlan {
    u32 version = ReadyGpuPrepPlanVersion;
    u32 flags = 0;
    u32 row_stride = sizeof(ReadyGpuDrawRow);
    u32 stage_mask = 0; ///< bits u32(Shader::SwStage) of the stages the plan fills
    std::array<ReadyGpuPrepStage, ReadyGpuPrepMaxStages> stages{};
    ReadyGpuPrepPull pull{};
    /// BB_V2_READY_NESTED_SRT: [0] = Vertex, [1] = Fragment.
    std::array<ReadyGpuPrepStageExt, 2> ext{};
    /// BB_V2_READY_PS_EXT_INDICES: Fragment ordinals 8..15.
    ReadyGpuPrepPsExtIndices ps_ext_indices{};
};
static_assert(sizeof(ReadyGpuPrepPlan) <= 24576);
static_assert(offsetof(ReadyGpuPrepPlan, ext) == 14428);
static_assert(offsetof(ReadyGpuPrepPlan, ps_ext_indices) == 18668);
inline constexpr u32 ReadyGpuPrepPlanStride = 24576;

/// Offsets the compute shader mirrors with layout(offset): the plan's stage array and the row's
/// image/sampler halves. Everything else is reached through the named structs.
inline constexpr u32 ReadyGpuPrepStagesOffset = offsetof(ReadyGpuPrepPlan, stages);
inline constexpr u32 ReadyGpuPrepStageStride = sizeof(ReadyGpuPrepStage);
inline constexpr u32 ReadyGpuPrepResolveStride = sizeof(ReadyGpuPrepResolve);
inline constexpr u32 ReadyGpuPrepVSharpStride = sizeof(ReadyGpuPrepVSharp);
inline constexpr u32 ReadyGpuPrepIndexSlotStride = sizeof(ReadyGpuPrepIndexSlot);
static_assert(ReadyGpuPrepResolveStride == 104);
static_assert(ReadyGpuPrepVSharpStride == 108);
static_assert(ReadyGpuPrepIndexSlotStride == 120);
static_assert(ReadyGpuPrepStageStride == 2868);
static_assert(ReadyGpuPrepStagesOffset == 16);
static_assert(offsetof(ReadyGpuPrepStage, vsharp) == 76);
static_assert(offsetof(ReadyGpuPrepStage, images) == 944);
static_assert(offsetof(ReadyGpuPrepStage, samplers) == 1908);
/// The pull block follows the five stage slices the compute shader mirrors word by word.
inline constexpr u32 ReadyGpuPrepPullOffset =
    ReadyGpuPrepStagesOffset + ReadyGpuPrepMaxStages * ReadyGpuPrepStageStride;
inline constexpr u32 ReadyGpuPrepPullStride = sizeof(ReadyGpuPrepPullAttr);
static_assert(ReadyGpuPrepPullOffset == 14356);
static_assert(ReadyGpuPrepPullOffset % sizeof(u32) == 0);

/// One draw's compute input, written to a host-visible ring. The row id is the index into the
/// pass's row buffer; the plan id is the pipeline's immutable plan.
inline constexpr u32 ReadyGpuPrepInputVerify = 1u << 0;
inline constexpr u32 ReadyGpuPrepInputClipPlanes = 1u << 1;
// D1 selects the destination arena before dispatch. Both arenas can carry clip payloads
// (including fragment export words), so the routing bit must be independent of them.
inline constexpr u32 ReadyGpuPrepInputMultistage = 1u << 2;
static_assert((ReadyGpuPrepInputMultistage &
               (ReadyGpuPrepInputVerify | ReadyGpuPrepInputClipPlanes)) == 0);
struct alignas(64) ReadyGpuPrepInput {
    u32 plan_id = 0;
    u32 flags = 0;
    u32 table_epoch = 1;
    u32 table_masks = 0;
    u32 page_shift = 0;
    u32 row_id = 0;
    u32 aux_stage_mask = 0;
    u32 motion_param = 0;
    std::array<u32, 16> vs_ud{};
    std::array<u32, 16> ps_ud{};
    std::array<std::array<u32, 16>, ReadyAuxStageCount> aux_ud{};
    /// BB_V2_GPU_FLAT_PREP=verify: the BDA of the CPU reference row (0 when not verifying).
    u32 verify_row_bda_lo = 0;
    u32 verify_row_bda_hi = 0;
    /// BB_V2_READY_CE_RING: BDA of ReadyGpuPrepCeOverrides (0 when no CE root is redirected).
    u32 ce_override_bda_lo = 0;
    u32 ce_override_bda_hi = 0;
    UserClipPlanes clip_planes{};
};
static_assert(offsetof(ReadyGpuPrepInput, motion_param) == 28);
static_assert(offsetof(ReadyGpuPrepInput, ce_override_bda_lo) == 90 * sizeof(u32));
static_assert(offsetof(ReadyGpuPrepInput, ce_override_bda_hi) == 91 * sizeof(u32));
static_assert(offsetof(ReadyGpuPrepInput, clip_planes) == 92 * sizeof(u32));
static_assert(sizeof(ReadyGpuPrepInput) == 512);
static_assert((sizeof(ReadyGpuPrepInput) % 64) == 0);

/// BB_V2_READY_CE_RING: per-draw list of constant-only roots redirected to CE snapshot BDAs.
/// Each byte k in keys[0..1] packs (stage << 4) | root.
struct alignas(64) ReadyGpuPrepCeOverrides {
    u32 count = 0;
    u32 pad = 0;
    u32 keys[2]{};
    u64 bda[6]{};
};
static_assert(sizeof(ReadyGpuPrepCeOverrides) == 64);
static_assert(offsetof(ReadyGpuPrepCeOverrides, keys) == 8);
static_assert(offsetof(ReadyGpuPrepCeOverrides, bda) == 16);

/// The compute pipeline's push block: the three base addresses of the rings/plans/rows and the
/// number of invocations the caller dispatched. A non-zero `slot_list_bda` names a packed list of
/// slot indices: invocation `gid` reads `slot_list_bda[gid]` instead of `first_input + gid`, so a
/// wave with gaps between its runs still costs one dispatch.
struct ReadyGpuPrepDispatchPush {
    u32 input_bda_lo = 0;
    u32 input_bda_hi = 0;
    u32 plan_bda_lo = 0;
    u32 plan_bda_hi = 0;
    u32 rows_bda_lo = 0;
    u32 rows_bda_hi = 0;
    u32 num_draws = 0;
    u32 first_input = 0;
    u32 slot_list_bda_lo = 0;
    u32 slot_list_bda_hi = 0;
    // Physical storage buffer references have no implicit descriptor bounds.
    u32 input_capacity = 0;
    u32 plan_capacity = 0;
    u32 row_capacity = 0;
    u32 row_stride = 0;
};
static_assert(offsetof(ReadyGpuPrepDispatchPush, input_capacity) == 40);
static_assert(sizeof(ReadyGpuPrepDispatchPush) == 56);

/// The verify control buffer (host-cached): the compute shader counts rows that disagree with
/// the CPU reference row, and the last mismatch's draw id.
inline constexpr u32 ReadyGpuPrepControlDwords = 12;
struct ReadyGpuPrepControl {
    u32 mismatch_count = 0; ///< word 0: atomicAdd on a word/value disagreement
    u32 checked_count = 0;  ///< word 1: rows compared
    u32 last_row_id = 0;    ///< word 2
    u32 last_word = 0;      ///< word 3: first disagreeing dword
    u32 expected = 0;       ///< word 4
    u32 actual = 0;         ///< word 5
    u32 reserved[2]{}; ///< word 6: verify-flagged invocations, word 7: those with a reference
    u32 first_stage_mask = 0;
    u32 first_row_stride = 0;
    u32 first_input_ps2 = 0;
    u32 ps2_only_count = 0; ///< rows differing only at PS user data[2]
};
static_assert(sizeof(ReadyGpuPrepControl) == ReadyGpuPrepControlDwords * sizeof(u32));

} // namespace Shader::AbiV2
