// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_GAME_VK_DIRECT: deterministic pipeline and pass state derived from Gcn::Regs alone. The
// game's own GX threads and the GPU thread both call these; nothing here reads a cache, takes a
// lock or records a command, so an answer is a pure function of the register file.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <span>

#include "common/types.h"
#include "gcn/regs.h"
#include "render/gcn_to_vk.h"
#include "render/pipeline_rendering_formats.h"
#include "shader/runtime_info.h"
#include "shim/bb_env.h"
#include "vulkan/vk_common.h"

namespace Vulkan {

class Instance;

namespace GameVkDirect {

/// The register words a recorded secondary's fixed state depends on: everything HashStatics,
/// HashInheritedPassState, HashDynamicBaseState, EmitDynamicState, FillPassTransform and
/// BuildFormatsFromRegsImpl read, plus a few hardware holes between them. `last` is exclusive.
/// Copying only these ranges keeps a pipeline's seed snapshot at ~1.7 KiB.
struct SnapshotRange {
    u32 first;
    u32 last;
};
inline constexpr std::array<SnapshotRange, 22> kSnapshotRanges{{
    {0xA000, 0xA00E}, ///< DB_RENDER_CONTROL..PA_SC_SCREEN_SCISSOR
    {0xA010, 0xA018}, ///< DB_Z_INFO..DB_DEPTH_SLICE
    {0xA080, 0xA083}, ///< PA_SC_WINDOW_OFFSET..PA_SC_WINDOW_SCISSOR_BR
    {0xA08E, 0xA092}, ///< CB_TARGET_MASK..PA_SC_GENERIC_SCISSOR_BR
    {0xA094, 0xA0D4}, ///< PA_SC_VPORT_SCISSOR_0_TL..PA_SC_VPORT_ZMAX_15
    {0xA103, 0xA104}, ///< VGT_MULTI_PRIM_IB_RESET_INDX
    {0xA105, 0xA10E}, ///< CB_BLEND_RED..DB_STENCILREFMASK_BF
    {0xA10F, 0xA16F}, ///< PA_CL_VPORT_XSCALE_0..PA_CL_VPORT_ZOFFSET_15
    {0xA16F, 0xA187}, ///< PA_CL_UCP_0_X..PA_CL_UCP_5_W: the user clip planes (module content)
    {0xA191, 0xA1B9}, ///< SPI_PS_INPUT_CNTL_0..SPI_BARYC_CNTL: the fragment inputs (module)
    {0xA1C3, 0xA1C6}, ///< SPI_SHADER_POS_FORMAT, SPI_SHADER_Z_FORMAT, SPI_SHADER_COL_FORMAT
    {0xA1E0, 0xA1E8}, ///< CB_BLEND0_CONTROL..CB_BLEND7_CONTROL
    {0xA200, 0xA208}, ///< DB_DEPTH_CONTROL..PA_CL_VS_OUT_CNTL
    {0xA282, 0xA283}, ///< PA_SU_LINE_CNTL
    {0xA292, 0xA293}, ///< PA_SC_MODE_CNTL_0
    {0xA2A5, 0xA2A6}, ///< VGT_MULTI_PRIM_IB_RESET_EN
    {0xA2A8, 0xA2AA}, ///< VGT_INSTANCE_STEP_RATE_0/1: the pulled instance step (module content)
    {0xA2D5, 0xA2D7}, ///< VGT_SHADER_STAGES_EN, VGT_LS_HS_CONFIG
    {0xA2DF, 0xA2E4}, ///< PA_SU_POLY_OFFSET_DB_FMT_CNTL..BACK_OFFSET
    {0xA2F8, 0xA2F9}, ///< PA_SC_AA_CONFIG: the sample count the coverage inputs select
    {0xA318, 0xA390}, ///< CB_COLOR0_BASE..CB_COLOR7_*: targets and their views
    {0xC242, 0xC243}, ///< VGT_PRIMITIVE_TYPE
}};

[[nodiscard]] constexpr u32 SnapshotTotalWords() noexcept {
    u32 total = 0;
    for (const SnapshotRange& range : kSnapshotRanges) {
        total += range.last - range.first;
    }
    return total;
}
inline constexpr u32 kSnapshotTotalWords = SnapshotTotalWords();

inline constexpr u32 kSnapshotTableBegin = 0xA000u;
inline constexpr u32 kSnapshotTableEnd = 0xC243u;

[[nodiscard]] consteval std::array<s16, kSnapshotTableEnd - kSnapshotTableBegin>
BuildSnapshotSlotTable() noexcept {
    std::array<s16, kSnapshotTableEnd - kSnapshotTableBegin> table{};
    for (s16& slot : table) {
        slot = -1;
    }
    u32 base = 0;
    for (const SnapshotRange& range : kSnapshotRanges) {
        for (u32 w = range.first; w < range.last; ++w) {
            table[w - kSnapshotTableBegin] = s16(base + (w - range.first));
        }
        base += range.last - range.first;
    }
    return table;
}

/// O(1) lookup table in .rodata mapping [0xA000, 0xC243) -> packed snapshot slot (or -1).
inline constexpr std::array<s16, kSnapshotTableEnd - kSnapshotTableBegin> kSnapshotSlotTable =
    BuildSnapshotSlotTable();

/// The exact words are packed range after range; `-1` when a word is not part of a snapshot.
[[nodiscard]] constexpr s32 SnapshotSlotForWord(u32 word) noexcept {
    if (word >= kSnapshotTableBegin && word < kSnapshotTableEnd) {
        return s32(kSnapshotSlotTable[word - kSnapshotTableBegin]);
    }
    return -1;
}

[[nodiscard]] constexpr bool InSnapshotRanges(u32 word) noexcept {
    return SnapshotSlotForWord(word) >= 0;
}

/// Bitmask of the bits in `word` that affect Path B pipeline selection, static state hashing, or
/// motion eligibility. Words outside static pipeline state (purely dynamic state like cull, depth
/// control, stencil ref, viewport/scissor, depth bounds, blend constants) return 0 so changing them
/// does not invalidate static seed/draw caches.
[[nodiscard]] constexpr u32 StaticSeedWordMask(u32 word, bool mask_statics = true,
                                             bool statics_ext = false,
                                             bool dyn_clip_space = false,
                                             bool dyn_depth_clip = false,
                                             bool dyn_depth_clamp = false,
                                             bool dyn_tmask = false) noexcept {
    if (!InSnapshotRanges(word)) {
        return 0u;
    }
    switch (word) {
    case 0xA205: // PA_SU_SC_MODE_CNTL: PolyMode (bits 3..7) + provoking_vtx_last (bit 19)
        return mask_statics ? 0x000800F8u : ~0u;
    case 0xA204: // PA_CL_CLIP_CNTL: user_clip_plane_enable (0..5), clip_disable (16), clip_space (19), ZclipEnable (26..27)
        if (statics_ext) {
            u32 mask = 0x0000003Fu;
            if (!dyn_clip_space) {
                mask |= 0x00080000u;
            }
            if (!dyn_depth_clip) {
                mask |= 0x0C000000u;
            }
            return mask;
        }
        return mask_statics ? 0x0C09003Fu : ~0u;
    case 0xA003: // DB_RENDER_OVERRIDE: disable_viewport_clamp (bit 17)
        if (statics_ext) {
            return dyn_depth_clamp ? 0u : 0x00020000u;
        }
        return mask_statics ? 0x00020000u : ~0u;
    case 0xA202: // CB_COLOR_CONTROL: degamma_enable (3), mode (4..6), rop3 (16..23)
        if (statics_ext) {
            return 0x00FF0070u;
        }
        return mask_statics ? 0x00FF0078u : ~0u;
    case 0xA2D6: // VGT_LS_HS_CONFIG: num_patches + hs_input_cp + hs_output_cp (bits 0..19)
        return mask_statics ? 0x000FFFFFu : ~0u;
    case 0xA010: // DB_Z_INFO: format (0..1) + num_samples (2..3)
    case 0xA011: // DB_STENCIL_INFO: format (0..3)
        return statics_ext ? 0x0000000Fu : ~0u;
    case 0xA08E: // CB_TARGET_MASK (dynamic via vkCmdSetColorWriteMaskEXT when dyn_tmask is active)
        return dyn_tmask ? 0u : ~0u;
    case 0xA2D5: // VGT_SHADER_STAGES_EN
    case 0xC242: // VGT_PRIMITIVE_TYPE
    case 0xA203: // DB_SHADER_CONTROL
    case 0xA08F: // CB_SHADER_MASK
    case 0xA1C3: // SPI_SHADER_POS_FORMAT
    case 0xA1C4: // SPI_SHADER_Z_FORMAT
    case 0xA1C5: // SPI_SHADER_COL_FORMAT
    case 0xA207: // PA_CL_VS_OUT_CNTL
    case 0xA2A8: // VGT_INSTANCE_STEP_RATE_0
    case 0xA2A9: // VGT_INSTANCE_STEP_RATE_1
    case 0xA2F8: // PA_SC_AA_CONFIG
    case 0xA012: // DB_Z_READ_BASE
    case 0xA013: // DB_STENCIL_READ_BASE
        return ~0u;
    default:
        break;
    }
    if ((word >= 0xA16F && word < 0xA187) || // PA_CL_UCP_0_X..PA_CL_UCP_5_W
        (word >= 0xA191 && word < 0xA1B9) || // SPI_PS_INPUT_CNTL_0..SPI_BARYC_CNTL
        (word >= 0xA1E0 && word < 0xA1E8)) { // CB_BLEND0_CONTROL..CB_BLEND7_CONTROL
        return ~0u;
    }
    if (word >= 0xA318 && word < 0xA390) { // CB_COLOR0..7: base (+0), info (+4), attrib (+5)
        const u32 off = (word - 0xA318) % 15;
        if (off == 5 && statics_ext) {
            return 0x0001F000u; // num_samples_log2 (12..14) + num_fragments_log2 (15..16)
        }
        return (off == 0 || off == 4 || off == 5) ? ~0u : 0u;
    }
    return 0u;
}

/// A pipeline's fixed register state as the six state functions above read it. A sliced DCB
/// seeds a secondary from this and overlays the words its own slice wrote.
struct PipelineRegSnapshot {
    std::array<u32, kSnapshotTotalWords> words{};
};

void CaptureRegSnapshot(const Gcn::Regs& regs, PipelineRegSnapshot& out) noexcept;
/// Writes every snapshot range into `dst`; words outside the ranges keep whatever `dst` had.
void ApplyRegSnapshot(const PipelineRegSnapshot& snap, Gcn::Regs& dst) noexcept;
/// Extracts PA_CL_CLIP_CNTL.clip_space (0xA204 bit 19: 0 = [-1,1], 1 = [0,1]) from a snapshot.
[[nodiscard]] u8 SnapshotClipSpace(const PipelineRegSnapshot& snap) noexcept;

/// Diagnostic classification of why SnapshotMatchesWrittenStatics rejected a candidate.
enum class StaticsMismatchKind : u32 {
    None = 0,
    VgtShaderStages,
    VgtPrimitiveType,
    PolygonStatic,
    PolygonDynamic,
    ClipperStatic,
    ClipperDynamic,
    DbShaderControl,
    DbRenderOverrideStatic,
    DbRenderOverrideOther,
    ColorControlStatic,
    ColorControlOther,
    LsHsConfig,
    TargetMask,
    ShaderMask,
    SpiZFormat,
    SpiColFormat,
    VsOutCntl,
    SpiPsInputs,
    InstanceStepRate,
    ClipUserPlanes,
    AaConfig,
    BlendControl,
    ColorInfoUnbound,
    ColorInfoBoundDynamic,
    ColorInfoBoundFormat,
    ColorAttrib,
    ColorBaseBound,
    DbZInfoInactive,
    DbZInfoActive,
    DbStencilInfoInactive,
    DbStencilInfoActive,
    DbZBaseBound,
    DbStencilBaseBound,
    Count,
};

[[nodiscard]] const char* StaticsMismatchName(StaticsMismatchKind kind) noexcept;

[[nodiscard]] inline bool StaticsMaskEnabled() noexcept;
[[nodiscard]] inline bool StaticsExtEnabled() noexcept;
[[nodiscard]] inline bool DynamicDepthClipClampEnabled() noexcept;
[[nodiscard]] inline bool ExecHashExtEnabled() noexcept;
[[nodiscard]] inline bool UnusedDepthMatchEnabled() noexcept {
    static const bool enabled = !bb_env_off("BB_GAME_VK_DIRECT_UNUSED_DEPTH_MATCH");
    return enabled;
}
[[nodiscard]] inline bool CbSmaskBaseMatchEnabled() noexcept {
    static const bool enabled = !bb_env_off("BB_GAME_VK_DIRECT_CB_SMASK_BASE_MATCH");
    return enabled;
}
[[nodiscard]] inline bool GameVkHotpathOptEnabled() noexcept {
    static const bool on = !bb_env_off("BB_GAME_VK_HOTPATH_OPT");
    return on;
}
[[nodiscard]] inline bool GameVkHotpathV2Enabled() noexcept {
    static const bool on = !bb_env_off("BB_GAME_VK_HOTPATH_V2");
    return on;
}
[[nodiscard]] inline bool GameVkHotpathV3Enabled() noexcept {
    static const bool on = !bb_env_off("BB_GAME_VK_HOTPATH_V3");
    return on;
}
[[nodiscard]] inline bool PassScaleMemoV2Enabled() noexcept {
    static const bool on = !bb_env_off("BB_PASS_SCALE_MEMO_V2");
    return on;
}

/// Whether every written register word that HashStatics consumes equals the snapshot's value.
/// Address words are compared by their zero-ness only: they are inherited pass state (the same
/// pipeline is used with different targets), and HashStatics uses them only through `bound`.
[[nodiscard]] bool SnapshotMatchesWrittenStatics(
    const PipelineRegSnapshot& snap, const Gcn::Regs& shadow, std::span<const u64> written,
    u32 written_words, bool mask_statics = StaticsMaskEnabled(),
    bool statics_ext = StaticsExtEnabled()) noexcept;

/// Direct compact-mask overload (reads `CompactKnownMask::pages` without expanding to PM4 space).
[[nodiscard]] bool SnapshotMatchesWrittenStaticsCompact(
    const PipelineRegSnapshot& snap, const Gcn::Regs& shadow, std::span<const u64> compact_pages,
    u32 written_words, bool mask_statics = StaticsMaskEnabled(),
    bool statics_ext = StaticsExtEnabled()) noexcept;

/// Diagnostic version of SnapshotMatchesWrittenStatics: returns the first mismatch reason.
[[nodiscard]] StaticsMismatchKind DiagnoseSnapshotStaticsMismatch(
    const PipelineRegSnapshot& snap, const Gcn::Regs& shadow, std::span<const u64> written,
    u32 written_words, bool mask_statics = StaticsMaskEnabled(),
    bool statics_ext = StaticsExtEnabled()) noexcept;

/// Direct compact-mask diagnostic overload.
[[nodiscard]] StaticsMismatchKind DiagnoseSnapshotStaticsMismatchCompact(
    const PipelineRegSnapshot& snap, const Gcn::Regs& shadow, std::span<const u64> compact_pages,
    u32 written_words, bool mask_statics = StaticsMaskEnabled(),
    bool statics_ext = StaticsExtEnabled()) noexcept;

/// A fixed-function pipeline state hash over the fields GraphicsPipelineKey takes from the
/// registers (the attachment formats/samples, blend, logic op, primitive assembly, clip and
/// depth format) plus HashModuleInputs, the draw state the v2 stage modules bake in. Target
/// addresses, extents, viewports, scissors and the depth/stencil test (dynamic state) are not
/// part of it. The same registers always give the same value on the recording and on the
/// consuming side.
[[nodiscard]] u64 HashGamePipelineStaticState(
    const Gcn::Regs& regs, u32 prim_topology,
    bool mask_statics = StaticsMaskEnabled(),
    bool statics_ext = StaticsExtEnabled(),
    bool exec_hash_ext = ExecHashExtEnabled()) noexcept;

/// The same hash without the parts derived from colour/depth attachment formats: a sliced DCB
/// that never wrote a CB_COLOR* / DB_* register still names the shader pair and the remaining
/// static state, and the (vs, ps) template may supply the formats.
[[nodiscard]] u64 HashGamePipelineStaticStateNoFormats(
    const Gcn::Regs& regs, u32 prim_topology,
    bool mask_statics = StaticsMaskEnabled(),
    bool statics_ext = StaticsExtEnabled(),
    bool exec_hash_ext = ExecHashExtEnabled()) noexcept;

/// The draw state the v2 stage modules bake in that the fixed-function key alone does not name:
/// the fragment stage's interpolant registers (SPI_PS_INPUT_ENA/ADDR/CNTL, SPI_PS_IN_CONTROL,
/// SPI_BARYC_CNTL, SPI_SHADER_POS_FORMAT, the sample count the coverage inputs select) and the
/// vertex stage's output/clip state (PA_CL_VS_OUT_CNTL, PA_CL_CLIP_CNTL's user-plane enable,
/// PA_CL_UCP_*, VGT_INSTANCE_STEP_RATE_*). The pipeline store keys its module by this state, so
/// two draws with one fixed-function key but another module state are different pipelines; a
/// directory entry published for one must not serve the other. Folded into HashStatics, so the
/// exact key, the span check and the seed hash all see it. A pure function of the register file.
[[nodiscard]] u64 HashModuleInputs(const Gcn::Regs& regs,
                                   bool mask_statics = StaticsMaskEnabled(),
                                   bool statics_ext = StaticsExtEnabled()) noexcept;

/// Render-target and depth/stencil target identity: attachment base addresses and extents
/// CB_TARGET_MASK/CB_SHADER_MASK select, depth/stencil addresses, the screen scissor and the
/// colour/depth views. A command buffer that continues a pass may not change the attachments it
/// writes; CB_SHADER_MASK may still change the component/export mask of a draw that uses the same
/// attachments (BB_PASS_DB_CTL_FILTER keeps such a change inside a span), which only makes this
/// hash a weaker variant hint.
[[nodiscard]] u64 HashInheritedPassState(const Gcn::Regs& regs) noexcept;

/// Dynamic state the secondary emits itself (viewports, scissors, depth/stencil, blend
/// constants, depth bias, primitive assembly, line width). Returns 0 for a state that cannot be
/// expressed (the recorder then refuses the draw).
[[nodiscard]] bool DynHashActiveOnlyEnabled() noexcept;
[[nodiscard]] u64 HashDynamicBaseState(
    const Gcn::Regs& regs,
    bool exec_hash_ext = ExecHashExtEnabled()) noexcept;

/// BB_GAME_VK_DIRECT_REPORT: names the first field whose values differ among exactly the fields
/// the hash consumes — HashStatics when `is_static`, HashDynamicBaseState otherwise. Formats
/// "name expected 0x... live 0x..." into `out`, or the seeded-slice note when every hashed
/// field matches. Pure, allocation-free.
void DescribeHashDiff(bool is_static, const Gcn::Regs& expected, const Gcn::Regs& live,
                      u32 expected_prim, u32 live_prim, char* out,
                      std::size_t out_size) noexcept;

[[nodiscard]] bool TmaskInPassEnabled() noexcept;
void SetTmaskInPassSupported(bool supported) noexcept;
[[nodiscard]] bool TmaskInPassActive() noexcept;

/// The Vulkan attachment formats/samples a pipeline for these registers is created with. Mirrors
/// FillPipelineRenderingFormats' input side (CB_COLOR*_INFO, CB_TARGET_MASK, DB_Z_INFO,
/// DB_STENCIL_INFO, CB_SHADER_MASK). False: the registers name no attachment at all.
/// Templated so a test can answer the device queries without an Instance; the port calls the
/// Instance overload below.
template <typename InstanceLike>
bool BuildFormatsFromRegsImpl(const InstanceLike& instance, const Gcn::Regs& regs,
                              PipelineRenderingFormats& out,
                              bool* out_invalid = nullptr,
                              bool motion_vectors = false) noexcept {
    out = {};
    if (out_invalid != nullptr) {
        *out_invalid = false;
    }
    const auto fail_invalid = [out_invalid] {
        if (out_invalid != nullptr) {
            *out_invalid = true;
        }
        return false;
    };
    const bool color_disabled =
        regs.color_control.mode == Gcn::ColorControl::OperationMode::Disable;
    if (motion_vectors) {
        // The motion key declares eight attachments; the slots between the exported targets and
        // the motion one are null in the pass but still carry the pipeline's one-sample default
        // (FillPipelineRenderingFormatsImpl maps an unset key sample to e1).
        out.color_samples.fill(vk::SampleCountFlagBits::e1);
    }
    bool keep_tmask_zero = TmaskInPassActive();
    if constexpr (requires { instance.IsDynamicColorWriteMaskSupported(); }) {
        keep_tmask_zero = TmaskInPassEnabled() && instance.IsDynamicColorWriteMaskSupported();
    }
    const u32 shader_mask = regs.color_shader_mask.raw;
    // CB_SHADER_MASK names the targets the fragment stage writes; CB_TARGET_MASK the bound
    // ones. The pipeline's attachment count is the highest one either names.
    u32 num_color = 0;
    for (u32 i = 0; i < Gcn::NUM_COLOR_BUFFERS; ++i) {
        const bool named = (shader_mask >> (i * 4)) & 0xf;
        const bool bound = !color_disabled && regs.color_buffers[i] &&
                           (keep_tmask_zero || regs.color_target_mask.GetMask(i) != 0);
        if (!named || !bound) {
            continue;
        }
        num_color = i + 1;
        const Gcn::ColorBuffer& cb = regs.color_buffers[i];
        const vk::Format color_vk_format =
            GcnToVk::TrySurfaceFormat(cb.GetDataFmt(), cb.GetNumberFmt());
        if (color_vk_format == vk::Format::eUndefined) {
            return fail_invalid(); // a corrupted format must not stop the game's walk
        }
        out.color_formats[i] = instance.GetSupportedFormat(
            color_vk_format, vk::FormatFeatureFlagBits2::eColorAttachment);
        if (out.color_formats[i] == vk::Format::eUndefined) {
            return fail_invalid();
        }
        const u32 cb_samples = cb.NumSamples();
        if (cb_samples != 0 && (!std::has_single_bit(cb_samples) || cb_samples > 16u)) {
            return fail_invalid();
        }
        out.color_samples[i] =
            cb_samples != 0
                ? GcnToVk::NumSamples(cb_samples, instance.GetColorSampleCounts())
                : vk::SampleCountFlagBits::e1;
    }
    out.num_color_attachments = num_color;
    if (motion_vectors) {
        // The motion attachment is not a register: a motion pipeline always declares it at
        // Shader::MotionVectors::Output (FillMotionTarget), one sample, regardless of the
        // targets the fragment stage exports below it.
        constexpr u32 motion = Shader::MotionVectors::Output;
        out.color_formats[motion] = instance.GetSupportedFormat(
            GcnToVk::SurfaceFormat(Gcn::DataFormat::Format32_32, Gcn::NumberFormat::Uint),
            vk::FormatFeatureFlagBits2::eColorAttachment);
        if (out.color_formats[motion] == vk::Format::eUndefined) {
            return fail_invalid();
        }
        out.color_samples[motion] = vk::SampleCountFlagBits::e1;
        out.num_color_attachments = std::max<u32>(num_color, motion + 1);
    }
    out.sample_counts = vk::AttachmentSampleCountInfoAMD{};
    out.sample_counts.colorAttachmentCount = out.num_color_attachments;
    out.sample_counts.pColorAttachmentSamples = out.color_samples.data();
    const Gcn::DepthBuffer& db = regs.depth_buffer;
    const u32 db_samples = db.NumSamples();
    if (db_samples != 0 && (!std::has_single_bit(db_samples) || db_samples > 16u)) {
        return fail_invalid();
    }
    const vk::Format depth_vk_format =
        GcnToVk::TryDepthFormat(db.z_info.format, db.stencil_info.format);
    if ((db.z_info.format != Gcn::DepthBuffer::ZFormat::Invalid ||
         db.stencil_info.format != Gcn::DepthBuffer::StencilFormat::Invalid) &&
        depth_vk_format == vk::Format::eUndefined) {
        return fail_invalid(); // a corrupted depth/stencil pair must not stop the game's walk
    }
    out.sample_counts.depthStencilAttachmentSamples = GcnToVk::NumSamples(
        db_samples != 0 ? db_samples : 1u, instance.GetDepthSampleCounts());
    out.mixed_depth_samples = instance.IsMixedDepthSamplesSupported();
    out.rasterization_samples = GcnToVk::NumSamples(
        db_samples != 0 ? db_samples : 1u,
        instance.GetColorSampleCounts() & instance.GetDepthSampleCounts());
    out.depth_format = db.z_info.format != Gcn::DepthBuffer::ZFormat::Invalid
                           ? instance.GetSupportedFormat(
                                 depth_vk_format, vk::FormatFeatureFlagBits2::eDepthStencilAttachment)
                           : vk::Format::eUndefined;
    if (db.z_info.format != Gcn::DepthBuffer::ZFormat::Invalid &&
        out.depth_format == vk::Format::eUndefined) {
        return fail_invalid();
    }
    out.stencil_format =
        db.stencil_info.format != Gcn::DepthBuffer::StencilFormat::Invalid
            ? instance.GetSupportedFormat(depth_vk_format,
                                          vk::FormatFeatureFlagBits2::eDepthStencilAttachment)
            : vk::Format::eUndefined;
    if (db.stencil_info.format != Gcn::DepthBuffer::StencilFormat::Invalid &&
        out.stencil_format == vk::Format::eUndefined) {
        return fail_invalid();
    }
    return num_color != 0 || out.num_color_attachments != 0 ||
           out.depth_format != vk::Format::eUndefined ||
           out.stencil_format != vk::Format::eUndefined;
}

[[nodiscard]] bool BuildFormatsFromRegs(const Instance& instance, const Gcn::Regs& regs,
                                       PipelineRenderingFormats& out,
                                       bool* out_invalid = nullptr,
                                       bool motion_vectors = false) noexcept;

/// Hash of the attachment formats/samples of a pass (the formats hash Compare passes use).
[[nodiscard]] u64 HashRenderingFormats(const PipelineRenderingFormats& formats) noexcept;
/// Whether two descriptions name the same attachment formats and sample counts (VUIDs
/// 06774/06775/06053: a secondary's inheritance info must repeat the primary's exactly).
[[nodiscard]] bool SameRenderingFormats(const PipelineRenderingFormats& a,
                                        const PipelineRenderingFormats& b) noexcept;

void SetDepthMaskOverrideForTest(int mode) noexcept;
[[nodiscard]] int DepthMaskOverrideForTest() noexcept;

/// Whether secondary inheritance keeps the pipeline key's depth/stencil formats instead of
/// masking inactive targets to VK_FORMAT_UNDEFINED (BB_GAME_VK_DIRECT_SAFE_DEPTH_INHERITANCE;
/// default: on, =0 rolls back).
[[nodiscard]] inline bool SafeDepthInheritanceEnabled() noexcept {
    static const bool enabled = !bb_env_off("BB_GAME_VK_DIRECT_SAFE_DEPTH_INHERITANCE");
    return enabled;
}

/// Whether inactive depth/stencil formats are masked out of a secondary's inheritance
/// (BB_GAME_VK_DIRECT_DEPTH_MASK; off by default when SafeDepthInheritanceEnabled() is on).
[[nodiscard]] inline bool DepthMaskEnabled() noexcept {
    const int ovr = DepthMaskOverrideForTest();
    if (ovr >= 0) {
        return ovr != 0;
    }
    static const bool enabled =
        (!SafeDepthInheritanceEnabled() && !bb_env_off("BB_GAME_VK_DIRECT_DEPTH_MASK")) ||
        bb_env_on("BB_GAME_VK_DIRECT_DEPTH_MASK");
    return enabled;
}

[[nodiscard]] bool Enabled() noexcept;

/// Whether D1 allows zero-attachment passes when inactive depth/stencil formats are masked out
/// (BB_GAME_VK_DIRECT_DEPTH_ONLY_FMT; default: on with BB_GAME_VK_DIRECT).
[[nodiscard]] inline bool DepthOnlyFmtEnabled() noexcept {
    static const bool enabled = Enabled() && !bb_env_off("BB_GAME_VK_DIRECT_DEPTH_ONLY_FMT");
    return enabled;
}

/// Whether a secondary span whose inheritance formats were all masked out (no colour, depth or
/// stencil attachments) is still valid to record and execute: only when `depth_only_fmt` is on
/// and the pre-mask rasterization sample count is 1x (a 0-attachment pass has no MSAA target).
[[nodiscard]] inline bool AllowAllMaskedDepthFormats(
    vk::SampleCountFlagBits pre_mask_samples, const PipelineRenderingFormats& post_mask,
    bool depth_only_fmt = DepthOnlyFmtEnabled()) noexcept {
    return depth_only_fmt && pre_mask_samples == vk::SampleCountFlagBits::e1 &&
           post_mask.num_color_attachments == 0 &&
           post_mask.depth_format == vk::Format::eUndefined &&
           post_mask.stencil_format == vk::Format::eUndefined;
}

/// Whether dynamic/unused register bits are masked in SnapshotMatchesWrittenStatics (and
/// PA_CL_CLIP_CNTL in HashModuleInputs) and failed HW VB resolution falls back per-draw to the
/// pulled CatalogTwin (BB_GAME_VK_DIRECT_STATICS_MASK; off by default).
[[nodiscard]] inline bool StaticsMaskEnabled() noexcept {
    // Default on with BB_GAME_VK_DIRECT (24.11 combined check); =0 restores the full compare.
    static const bool enabled = Enabled() && !bb_env_off("BB_GAME_VK_DIRECT_STATICS_MASK");
    return enabled;
}
[[nodiscard]] inline bool DynamicDepthClipClampEnabled() noexcept {
    if (StaticsExtEnabled()) {
        return true;
    }
    return bb_gpl_precompile_enabled() != 0 && !bb_env_off("BB_GPL_UNIFY_SYNTH");
}
[[nodiscard]] inline bool StaticsExtEnabled() noexcept {
    static const bool enabled = Enabled() && !bb_env_off("BB_GAME_VK_DIRECT_STATICS_EXT");
    return enabled;
}
[[nodiscard]] inline bool ExecHashExtEnabled() noexcept {
    static const bool enabled = StaticsExtEnabled() && !bb_env_off("BB_GAME_VK_DIRECT_EXEC_HASH_EXT");
    return enabled;
}
void SetDynamicTopologyOverrideForTest(int mode) noexcept;
[[nodiscard]] int DynamicTopologyOverrideForTest() noexcept;

[[nodiscard]] inline bool DirtyFastEnabled() noexcept {
    static const bool enabled = Enabled() && !bb_env_off("BB_GAME_VK_DIRECT_DIRTY_FAST");
    return enabled;
}
[[nodiscard]] inline bool PrepRowCacheEnabled() noexcept {
    static const bool enabled = Enabled() && !bb_env_off("BB_GAME_VK_DIRECT_PREP_ROW_CACHE");
    return enabled;
}
[[nodiscard]] inline bool DynamicTopologyEnabled() noexcept {
    const int ovr = DynamicTopologyOverrideForTest();
    if (ovr >= 0) {
        return ovr != 0;
    }
    static const bool enabled =
        (Enabled() && !bb_env_off("BB_DYNAMIC_PRIMITIVE_TOPOLOGY")) ||
        bb_env_on("BB_DYNAMIC_PRIMITIVE_TOPOLOGY");
    return enabled;
}

/// Whether the draw's registers bind a depth or stencil attachment the GPU may read or write:
/// the pass instance then needs the target, and its key formats must stay in the inheritance.
[[nodiscard]] inline bool RegsBindDepthAttachment(const Gcn::Regs& regs) noexcept {
    return (regs.depth_control.depth_enable && regs.depth_buffer.DepthValid()) ||
           (regs.depth_control.stencil_enable && regs.depth_buffer.StencilValid());
}

/// Masks the key's depth/stencil formats out of `formats` when the pass instance does not attach
/// a target and the draw neither tests nor writes it. The pipeline key still names them, which
/// VK_EXT_dynamic_rendering_unused_attachments permits: without the feature VUID-vkCmdDraw*-
/// dynamicRenderingUnusedAttachments-08913/08916 require the pipeline's depth/stencil format to
/// be VK_FORMAT_UNDEFINED when the matching attachment is absent (08914/08915/08917/08918 are
/// the match rules for a bound attachment). The secondary's inheritance must still repeat the
/// primary's VkRenderingInfo exactly (VUID-vkCmdExecuteCommands-pDepthAttachment-06774 /
/// pStencilAttachment-06775); that holds while depthTestEnable, stencilTestEnable and
/// depthBoundsTestEnable are all FALSE.
inline void MaskGameVkDepthFormats(const Gcn::Regs& regs,
                                   PipelineRenderingFormats& fmts) noexcept {
    if (!DepthMaskEnabled() || RegsBindDepthAttachment(regs) ||
        regs.depth_control.depth_bounds_enable) {
        return;
    }
    std::array<bool, Gcn::NUM_COLOR_BUFFERS> has_color{};
    for (u32 slot = 0; slot < fmts.num_color_attachments && slot < has_color.size(); ++slot) {
        has_color[slot] = fmts.color_formats[slot] != vk::Format::eUndefined;
    }
    MaskInheritanceRenderingFormats(has_color, false, false, fmts);
}

/// Whether the hash above covers every register word (VB/IB and dynamic state) the recorder
/// reads. `known` marks registers the shadow has seen written (or a CLEAR_STATE reset).
[[nodiscard]] bool DynamicStateKnown(std::span<const u64> known, u32 known_words) noexcept;
/// Whether the index/VGT registers an indexed or instanced draw needs were seen.
[[nodiscard]] bool DrawStateKnown(std::span<const u64> known, u32 known_words,
                                  bool indexed) noexcept;

/// Emits the dynamic state a secondary recorded for this register file (viewport/scissor with
/// the published target scale, depth/stencil, depth bias, stencil refs, blend constants, line
/// width, primitive assembly). `depth_bounds` / `color_write_mask` name the dynamic states the
/// device's pipeline layout declares; `write_masks` is the pipeline's colour write mask.
struct DynamicDeviceCaps {
    u32 max_viewport_width = 16384;
    u32 max_viewport_height = 16384;
    u32 max_framebuffer_width = 16384;
    u32 max_framebuffer_height = 16384;
    u32 max_vertex_stride = 2048;
    bool depth_range_unrestricted = false;
    bool depth_bounds = false;
    bool color_write_mask = false;
    bool dynamic_vertex_input = false;
    bool list_restart = false;
    bool patch_list_restart = false;
    bool inherited_queries = false;
    bool occlusion_query_precise = false;
    bool dynamic_depth_clip_enable = false;
    bool dynamic_depth_clip_negative_one_to_one = false;
    bool dynamic_depth_clamp_enable = false;
    bool depth_clip_enable = false;
    bool unused_attachments = false;
    u8 caps_pad[3]{};
};
static_assert(sizeof(DynamicDeviceCaps) == 36, "no padding bytes in DynamicDeviceCaps");

void SetDynamicDeviceCaps(const DynamicDeviceCaps& caps) noexcept;
[[nodiscard]] const DynamicDeviceCaps& GetDynamicDeviceCaps() noexcept;

void EmitDynamicState(vk::CommandBuffer cmd, const Gcn::Regs& regs,
                      const float target_scale[2], const DynamicDeviceCaps& caps,
                      const vk::ColorComponentFlags* write_masks,
                      bool emit_empty_vertex_input = true) noexcept;

/// Last dynamic state emitted into the current secondary command buffer. Reset at the start of
/// every secondary (Vulkan does not inherit dynamic state across secondary command buffers).
struct EmittedDynamicState {
    enum class VertexInputMode : u8 { Unset, Empty, Hw };

    struct StencilFaceState {
        vk::StencilOp fail = vk::StencilOp::eKeep;
        vk::StencilOp zpass = vk::StencilOp::eKeep;
        vk::StencilOp zfail = vk::StencilOp::eKeep;
        vk::CompareOp compare = vk::CompareOp::eAlways;
        u32 reference = 0;
        u32 write_mask = 0;
        u32 compare_mask = 0;
    };

    bool valid = false;
    u32 viewport_count = 0;
    u32 scissor_count = 0;
    std::array<vk::Viewport, Gcn::NUM_VIEWPORTS> viewports{};
    std::array<vk::Rect2D, Gcn::NUM_VIEWPORTS> scissors{};

    bool depth_test = false;
    bool depth_write = false;
    vk::CompareOp depth_compare_op = vk::CompareOp::eNever;

    bool depth_bounds_test = false;
    bool has_depth_bounds_values = false;
    float depth_bounds_min = 0.0f;
    float depth_bounds_max = 1.0f;

    bool depth_bias_enable = false;
    bool has_depth_bias_values = false;
    float depth_bias_constant = 0.0f;
    float depth_bias_clamp = 0.0f;
    float depth_bias_slope = 0.0f;

    bool stencil_test = false;
    bool has_stencil_values = false;
    std::array<StencilFaceState, 2> stencil_faces{};

    std::array<float, 4> blend_constants{};
    float line_width = 1.0f;
    bool primitive_restart = false;
    bool rasterizer_discard = false;
    vk::CullModeFlags cull_mode = vk::CullModeFlagBits::eNone;
    vk::FrontFace front_face = vk::FrontFace::eCounterClockwise;
    vk::PrimitiveTopology primitive_topology = vk::PrimitiveTopology::eTriangleList;
    bool depth_clip_enable = false;
    bool depth_clip_negative_one_to_one = false;
    bool depth_clamp_enable = false;

    bool has_write_masks = false;
    std::array<vk::ColorComponentFlags, Gcn::NUM_COLOR_BUFFERS> write_masks{};

    VertexInputMode vertex_input_mode = VertexInputMode::Unset;

    void Reset() noexcept {
        valid = false;
        has_depth_bounds_values = false;
        has_depth_bias_values = false;
        has_stencil_values = false;
        has_write_masks = false;
        vertex_input_mode = VertexInputMode::Unset;
    }
};

/// Incremental variant of EmitDynamicState: on the first draw in a secondary (`!state.valid`)
/// emits all dynamic state; on subsequent draws emits only groups whose values changed.
void EmitDynamicStateDiff(vk::CommandBuffer cmd, const Gcn::Regs& regs,
                          const float target_scale[2], const DynamicDeviceCaps& caps,
                          const vk::ColorComponentFlags* write_masks,
                          bool emit_empty_vertex_input, EmittedDynamicState& state) noexcept;

} // namespace GameVkDirect
} // namespace Vulkan
