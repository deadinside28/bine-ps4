// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: BB_GNM_READY_CAPTURE_KEY=shadow, stage 2b-1: the GraphicsPipelineKey from the record.
//
// The fold's PassDraw carries the draw's tracked registers (the same words the command processor
// folds) and the admission slot carries the published stages (program hash, draw state, fetch V#s,
// module flags, MRT mask). This file rebuilds the key's fixed-function half from those words with
// the formulas of PipelineCache::RefreshGraphicsKey/FillColorTargets, names the stage hashes from
// the admission record, and compares the result with the key of the pipeline stage B selected for
// the same packet. Fields the recording cannot name (the upscaler's motion choice, attribute
// formats without dynamic vertex input, the mixed-sample device fixup) are left out of the
// comparison and reported as such.

#include "render/ready_key_shadow.h"
#include "render/game_vk_state.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cinttypes>
#include <cstdio>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include <x86intrin.h>
#endif

#include "cp/cp_pm4.h"
#include "gcn/regs.h"
#include "gnm_lib/bbport_gnm_ready.h"
#include "render/pipeline_store.h"
#include "render/shader_v2.h"
#include "shader/abi_v2/bindings.h"
#include "shader/abi_v2/mod_params.h"
#include "shader/info.h"
#include "shader/runtime_info.h"
#include "shim/bb_env.h"
#include "shim/bbport_settings.h"
#include "shim/bine_host_bridge.h"

namespace Vulkan::ReadyKeyShadow {
namespace {

// Host sample-mixing capabilities (Rasterizer publishes them); true until it does.
std::atomic<bool> sample_caps_any{true};
std::atomic<bool> sample_caps_depth{true};

#if !defined(__x86_64__) && !defined(_M_X64) && !defined(__aarch64__)
inline std::uint64_t __rdtsc() {
    return 0;
}
#endif

/// The record's words are the register file's raw dwords; a register struct is a bitfield view of
/// one (CB_COLORn is 15 words, of which the record tracks the first 11).
template <typename T>
T FromWord(u32 word) {
    T out{};
    static_assert(sizeof(T) == sizeof(word));
    std::memcpy(&out, &word, sizeof(out));
    return out;
}

Gcn::ColorBuffer ColorTarget(const BbGnmShadow::PassDraw& draw, u32 index) {
    Gcn::ColorBuffer out{};
    static_assert(sizeof(Gcn::ColorBuffer) == 15 * sizeof(u32),
                  "CB_COLORn is 15 registers; the record tracks the first 11");
    std::memcpy(&out, draw.color.data() + index * 11, 11 * sizeof(u32));
    return out;
}

Gcn::DepthBuffer DepthTarget(const BbGnmShadow::PassDraw& draw) {
    Gcn::DepthBuffer out{};
    static_assert(sizeof(Gcn::DepthBuffer) == 8 * sizeof(u32), "DB_Z_INFO..DB_DEPTH_SLICE");
    std::memcpy(&out, draw.depth.data(), sizeof(out));
    return out;
}

struct Counters {
    u64 joined = 0;
    u64 no_record = 0;
    u64 full_equal = 0;
    u64 full_diff = 0;
    u64 motion = 0;
    u64 stage_b_ready = 0; ///< stage B's key carries the Ready bit (the class 2b would take)
    u64 stage_b_ready_equal = 0;
    // The class the draw pool selects on: the record names a Ready pair. The comparison above is
    // conditioned on stage B instead, so these counters bridge the two denominators.
    u64 record_ready = 0;
    u64 record_ready_equal = 0;
    u64 record_ready_b_ready = 0;
    u64 record_ready_b_not_ready = 0;
    u64 record_ready_b_ready_equal = 0;
    std::array<u64, KfCount> compared_ready{};
    std::array<u64, KfCount> differ_ready{};
    std::array<u64, KfCount> compared{};
    std::array<u64, KfCount> differ{};
    std::array<u64, 8> stage_compared{};
    std::array<u64, 8> stage_differ{};
    std::array<u64, 8> stage_no_slot{}; ///< stage B named a hash, the record had no admission
    u64 builds = 0;
    u64 build_cycles = 0;
    // The admission slot named a stage, the pair gate's publication named the variant of this
    // class: Ready (the pool's candidate class), or a plain/table variant the admission table can
    // never name.
    u64 published_stages = 0;
    u64 published_ready_stages = 0;
    u64 published_plain_stages = 0;
    // The admission record's shape: how many entries the draw has and which stages they name.
    // A stage the pipeline key names but no entry does is the record's coverage hole.
    std::array<u64, 9> stage_count_hist{};
    std::array<u64, 8> stage_present{};
    std::array<u64, 8> stage_multi{};
    struct Sample {
        u32 admitted = 0;
        u32 record_v2 = 0;
        u32 stage_b_v2 = 0;
        std::array<u64, 6> record_hash{};
        std::array<u64, 6> stage_b_hash{};
    };
    std::array<Sample, 3> samples{};
    u64 sample_count = 0;
};

Counters counters;

constexpr const char* kFieldNames[KfCount] = {
    "stage hashes",      "vertex formats", "patch points",     "color targets",
    "blend controls",    "write masks",    "CB_SHADER_MASK",   "logic op",
    "sample counts",     "MRT mask",       "motion vectors",   "v2 stages",
    "Z format",          "stencil format", "depth clamp",      "depth clip",
    "clip space",        "provoking vtx",  "prim type",        "polygon mode",
    "color attachments",
};

bool EnabledOnce() {
    const char* const value = bb_env("BB_GNM_READY_CAPTURE_KEY");
    return value != nullptr && std::strcmp(value, "shadow") == 0;
}

u64 StageAddress(const BbGnmShadow::PassDraw& draw, u32 sw_stage) {
    switch (Shader::SwStage(sw_stage)) {
    case Shader::SwStage::Vertex:
        return draw.vs_pgm;
    case Shader::SwStage::Fragment:
        return draw.ps_pgm;
    case Shader::SwStage::TessellationControl:
    case Shader::SwStage::Geometry:
        return draw.aux_pgm[0];
    case Shader::SwStage::TessellationEval:
        return draw.aux_pgm[1];
    default:
        return 0;
    }
}

} // namespace

u32 ConditionsOfDraw(const BbGnmShadow::PassDraw& draw) {
    u32 conditions = draw.primitive & 0x1Fu;
    if (draw.ps_pgm != 0) {
        conditions |= BbGnmReady::kChosenHasPs;
    }
    if (ShaderV2::ReadyGeomTessWanted()) {
        using Vgt = Gcn::ShaderStageEnable::VgtStages;
        const auto mode = static_cast<Vgt>(draw.stage_enable);
        if (mode == Vgt::LsHs) {
            conditions |= BbGnmReady::kChosenLsHs;
        } else if (mode == Vgt::EsGs) {
            conditions |= BbGnmReady::kChosenEsGs;
        }
    }
    switch (BbCp::Op(draw.op)) {
    case BbCp::Op::DrawIndirect:
    case BbCp::Op::DrawIndexIndirect:
    case BbCp::Op::DrawIndirectMulti:
    case BbCp::Op::DrawIndexIndirectMulti:
    case BbCp::Op::DrawIndexIndirectCountMulti:
        conditions |= BbGnmReady::kChosenIndirect;
        break;
    default:
        break;
    }
    return conditions;
}

void SetSampleCaps(bool mixed_any, bool mixed_depth) {
    sample_caps_any.store(mixed_any, std::memory_order_relaxed);
    sample_caps_depth.store(mixed_depth, std::memory_order_relaxed);
}

bool Enabled() {
    static const bool on = EnabledOnce();
    return on;
}

const char* FieldName(u32 index) {
    return index < KfCount ? kFieldNames[index] : "?";
}

MotionPossibility MotionPossibleOf(const BbGnmShadow::PassDraw& draw) {
    // PipelineCache::MotionPossible, term by term, on the words the fold tracked.
    if (!draw.stage_enable_known) {
        return MotionPossibility::Unknown;
    }
    const auto upscaler = BbSettings::Get().upscaler.load(std::memory_order_relaxed);
    const auto frame_generation = BbSettings::Get().frame_generation.load(std::memory_order_relaxed);
    if (Shader::MotionVectors::positions_address == 0 ||
        (BbSettings::IsSpatial(upscaler) && frame_generation == BbSettings::FrameGenOff) ||
        draw.stage_enable != u32(Gcn::ShaderStageEnable::VgtStages::Vs) ||
        ColorTarget(draw, Shader::MotionVectors::Output)) {
        return MotionPossibility::No;
    }
    const auto color_control = FromWord<Gcn::ColorControl>(draw.color_control);
    const bool color_disabled = color_control.mode == Gcn::ColorControl::OperationMode::Disable;
    const auto target_mask = Gcn::ColorBufferMask{draw.color_mask};
    u32 num_bound = 0;
    for (u32 cb = 0; cb < Gcn::NUM_COLOR_BUFFERS; ++cb) {
        num_bound += !color_disabled && static_cast<bool>(ColorTarget(draw, cb)) &&
                     target_mask.GetMask(cb) != 0;
    }
    const Gcn::DepthBuffer db = DepthTarget(draw);
    const auto clipper = FromWord<Gcn::ClipperControl>(draw.raster[0]);
    const bool clip_disabled =
        clipper.clip_disable || Gcn::PrimitiveType(draw.primitive) == Gcn::PrimitiveType::RectList;
    return num_bound >= 5 && db.DepthValid() && db.NumSamples() == 1 && !clip_disabled
               ? MotionPossibility::Yes
               : MotionPossibility::No;
}

MotionResolution ResolveMotion(MotionPossibility possible, u32 vs_motion, u32 vs_plain,
                               u32 other_motion, BbResources::VsMotionBuf vs_motion_buf) {
    static const bool all_motion = bb_env_on("BB_OBJECT_MOTION_ALL");
    MotionResolution out;
    if (possible == MotionPossibility::No) {
        return out; // a draw outside the G-buffer layout is plain whatever the slot lists
    }
    if (vs_motion != 0 && vs_plain == 0) {
        out.want = true;
    } else if (vs_motion != 0) {
        // Both twins admitted: the vertex stage's skeleton V# is the draw's own answer.
        if (all_motion || vs_motion_buf == BbResources::VsMotionBuf::Yes) {
            out.want = true;
        } else if (vs_motion_buf == BbResources::VsMotionBuf::Unknown) {
            out.want = true;
            out.unknown = true; // refused by the light replay: only the truly unknown ones
        }
    } else if (vs_plain == 0 && other_motion != 0) {
        out.want = true;
        out.unknown = true; // a motion fragment alone does not say which vertex variant drew it
    }
    // The registers were not trusted to say Yes: an Unknown possibility cannot make a plain
    // twin pair certain.
    if (possible == MotionPossibility::Unknown && vs_motion != 0 && vs_plain != 0) {
        out.want = true;
        out.unknown = true;
    }
    return out;
}

RecordKey Build(const BbGnmShadow::PassDraw& draw) {
    RecordKey out;
    // The caller decides when to build: BB_GNM_READY_CAPTURE_KEY=shadow compares the key, the
    // draw pool's producer (BB_V2_READY_DRAW_POOL=shadow) takes it as the record's draw key.
    // Both read the same immutable admission slot.
    if (draw.packet == 0) {
        return out;
    }
    const u64 t0 = __rdtsc();
    ++counters.builds;

    // The admission slot: the stages the draw was admitted with, with the state their module was
    // compiled for. Only immutable publications are read here, never the shared program info.
    std::array<BbGnmReady::AdmittedStageInfo, 16> stages{};
    u32 stage_count = 0;
    BbResources::VsMotionBuf vs_motion_buf = BbResources::VsMotionBuf::Unknown;
    if (!BbGnmReady::PublishedDrawStages(draw.packet, draw.stamp, stages, stage_count,
                                         &vs_motion_buf)) {
        counters.build_cycles += __rdtsc() - t0;
        return out;
    }
    // One variant per stage. The admission can name several (a state or a pulled/plain pair, a
    // motion and a plain twin); stage B's ReadyVertexModule takes the pulled variant when there
    // is one, so prefer it here instead of letting the last published entry win.
    std::array<u32, MaxShaderStages> chosen{};
    std::array<bool, MaxShaderStages> has_chosen{};
    // The slot lists every variant admitted for the program, the motion one and the plain one
    // alike (the same animated vertex program draws shadow/depth passes and the G-buffer), so a
    // flag on one entry does not make the draw a motion draw. The registers decide first
    // (MotionPossible: no draw outside the G-buffer layout can carry motion), the vertex stage's
    // skeleton V# second (MotionWanted); see ResolveMotion.
    u32 vs_motion = 0, vs_plain = 0, other_motion = 0;
    for (u32 i = 0; i < stage_count; ++i) {
        const bool entry_motion = (stages[i].flags & BbGnmReady::kStageMotion) != 0;
        if (stages[i].sw_stage == u32(Shader::SwStage::Vertex)) {
            ++(entry_motion ? vs_motion : vs_plain);
        } else {
            other_motion += entry_motion;
        }
    }
    const MotionResolution motion = ResolveMotion(
        MotionPossibleOf(draw), vs_motion, vs_plain, other_motion, vs_motion_buf);
    out.motion_unknown = motion.unknown;
    const bool any_motion = motion.want && !motion.unknown;
    for (u32 i = 0; i < stage_count; ++i) {
        const u32 sw_stage = stages[i].sw_stage;
        if (sw_stage >= MaxShaderStages) {
            continue;
        }
        const auto rank = [&](u32 index) {
            const u32 flags = stages[index].flags;
            // A resolved draw takes the entries of its own motion class first (their stage state
            // and MRT mask are the ones stage B compiled for it), the pulled variant within.
            const bool class_match =
                motion.unknown || ((flags & BbGnmReady::kStageMotion) != 0) == motion.want;
            return (class_match ? 2u : 0u) | ((flags & BbGnmReady::kStageVertexPulled) != 0 ? 1u : 0u);
        };
        if (!has_chosen[sw_stage] || rank(i) > rank(chosen[sw_stage])) {
            chosen[sw_stage] = i;
            has_chosen[sw_stage] = true;
        }
    }
    // The mask and the target are filled below, once the register targets are known.
    if (any_motion || out.motion_unknown) {
        out.key.motion_vectors = 1;
    }
    // A motion draw names the motion variant of its programs: the publication keeps the motion and
    // the plain variant of one program apart, and the plain one would give another stage hash.
    const u32 conditions =
        ConditionsOfDraw(draw) | (any_motion ? BbGnmReady::kChosenMotion : 0u);
    std::array<bool, MaxShaderStages> from_publication{};
    for (u32 sw_stage = 0; sw_stage < MaxShaderStages; ++sw_stage) {
        if (!has_chosen[sw_stage]) {
            continue;
        }
        const auto& stage = stages[chosen[sw_stage]];
        out.admitted |= 1u << sw_stage;
        if (sw_stage == u32(Shader::SwStage::Fragment)) {
            out.key.mrt_mask = stage.mrt_mask;
        }
        const u32 stage_bit = 1u << sw_stage;
        const bool stage_flat = (stage.flags & BbGnmReady::kStageFlatUd) != 0;
        const bool stage_pulled = (stage.flags & BbGnmReady::kStageVertexPulled) != 0;
        const bool stage_ready = (stage.flags & BbGnmReady::kStageReady) != 0;
        // Stage B's pair gate published the variant it actually chose for this program address,
        // stage, draw conditions and class. The admission slot above is what says the draw was
        // admitted at all and names its Ready variant; the publication adds the plain/table
        // variant the gate took instead (or the same Ready variant with its table/modpush share).
        // A Ready publication names the state the admission slot admitted for this draw: a
        // different state means the last selection of these conditions named another draw's
        // state, and the per-draw admission slot is the better name. Without any publication (an
        // older selection, another process) the admission is the only name the record has.
        BbGnmReady::ChosenStageInfo published;
        const bool use_published =
            BbGnmReady::PublishedChosenStage(StageAddress(draw, sw_stage), sw_stage, conditions,
                                             stage_ready, published) &&
            published.pgm_hash == stage.pgm_hash &&
            (!stage_ready || published.stage_state == stage.stage_state);
        if (use_published) {
            from_publication[sw_stage] = true;
            out.published |= stage_bit;
            ++counters.published_stages;
            out.key.stage_hashes[sw_stage] = published.stage_hash;
            out.key.v2_stages |= published.v2_bits;
            if (stage_ready) {
                out.published_ready |= stage_bit;
                ++counters.published_ready_stages;
            } else {
                ++counters.published_plain_stages;
            }
            continue;
        }
        out.key.stage_hashes[sw_stage] = PipelineStore::ShaderV2ModuleKey(
            ShaderV2::StageHash(stage.pgm_hash, sw_stage, stage.stage_state));
        out.key.v2_stages |= stage_bit;
        if (stage_ready) {
            out.key.v2_stages |= Shader::AbiV2::ReadyStageBit;
        }
        if (stage_pulled) {
            out.key.v2_stages |= Shader::AbiV2::VertexPullStageBit;
        }
        if (stage_flat) {
            out.key.v2_stages |= Shader::AbiV2::FlatStageBit(sw_stage);
        }
    }
    {
        std::array<u32, 8> per_stage{};
        for (u32 i = 0; i < stage_count; ++i) {
            const u32 sw_stage = stages[i].sw_stage;
            if (sw_stage < 8) {
                ++per_stage[sw_stage];
            }
        }
        ++counters.stage_count_hist[std::min<u32>(stage_count, 8)];
        for (u32 stage = 0; stage < 8; ++stage) {
            if (per_stage[stage] != 0) {
                ++counters.stage_present[stage];
                if (per_stage[stage] > 1) {
                    ++counters.stage_multi[stage];
                }
            }
        }
    }
    // The table pair is named by both modules; the admission publishes it per stage.
    const bool table_vs =
        has_chosen[u32(Shader::SwStage::Vertex)] &&
        (stages[chosen[u32(Shader::SwStage::Vertex)]].flags & BbGnmReady::kStageTable) != 0;
    const bool table_ps =
        has_chosen[u32(Shader::SwStage::Fragment)] &&
        (stages[chosen[u32(Shader::SwStage::Fragment)]].flags & BbGnmReady::kStageTable) != 0;
    // A publication's v2_bits already carry the pair-wide table bit; only the admission fallback
    // has to assemble it from the per-stage flags.
    if ((from_publication[u32(Shader::SwStage::Vertex)] ||
         from_publication[u32(Shader::SwStage::Fragment)]) == false &&
        table_vs && table_ps) {
        out.key.v2_stages |= Shader::AbiV2::TableStageBit;
    }
    out.known |= KfStageHashes;

    const auto flags = FromWord<Gcn::ShaderStageEnable>(draw.stage_enable);
    if (flags.hs_en || flags.gs_en || flags.es_en || flags.ls_en) {
        using Vgt = Gcn::ShaderStageEnable::VgtStages;
        u32 required_aux = 0;
        if (ShaderV2::ReadyGeomTessWanted() && flags.raw == Vgt::LsHs) {
            required_aux = (1u << u32(Shader::SwStage::TessellationControl)) |
                           (1u << u32(Shader::SwStage::TessellationEval));
        } else if (ShaderV2::ReadyGeomTessWanted() && flags.raw == Vgt::EsGs) {
            required_aux = 1u << u32(Shader::SwStage::Geometry);
        } else {
            out.key.v2_stages &= ~Shader::AbiV2::ReadyStageBit;
        }
        if (required_aux != 0 && (out.admitted & required_aux) != required_aux) {
            out.key.v2_stages &= ~Shader::AbiV2::ReadyStageBit;
        }
    }
    out.key.patch_control_points = 0;
    out.known |= KfPatchPoints;
    if (flags.hs_en) {
        if (ShaderV2::ReadyGeomTessWanted()) {
            out.key.patch_control_points =
                FromWord<Gcn::LsHsConfig>(draw.ls_hs_config).hs_input_control_points;
        } else {
            out.known &= ~KfPatchPoints; // LS_HS_CONFIG is not in the tracked state
        }
    }

    const Gcn::DepthBuffer db = DepthTarget(draw);
    const bool db_enabled = db.DepthValid() || db.StencilValid();
    out.key.stencil_format =
        db.StencilValid() ? db.stencil_info.format : Gcn::DepthBuffer::StencilFormat::Invalid;
    out.key.z_format = db.DepthValid() ? db.z_info.format : Gcn::DepthBuffer::ZFormat::Invalid;
    out.key.depth_samples = db_enabled ? db.NumSamples() : 1;
    out.key.num_samples = out.key.depth_samples;
    out.known |= KfZFormat | KfStencilFormat;

    const auto depth_override = FromWord<Gcn::DepthRenderOverride>(draw.depth_render_override);
    const auto clipper = FromWord<Gcn::ClipperControl>(draw.raster[0]);
    const auto polygon = FromWord<Gcn::PolygonControl>(draw.raster[1]);
    const bool ext = GameVkDirect::StaticsExtEnabled();
    const bool depth_dyn_ext = GameVkDirect::DynamicDepthClipClampEnabled();
    const auto& caps = GameVkDirect::GetDynamicDeviceCaps();
    out.key.depth_clamp_enable = (depth_dyn_ext && caps.dynamic_depth_clamp_enable)
                                     ? false
                                     : !depth_override.disable_viewport_clamp;
    out.key.depth_clip_enable = (depth_dyn_ext && caps.dynamic_depth_clip_enable)
                                    ? false
                                    : clipper.ZclipEnable();
    out.key.clip_space = (depth_dyn_ext && caps.dynamic_depth_clip_negative_one_to_one)
                             ? Gcn::ClipSpace::ZeroToW
                             : clipper.clip_space;
    out.key.provoking_vtx_last = polygon.provoking_vtx_last;
    out.key.polygon_mode = polygon.PolyMode();
    out.key.prim_type = Gcn::PrimitiveType(draw.primitive);
    out.known |= KfDepthClamp | KfDepthClip | KfClipSpace | KfProvoking | KfPrimType |
                 KfPolygonMode;

    const auto color_control = FromWord<Gcn::ColorControl>(draw.color_control);
    out.key.logic_op = color_control.rop3;
    out.key.cb_shader_mask =
        (ext && draw.ps_pgm == 0) ? Gcn::ColorBufferMask{0}
                                  : Gcn::ColorBufferMask{draw.shader_mask};
    out.known |= KfLogicOp | KfCbShaderMask;

    const auto export_format = FromWord<Gcn::ColorExportFormat>(draw.color_export_format);
    const auto target_mask = Gcn::ColorBufferMask{draw.color_mask};
    const bool color_disabled =
        color_control.mode == Gcn::ColorControl::OperationMode::Disable;
    const bool keep_tmask_zero = GameVkDirect::TmaskInPassActive();
    const auto bound = [&](u32 cb) {
        const Gcn::ColorBuffer cbuf = ColorTarget(draw, cb);
        return !color_disabled && static_cast<bool>(cbuf) &&
               (keep_tmask_zero || target_mask.GetMask(cb) != 0);
    };
    out.key.num_color_attachments = std::bit_width(out.key.mrt_mask);
    out.known |= KfMrtMask | KfColorAttachments;

    // PipelineCache::FillColorTargets: the formats and the min/max self-scale of every bound
    // target, before the fragment stage's exports decide which ones are kept.
    const bool no_color_exports =
        ext && (draw.ps_pgm == 0 || draw.shader_mask == 0);
    for (u32 cb = 0; !no_color_exports && cb < Gcn::NUM_COLOR_BUFFERS; ++cb) {
        if (!bound(cb)) {
            continue;
        }
        const Gcn::ColorBuffer cbuf = ColorTarget(draw, cb);
        auto& target = out.key.color_buffers[cb];
        target.data_format = cbuf.GetDataFmt();
        target.num_format = cbuf.GetNumberFmt();
        target.num_conversion = cbuf.GetNumberConversion();
        target.export_format = export_format.GetFormat(cb);
        target.swizzle = cbuf.Swizzle();
        const auto blend = FromWord<Gcn::BlendControl>(draw.blend[cb]);
        const bool pick_extreme = blend.color_func == Gcn::BlendControl::BlendFunc::Min ||
                                  blend.color_func == Gcn::BlendControl::BlendFunc::Max;
        target.blend_self_scale =
            blend.enable && !cbuf.info.blend_bypass && pick_extreme &&
            blend.color_src_factor == Gcn::BlendControl::BlendFactor::SrcColor &&
            blend.color_dst_factor == Gcn::BlendControl::BlendFactor::DstColor;
    }
    // ... and the targets the fragment stage does not write are dropped.
    u8 color_samples = 0;
    bool uniform_color_samples = true;
    for (u32 cb = 0; cb < out.key.num_color_attachments; ++cb) {
        if (!bound(cb)) {
            continue;
        }
        if ((out.key.mrt_mask & (1u << cb)) == 0) {
            std::memset(&out.key.color_buffers[cb], 0, sizeof(Shader::PsColorBuffer));
            continue;
        }
        const Gcn::ColorBuffer cbuf = ColorTarget(draw, cb);
        const auto blend = FromWord<Gcn::BlendControl>(draw.blend[cb]);
        if (blend.enable && !cbuf.info.blend_bypass) {
            out.key.blend_controls[cb] = blend;
        }
        out.key.write_masks[cb] =
            keep_tmask_zero
                ? (vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
                   vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA)
                : vk::ColorComponentFlags{
                      out.key.color_buffers[cb].swizzle.ApplyMask(target_mask.GetMask(cb))};
        const u8 previous = std::exchange(color_samples, u8(cbuf.NumSamples()));
        if (previous != 0 && previous != color_samples) {
            uniform_color_samples = false;
        }
        out.key.color_samples[cb] = color_samples;
        out.key.num_samples = std::max(out.key.num_samples, color_samples);
    }
    // The motion attachment is the upscaler's selection on stage B, not a register, but the key it
    // compiled carries the synthetic target: without it the pipeline lookup (a byte compare)
    // never finds a motion draw's pipeline.
    if (any_motion) {
        PipelineStore::FillMotionTarget(out.key);
    }
    out.known |= KfColorTargets | KfBlendControls | KfWriteMasks;
    // The mixed-sample device fixup is the one thing in the sample counts the record cannot know:
    // it applies only when the targets disagree with each other or with the depth buffer.
    if (color_samples == 0 ||
        (uniform_color_samples && color_samples == out.key.depth_samples)) {
        out.known |= KfSamples;
    }
    if (color_samples != 0) {
        // The device fixup of PipelineCache::RefreshGraphicsKey, with the capabilities the
        // rasterizer published (the shadow has no instance).
        const bool depth_mismatch = db_enabled && color_samples != out.key.depth_samples;
        if ((!uniform_color_samples && !sample_caps_any.load(std::memory_order_relaxed)) ||
            (uniform_color_samples && depth_mismatch &&
             !sample_caps_depth.load(std::memory_order_relaxed))) {
            out.key.color_samples.fill(out.key.depth_samples);
            out.key.num_samples = out.key.depth_samples;
        }
    }

    // The motion attachment is the upscaler's selection on stage B (a vertex buffer shape rule),
    // not a register: neither the mask nor the exports can be named from the record.
    out.known &= ~KfMotionVectors;
    out.known |= KfV2Stages; // the injection flag is host-side and masked in the comparison
    out.valid = true;
    counters.build_cycles += __rdtsc() - t0;
    return out;
}

u32 DiffFields(const RecordKey& record, const GraphicsPipelineKey& stage_b, u32& known) {
    known = record.known;
    // A motion draw adds an attachment the record has no register for; its key fields are not
    // comparable (counted, not hidden).
    if (stage_b.motion_vectors != 0) {
        known &= ~(KfMrtMask | KfColorAttachments | KfColorTargets | KfWriteMasks | KfBlendControls |
                   KfSamples);
    }
    // Without dynamic vertex input the pipeline is specialized on the attribute formats: only
    // knowable from the fetch V#s and the device feature, so it is compared only when stage B
    // declares none (the dynamic-input path leaves them zero).
    const bool any_format = std::any_of(stage_b.vertex_buffer_formats.begin(),
                                        stage_b.vertex_buffer_formats.end(),
                                        [](vk::Format f) { return f != vk::Format::eUndefined; });
    if (any_format) {
        known &= ~KfVertexFormats;
    } else {
        known |= KfVertexFormats;
    }

    u32 diff = 0;
    if ((known & KfStageHashes) != 0) {
        // stage_hashes has MaxShaderStages entries; walking further reads the next key fields as
        // hashes (and would flag every draw whose vertex formats are specialised).
        for (u32 stage = 0; stage < MaxShaderStages; ++stage) {
            if ((record.admitted & (1u << stage)) == 0) {
                // The pipeline key names a stage the record does not: the key cannot be equal.
                if (stage_b.stage_hashes[stage] != 0) {
                    diff |= KfStageHashes;
                }
                continue;
            }
            if (record.key.stage_hashes[stage] != stage_b.stage_hashes[stage]) {
                diff |= KfStageHashes;
            }
        }
    }
    if ((known & KfVertexFormats) != 0 &&
        record.key.vertex_buffer_formats != stage_b.vertex_buffer_formats) {
        diff |= KfVertexFormats;
    }
    if ((known & KfPatchPoints) != 0 &&
        record.key.patch_control_points != stage_b.patch_control_points) {
        diff |= KfPatchPoints;
    }
    if ((known & KfColorAttachments) != 0 &&
        record.key.num_color_attachments != stage_b.num_color_attachments) {
        diff |= KfColorAttachments;
    }
    if ((known & KfMrtMask) != 0 && record.key.mrt_mask != stage_b.mrt_mask) {
        diff |= KfMrtMask;
    }
    if ((known & KfColorTargets) != 0 && record.key.color_buffers != stage_b.color_buffers) {
        diff |= KfColorTargets;
    }
    if ((known & KfBlendControls) != 0 &&
        record.key.blend_controls != stage_b.blend_controls) {
        diff |= KfBlendControls;
    }
    if ((known & KfWriteMasks) != 0 && record.key.write_masks != stage_b.write_masks) {
        diff |= KfWriteMasks;
    }
    if ((known & KfCbShaderMask) != 0 &&
        record.key.cb_shader_mask.raw != stage_b.cb_shader_mask.raw) {
        diff |= KfCbShaderMask;
    }
    if ((known & KfLogicOp) != 0 && record.key.logic_op != stage_b.logic_op) {
        diff |= KfLogicOp;
    }
    if ((known & KfSamples) != 0 &&
        (record.key.num_samples != stage_b.num_samples ||
         record.key.depth_samples != stage_b.depth_samples ||
         record.key.color_samples != stage_b.color_samples)) {
        diff |= KfSamples;
    }
    if ((known & KfV2Stages) != 0) {
        constexpr u32 kMask =
            ~(Shader::AbiV2::ModPushStageBit); // the injection is host-side, unseen by the record
        if ((record.key.v2_stages & kMask) != (stage_b.v2_stages & kMask)) {
            diff |= KfV2Stages;
        }
    }
    if ((known & KfZFormat) != 0 && record.key.z_format != stage_b.z_format) {
        diff |= KfZFormat;
    }
    if ((known & KfStencilFormat) != 0 && record.key.stencil_format != stage_b.stencil_format) {
        diff |= KfStencilFormat;
    }
    if ((known & KfDepthClamp) != 0 && record.key.depth_clamp_enable != stage_b.depth_clamp_enable) {
        diff |= KfDepthClamp;
    }
    if ((known & KfDepthClip) != 0 && record.key.depth_clip_enable != stage_b.depth_clip_enable) {
        diff |= KfDepthClip;
    }
    if ((known & KfClipSpace) != 0 && record.key.clip_space != stage_b.clip_space) {
        diff |= KfClipSpace;
    }
    if ((known & KfProvoking) != 0 && record.key.provoking_vtx_last != stage_b.provoking_vtx_last) {
        diff |= KfProvoking;
    }
    if ((known & KfPrimType) != 0 && record.key.prim_type != stage_b.prim_type) {
        diff |= KfPrimType;
    }
    if ((known & KfPolygonMode) != 0 && record.key.polygon_mode != stage_b.polygon_mode) {
        diff |= KfPolygonMode;
    }
    return diff;
}

void NoteJoin(const RecordKey& record, const GraphicsPipelineKey& stage_b) {
    ++counters.joined;
    // The class 2b denominator is every draw stage B took on the Ready path, including the ones
    // the record cannot name: a missing record is a miss of the key capture, not an exclusion.
    const bool b_ready = (stage_b.v2_stages & Shader::AbiV2::ReadyStageBit) != 0;
    if (b_ready) {
        ++counters.stage_b_ready;
    }
    if (!record.valid) {
        ++counters.no_record;
        // A stage the pipeline names without an admission slot is a Ready-capture coverage hole,
        // not a key mismatch: counted separately.
        for (u32 stage = 0; stage < MaxShaderStages; ++stage) {
            if (stage_b.stage_hashes[stage] != 0) {
                ++counters.stage_no_slot[stage];
            }
        }
        return;
    }
    if (stage_b.motion_vectors != 0) {
        ++counters.motion;
    }
    u32 known = 0;
    const u32 diff = DiffFields(record, stage_b, known);
    // The record is valid but may still omit a stage the key names; DiffFields counts that as a
    // mismatch, and the stage table gets the coverage hole.
    for (u32 stage = 0; stage < MaxShaderStages; ++stage) {
        if (stage_b.stage_hashes[stage] != 0 && (record.admitted & (1u << stage)) == 0) {
            ++counters.stage_no_slot[stage];
        }
    }
    if (b_ready && diff == 0) {
        ++counters.stage_b_ready_equal;
    }
    constexpr u32 kBothStages = (1u << u32(Shader::SwStage::Vertex)) |
                                (1u << u32(Shader::SwStage::Fragment));
    const bool r_ready = (record.admitted & kBothStages) == kBothStages &&
                         (record.key.v2_stages & Shader::AbiV2::ReadyStageBit) != 0;
    if (r_ready) {
        ++counters.record_ready;
        counters.record_ready_equal += diff == 0;
        if (b_ready) {
            ++counters.record_ready_b_ready;
            counters.record_ready_b_ready_equal += diff == 0;
        } else {
            ++counters.record_ready_b_not_ready;
        }
    }
    for (u32 field = 0; field < KfCount; ++field) {
        if ((known & (1u << field)) == 0) {
            continue;
        }
        ++counters.compared[field];
        if (b_ready) {
            ++counters.compared_ready[field];
        }
        if ((diff & (1u << field)) != 0) {
            ++counters.differ[field];
            if (b_ready) {
                ++counters.differ_ready[field];
            }
        }
    }
    for (u32 stage = 0; stage < MaxShaderStages; ++stage) {
        if ((record.admitted & (1u << stage)) == 0) {
            continue;
        }
        ++counters.stage_compared[stage];
        if (record.key.stage_hashes[stage] != stage_b.stage_hashes[stage]) {
            ++counters.stage_differ[stage];
        }
    }
    if (diff == 0) {
        ++counters.full_equal;
    } else {
        ++counters.full_diff;
        if (counters.sample_count < counters.samples.size()) {
            Counters::Sample& sample = counters.samples[counters.sample_count++];
            sample.admitted = record.admitted;
            sample.record_v2 = record.key.v2_stages;
            sample.stage_b_v2 = stage_b.v2_stages;
            sample.record_hash = record.key.stage_hashes;
            sample.stage_b_hash = stage_b.stage_hashes;
        }
    }
}

void Report() {
    if (!Enabled() || counters.joined == 0) {
        return;
    }
    const double hz = double(BineHost::TscFrequency());
    const auto pct = [](u64 part, u64 whole) {
        return whole ? 100.0 * double(part) / double(whole) : 0.0;
    };
    std::printf("Ready key shadow: %llu draws joined, %.2f%% with an admission record (%llu "
                "without); full key equal %.2f%% of those (draws with motion %llu); among stage B "
                "Ready keys %.2f%% (%llu joined, %llu equal)\n",
                (unsigned long long)counters.joined,
                pct(counters.joined - counters.no_record, counters.joined),
                (unsigned long long)counters.no_record,
                pct(counters.full_equal, counters.joined - counters.no_record),
                (unsigned long long)counters.motion,
                pct(counters.stage_b_ready_equal, counters.stage_b_ready),
                (unsigned long long)counters.stage_b_ready,
                (unsigned long long)counters.stage_b_ready_equal);
    if (counters.published_stages != 0) {
        std::printf("  stage B variant publication: %llu stages (Ready %llu, plain/table %llu)\n",
                    (unsigned long long)counters.published_stages,
                    (unsigned long long)counters.published_ready_stages,
                    (unsigned long long)counters.published_plain_stages);
    }
    std::printf("  record Ready keys %llu: equal %.2f%%; stage B Ready %llu (equal %.2f%%), "
                "stage B not Ready %llu\n",
                (unsigned long long)counters.record_ready,
                pct(counters.record_ready_equal, counters.record_ready),
                (unsigned long long)counters.record_ready_b_ready,
                pct(counters.record_ready_b_ready_equal, counters.record_ready_b_ready),
                (unsigned long long)counters.record_ready_b_not_ready);
    std::printf("  per field (compared/differ):");
    for (u32 field = 0; field < KfCount; ++field) {
        if (counters.compared[field] == 0) {
            continue;
        }
        std::printf(" %s %llu/%llu", FieldName(field),
                    (unsigned long long)counters.compared[field],
                    (unsigned long long)counters.differ[field]);
    }
    std::printf("\n  stages (hash equal/differ, stage B named and the record omitted it):");
    static constexpr const char* kStageNames[] = {"fs", "tcs", "tes", "vs", "gs", "cs", "?", "?"};
    for (u32 stage = 0; stage < 8; ++stage) {
        if (counters.stage_compared[stage] == 0 && counters.stage_no_slot[stage] == 0) {
            continue;
        }
        std::printf(" %s %llu/%llu (%llu)", kStageNames[stage],
                    (unsigned long long)(counters.stage_compared[stage] -
                                         counters.stage_differ[stage]),
                    (unsigned long long)counters.stage_differ[stage],
                    (unsigned long long)counters.stage_no_slot[stage]);
    }
    std::printf("  per field, stage B Ready keys (compared/differ):");
    for (u32 field = 0; field < KfCount; ++field) {
        if (counters.compared_ready[field] == 0) {
            continue;
        }
        std::printf(" %s %llu/%llu", FieldName(field),
                    (unsigned long long)counters.compared_ready[field],
                    (unsigned long long)counters.differ_ready[field]);
    }
    std::printf("\n  admission entries per draw:");
    for (u32 count = 0; count <= 8; ++count) {
        if (counters.stage_count_hist[count] != 0) {
            std::printf(" %u:%llu", count, (unsigned long long)counters.stage_count_hist[count]);
        }
    }
    std::printf("; draws naming a stage:");
    for (u32 stage = 0; stage < 8; ++stage) {
        if (counters.stage_present[stage] != 0) {
            std::printf(" %s %llu (multi %llu)", kStageNames[stage],
                        (unsigned long long)counters.stage_present[stage],
                        (unsigned long long)counters.stage_multi[stage]);
        }
    }
    std::printf("\n");
    for (u64 i = 0; i < counters.sample_count; ++i) {
        const Counters::Sample& sample = counters.samples[i];
        std::printf("  sample diff: admitted %#x record v2 %#x stage B v2 %#x; hashes record vs "
                    "%#llx fs %#llx, stage B vs %#llx fs %#llx\n",
                    sample.admitted, sample.record_v2, sample.stage_b_v2,
                    (unsigned long long)sample.record_hash[u32(Shader::SwStage::Vertex)],
                    (unsigned long long)sample.record_hash[u32(Shader::SwStage::Fragment)],
                    (unsigned long long)sample.stage_b_hash[u32(Shader::SwStage::Vertex)],
                    (unsigned long long)sample.stage_b_hash[u32(Shader::SwStage::Fragment)]);
    }
    std::printf("\n  cost: key build %.1f ns/draw on the fold thread\n",
                counters.builds && hz > 0.0
                    ? double(counters.build_cycles) / double(counters.builds) / hz * 1e9
                    : 0.0);
    std::fflush(stdout);
}

} // namespace Vulkan::ReadyKeyShadow
