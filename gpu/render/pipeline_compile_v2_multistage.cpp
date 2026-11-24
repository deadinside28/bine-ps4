// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: BB_V2_MULTISTAGE, the whole LsHs (local+hull+domain) or EsGs
// (export+geometry) pipeline through the v2 translator. One module per software stage, each keyed
// by its program, its stage and the draw state it was built from (the tessellation constants or
// the copy shader's ring map are part of it). A configuration is taken as a whole: if any stage
// has no equivalent module, the selection stays on the old modules.

#include <algorithm>
#include <array>
#include <bit>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "common/hash.h"
#include "gnm_lib/bbport_gnm_ready.h"
#include "render/pass_record.h"
#include "render/pipeline_cache.h"
#include "render/pipeline_store.h"
#include "render/ready_draw_pool.h"
#include "render/ready_key_shadow.h"
#include "render/shader_v2.h"
#include "render/v2_float_modes.h"
#include "render/v2_ready.h"
#include "shader/abi_v2/ready.h"
#include "shader/ir/attribute.h"
#include "shader/v2/inject.h"
#include "shader/v2/spirv/spirv.h"

namespace Vulkan {

namespace {

using GcnV2::Spirv::GeometryInfo;
using GcnV2::Spirv::GeometryInputPrimitive;
using GcnV2::Spirv::GeometryOutput;
using GcnV2::Spirv::GeometryOutputPrimitive;
using GcnV2::Spirv::TessellationInfo;

/// VGT_PRIMITIVE_TYPE as the Vulkan input topology a geometry program's input arrays hold. The
/// tessellated configurations draw through generated stages and never reach a geometry module.
bool ToGeometryInput(Gcn::PrimitiveType primitive, GeometryInputPrimitive& out) {
    switch (primitive) {
    case Gcn::PrimitiveType::PointList:
        out = GeometryInputPrimitive::Points;
        return true;
    case Gcn::PrimitiveType::LineList:
    case Gcn::PrimitiveType::LineStrip:
        out = GeometryInputPrimitive::Lines;
        return true;
    case Gcn::PrimitiveType::TriangleList:
    case Gcn::PrimitiveType::TriangleStrip:
    case Gcn::PrimitiveType::TriangleFan:
        out = GeometryInputPrimitive::Triangles;
        return true;
    case Gcn::PrimitiveType::AdjLineList:
    case Gcn::PrimitiveType::AdjLineStrip:
        out = GeometryInputPrimitive::LinesAdjacency;
        return true;
    case Gcn::PrimitiveType::AdjTriangleList:
    case Gcn::PrimitiveType::AdjTriangleStrip:
        out = GeometryInputPrimitive::TrianglesAdjacency;
        return true;
    default:
        return false;
    }
}

/// VGT_GS_OUT_TYPE as the topology the geometry program emits.
bool ToGeometryOutput(Gcn::GsOutputPrimitiveType primitive, GeometryOutputPrimitive& out) {
    switch (primitive) {
    case Gcn::GsOutputPrimitiveType::PointList:
        out = GeometryOutputPrimitive::Points;
        return true;
    case Gcn::GsOutputPrimitiveType::LineStrip:
        out = GeometryOutputPrimitive::LineStrip;
        return true;
    case Gcn::GsOutputPrimitiveType::TriangleStrip:
        out = GeometryOutputPrimitive::TriangleStrip;
        return true;
    }
    return false;
}

/// Every field of the tessellation state is module content (the LDS addressing, the execution
/// modes and the factor-buffer register), so the whole struct is hashed field by field.
u64 TessellationStateHash(const TessellationInfo& tess) {
    u64 hash = 0;
    const auto add = [&hash](u64 value) { hash = HashCombine(hash, value); };
    add(tess.constants.ls_stride);
    add(tess.constants.hs_cp_stride);
    add(tess.constants.num_patches);
    add(tess.constants.hs_output_base);
    add(tess.constants.patch_const_size);
    add(tess.constants.patch_const_base);
    add(tess.constants.patch_output_size);
    add(std::bit_cast<u32>(tess.constants.off_chip_tessellation_factor_threshold));
    add(tess.constants.first_edge_tess_factor_index);
    add(u32(tess.primitive));
    add(u32(tess.partitioning));
    add(u32(tess.topology));
    add(tess.input_control_points);
    add(tess.output_control_points);
    add(tess.factor_buffer_sgpr);
    return hash;
}

/// The geometry module's topologies, counts and ring map: the ring offsets are where the copy
/// shader reads each output, so a draw with another copy shader is another module.
u64 GeometryStateHash(const GeometryInfo& geometry) {
    u64 hash = 0;
    const auto add = [&hash](u64 value) { hash = HashCombine(hash, value); };
    add(u32(geometry.in_primitive));
    add(u32(geometry.out_primitive));
    add(geometry.input_vertices);
    add(geometry.output_vertices);
    add(geometry.ring_vertices);
    add(geometry.dwords_per_vertex);
    add(geometry.invocations);
    add(geometry.outputs.size());
    for (const auto& output : geometry.outputs) {
        add(output.ring_offset);
        add(output.location);
        add(output.component);
        add(output.position ? 1u : 0u);
    }
    return hash;
}

const char* StageLabel(Shader::SwStage stage) {
    switch (stage) {
    case Shader::SwStage::Fragment:
        return "ps";
    case Shader::SwStage::TessellationControl:
        return "hs";
    case Shader::SwStage::TessellationEval:
        return "ds";
    case Shader::SwStage::Vertex:
        return "vs";
    case Shader::SwStage::Geometry:
        return "gs";
    case Shader::SwStage::Compute:
        return "cs";
    }
    return "?";
}

/// Vertices per input primitive: the size of the program's gl_in arrays.
u8 InputVertices(GeometryInputPrimitive primitive) {
    switch (primitive) {
    case GeometryInputPrimitive::Points:
        return 1;
    case GeometryInputPrimitive::Lines:
        return 2;
    case GeometryInputPrimitive::LinesAdjacency:
        return 4;
    case GeometryInputPrimitive::Triangles:
        return 3;
    case GeometryInputPrimitive::TrianglesAdjacency:
        return 6;
    }
    return 3;
}

} // namespace

void PipelineCache::TryV2MultiStage(PipelineSelection& selection) {
    auto& key = selection.graphics_key;
    const auto& regs = *selection.regs;
    using Vgt = Gcn::ShaderStageEnable::VgtStages;
    const auto mode = regs.stage_enable.raw;
    const bool tess_mode = mode == Vgt::LsHs;
    const bool geometry_mode = mode == Vgt::EsGs;
    if (!tess_mode && !geometry_mode) {
        return;
    }
    const bool worker = selection.worker != nullptr;
    // The stage hashes before the v2 modules replace them: the preload needs the old
    // Program::info behind each v2 stage.
    const auto old_hashes = key.stage_hashes;
    const auto* fs = selection.infos[u32(Shader::SwStage::Fragment)];
    const u64 fs_pgm_hash = fs != nullptr ? fs->pgm_hash : 0;
    const auto* vs = selection.infos[u32(Shader::SwStage::Vertex)];
    const auto refuse = [&](std::string reason) {
        if (worker) {
            return;
        }
        ShaderV2::NotePair(false, reason);
        ShaderV2::NotePairDraw(vs != nullptr ? vs->pgm_hash : 0, fs_pgm_hash, std::move(reason));
    };
    // The multistage modules do not reproduce the motion-vector stores (the pair path's
    // fragment motion emitter is off by default too), and a mod injection rewrites one stage's
    // code against a layout the other stages do not know: both keep the whole configuration old.
    if (key.motion_vectors != 0) {
        if (ShaderV2::ReadyGeomTessWanted()) {
            selection.ready_refusal = ShaderV2::ReadyRefusal::Motion;
        }
        refuse("multistage_motion");
        return;
    }
    GcnV2::Inject::Poll();
    if (!GcnV2::Inject::Empty()) {
        if (ShaderV2::ReadyGeomTessWanted()) {
            selection.ready_refusal = ShaderV2::ReadyRefusal::Injection;
        }
        refuse("multistage_mod");
        return;
    }
    const auto* hs = selection.infos[u32(Shader::SwStage::TessellationControl)];
    const auto* ds = selection.infos[u32(Shader::SwStage::TessellationEval)];
    const auto* gs = selection.infos[u32(Shader::SwStage::Geometry)];
    if (vs == nullptr) {
        refuse("multistage_missing_local_or_export");
        return;
    }
    // Every stage of the configuration has its own bound images and samplers: the v2 image type
    // is module content, so a stage sampling an MSAA view, a number conversion or a sharp post
    // op keeps the whole configuration on the old modules.
    std::string image_reason;
    for (const Shader::Info* info : {vs, hs, ds, gs, fs}) {
        if (info != nullptr && !ShaderV2::StageImagesCompatible(*info, image_reason)) {
            refuse("multistage_images: " + image_reason);
            return;
        }
    }

    TessellationInfo tess{};
    if (tess_mode) {
        if (hs == nullptr || ds == nullptr) {
            refuse(hs == nullptr ? "multistage_missing_hull" : "multistage_missing_domain");
            return;
        }
        // The driver's tessellation-constants buffer is guest memory the hull stage reads through
        // its user data; without the register the stride is unknown and the LDS addressing of
        // every control-point read would be a guess (the old frontend asserts here).
        if (hs->tess_consts_dword_offset < 0) {
            refuse("tess_constants");
            return;
        }
        hs->ReadTessConstantBuffer(tess.constants);
        // A zero stride or a per-patch size that is not a whole number of 16-byte attributes
        // would make the module read the wrong control point or attribute.
        if (tess.constants.ls_stride == 0 || tess.constants.hs_cp_stride == 0 ||
            (tess.constants.patch_const_size % 16) != 0) {
            refuse("tess_constants");
            return;
        }
        const auto& hs_runtime = selection.runtime_infos[u32(Shader::SwStage::TessellationControl)];
        const auto& ds_runtime = selection.runtime_infos[u32(Shader::SwStage::TessellationEval)];
        // The factor-buffer base follows the user data (an off-chip hull adds one SGPR for it):
        // the hull's stores are the gl_TessLevel* outputs when their scalar offset names it.
        tess.factor_buffer_sgpr =
            hs_runtime.props.num_user_data + (hs_runtime.sw.tcs.offchip_lds_enable ? 1u : 0u);
        tess.primitive = hs_runtime.sw.tcs.tess_type;
        tess.partitioning = ds_runtime.sw.tes.tess_partitioning;
        tess.topology = ds_runtime.sw.tes.tess_topology;
        tess.input_control_points = hs_runtime.sw.tcs.num_input_control_points;
        // A passthrough hull writes no control points: no output region, equal strides and one
        // thread. The runtime info this gate gets carries the thread count but not the strides
        // (they come from the per-draw constants), so the constants decide here rather than
        // SwTessControlRuntimeInfo::IsPassthrough on half-filled fields.
        const bool hull_passthrough = tess.constants.hs_output_base == 0 &&
                                      tess.constants.ls_stride == tess.constants.hs_cp_stride &&
                                      hs_runtime.sw.tcs.num_threads == 1;
        tess.output_control_points = hull_passthrough ? tess.input_control_points
                                                      : hs_runtime.sw.tcs.num_threads;
        if (tess.input_control_points == 0 || tess.output_control_points == 0) {
            refuse("tess_state");
            return;
        }
    }

    GeometryInfo geometry{};
    std::vector<GeometryOutput> geometry_outputs;
    if (geometry_mode) {
        if (gs == nullptr) {
            refuse("multistage_missing_geometry");
            return;
        }
        const auto& gs_runtime = selection.runtime_infos[u32(Shader::SwStage::Geometry)];
        const auto& copy = gs->gs_copy_data;
        if (!ToGeometryInput(regs.primitive_type, geometry.in_primitive)) {
            refuse("geometry_primitive");
            return;
        }
        if (!ToGeometryOutput(gs_runtime.hw.gs.out_primitive[0], geometry.out_primitive)) {
            refuse("geometry_out_primitive");
            return;
        }
        geometry.input_vertices = InputVertices(geometry.in_primitive);
        geometry.output_vertices = gs_runtime.hw.gs.output_vertices;
        geometry.invocations = gs_runtime.hw.gs.num_invocations;
        geometry.ring_vertices = copy.output_vertices;
        // The ring item is either the register's size or the components the copy shader reads,
        // whichever is larger: a store past it would land in the next vertex's item.
        geometry.dwords_per_vertex =
            std::max<u32>(regs.vgt_gs_vert_itemsize[0], copy.num_comps);
        if (geometry.output_vertices == 0 || geometry.ring_vertices == 0 ||
            geometry.dwords_per_vertex == 0) {
            refuse("geometry_state");
            return;
        }
        // The copy shader's attr_map names where it reads each exported component from the ring;
        // the module's stores have to land on those ring offsets. A program that exports no
        // parameter and no position has no output map at all, which is still a valid module.
        const u32 ring_component = geometry.ring_vertices * 4;
        const u64 ring_bytes =
            u64(geometry.output_vertices) * geometry.dwords_per_vertex * 4;
        geometry_outputs.reserve(copy.attr_map.size());
        for (const auto& [offset, entry] : copy.attr_map) {
            GeometryOutput output{};
            const u64 folded = (u64(offset / ring_component) * ring_component) % ring_bytes;
            output.ring_offset = u32(folded * 16);
            output.position = Shader::IR::IsPosition(entry.first);
            if (!output.position) {
                if (entry.first < Shader::IR::Attribute::Param0) {
                    // A system value the copy shader reads this way has no location: guessing one
                    // would write another output.
                    refuse("geometry_attribute");
                    return;
                }
                output.location = u16(u32(entry.first) - u32(Shader::IR::Attribute::Param0));
            }
            output.component = u8(entry.second);
            geometry_outputs.push_back(output);
        }
        geometry.outputs = geometry_outputs;
    }
    const TessellationInfo* tess_ptr = tess_mode ? &tess : nullptr;
    const GeometryInfo* geometry_ptr = geometry_mode ? &geometry : nullptr;

    const auto float_modes_for = [&](Shader::SwStage sw) {
        const auto& runtime = selection.runtime_infos[u32(sw)];
        const auto* info = selection.infos[u32(sw)];
        return ShaderV2::MakeFloatModes(
            runtime.props.fp_denorm_mode32, runtime.props.fp_denorm_mode16_64,
            runtime.props.fp_round_mode32, runtime.props.fp_round_mode16_64, profile,
            info != nullptr && info->uses_fp16, info != nullptr && info->uses_fp64);
    };
    // One module per stage: the program, the switch-independent draw state of the stage itself
    // and the pipeline-wide tessellation/ring state are module content, so all of it is hashed.
    const auto stage_state = [&](const Shader::Info& info, std::span<const u32> code, u64 base,
                                 u64 pipeline_state) {
        u64 hash = HashCombine(base, pipeline_state);
        hash = HashCombine(hash, ShaderV2::FloatModesHash(float_modes_for(info.sw_stage)));
        hash = HashCombine(hash, ShaderV2::BufferFormatsState(info));
        hash = HashCombine(hash, ShaderV2::TableFormatsState(info, code));
        return hash;
    };
    const u64 pipeline_state =
        tess_mode ? TessellationStateHash(tess) : GeometryStateHash(geometry);

    std::string state_reason;
    GcnV2::Spirv::VertexStageInfo vs_state{};
    u64 vs_state_hash = 0;
    const std::span<const u32> vs_code =
        tess_mode ? Gcn::GetParams(regs.ls_program).code : Gcn::GetParams(regs.es_program).code;
    if (!ShaderV2::BuildVertexStageInfo(*vs, selection.runtime_infos[u32(Shader::SwStage::Vertex)],
                                        profile, regs.vs_output_control, regs.clip_user_data,
                                        vs_code, vs_state, state_reason)) {
        refuse("multistage_stage_state: " + state_reason);
        return;
    }
    vs_state_hash = ShaderV2::VertexStageHash(vs_state) ^
                    (profile.needs_buffer_offsets ? (1ull << 63) : 0);

    // The hull and geometry carrier modules bind their own images/samplers; the domain builds the
    // same vertex-class state as a vertex program (position epilogue and export map) but has no
    // fetch shader.
    GcnV2::Spirv::VertexStageInfo hs_carrier{};
    GcnV2::Spirv::VertexStageInfo ds_state{};
    u64 hs_state_hash = 0;
    u64 ds_state_hash = 0;
    if (tess_mode) {
        const auto hs_code = Gcn::GetParams(regs.hs_program).code;
        if (!ShaderV2::BuildAuxStageImageSpecs(*hs, hs_code, hs_carrier, state_reason)) {
            refuse("multistage_stage_state: " + state_reason);
            return;
        }
        // The carrier's image and sampler lists come from the draw's T#/S# (the view dimension,
        // the texel class, the degamma bit), so they are module content and belong to the key.
        hs_state_hash = ShaderV2::VertexStageHash(hs_carrier) ^
                        (profile.needs_buffer_offsets ? (1ull << 63) : 0);
        const auto ds_code = Gcn::GetParams(regs.vs_program).code;
        if (!ShaderV2::BuildVertexStageInfo(
                *ds, selection.runtime_infos[u32(Shader::SwStage::TessellationEval)], profile,
                regs.vs_output_control, regs.clip_user_data, ds_code, ds_state, state_reason)) {
            refuse("multistage_stage_state: " + state_reason);
            return;
        }
        ds_state_hash = ShaderV2::VertexStageHash(ds_state) ^
                        (profile.needs_buffer_offsets ? (1ull << 63) : 0);
    }
    GcnV2::Spirv::VertexStageInfo gs_carrier{};
    u64 gs_state_hash = 0;
    if (geometry_mode) {
        const auto gs_code = Gcn::GetParams(regs.gs_program).code;
        if (!ShaderV2::BuildAuxStageImageSpecs(*gs, gs_code, gs_carrier, state_reason)) {
            refuse("multistage_stage_state: " + state_reason);
            return;
        }
        gs_state_hash = ShaderV2::VertexStageHash(gs_carrier) ^
                        (profile.needs_buffer_offsets ? (1ull << 63) : 0);
    }

    GcnV2::Spirv::FragmentStageInfo fs_state{};
    u64 fs_state_hash = 0;
    if (fs != nullptr) {
        const auto fs_code = Gcn::GetParams(regs.ps_program).code;
        if (!ShaderV2::BuildFragmentStageInfo(*fs,
                                              selection.runtime_infos[u32(Shader::SwStage::Fragment)],
                                              profile, fs_code, fs_state, state_reason)) {
            refuse("multistage_stage_state: " + state_reason);
            return;
        }
        fs_state_hash = ShaderV2::FragmentStageHash(fs_state) ^
                        (profile.needs_buffer_offsets ? (1ull << 63) : 0);
    }

    const auto stage_addr_of = [&](Shader::SwStage sw) -> u64 {
        switch (sw) {
        case Shader::SwStage::Vertex:
            return reinterpret_cast<u64>(
                tess_mode ? regs.ls_program.Address() : regs.es_program.Address());
        case Shader::SwStage::TessellationControl:
            return reinterpret_cast<u64>(regs.hs_program.Address());
        case Shader::SwStage::TessellationEval:
            return reinterpret_cast<u64>(regs.vs_program.Address());
        case Shader::SwStage::Geometry:
            return reinterpret_cast<u64>(regs.gs_program.Address());
        case Shader::SwStage::Fragment:
            return reinterpret_cast<u64>(regs.ps_program.Address());
        default:
            return 0;
        }
    };
    const auto publish_multistage_chosen = [&](std::span<const Shader::SwStage> sw_list,
                                               std::span<const V2ProgramModule* const> mods,
                                               std::span<const u64> states, bool ready_set) {
        if (worker || (!ReadyKeyShadow::Enabled() && !ReadyDrawPool::Enabled() &&
                       !PassRecord::Enabled())) {
            return;
        }
        const u32 conditions = (u32(key.prim_type) & 0x1Fu) |
                               (fs != nullptr ? BbGnmReady::kChosenHasPs : 0u) |
                               (selection.indirect ? BbGnmReady::kChosenIndirect : 0u) |
                               (selection.motion ? BbGnmReady::kChosenMotion : 0u) |
                               (tess_mode ? BbGnmReady::kChosenLsHs : BbGnmReady::kChosenEsGs);
        for (size_t i = 0; i < sw_list.size(); ++i) {
            const u32 st = u32(sw_list[i]);
            if (key.stage_hashes[st] == 0) {
                continue;
            }
            const V2ProgramModule* mod = mods[i];
            const Shader::Info* info = selection.infos[st];
            u32 flags = 0;
            u32 bits = 0;
            if (mod != nullptr) {
                bits |= 1u << st;
                if (mod->ready) {
                    flags |= BbGnmReady::kStageReady;
                }
                if (mod->uses_flat_ud) {
                    flags |= BbGnmReady::kStageFlatUd;
                    bits |= Shader::AbiV2::FlatStageBit(st);
                }
            }
            if (ready_set) {
                bits |= Shader::AbiV2::ReadyStageBit;
            }
            BbGnmReady::PublishChosenStage({
                .pgm_addr = stage_addr_of(sw_list[i]),
                .pgm_hash = info != nullptr ? info->pgm_hash : 0,
                .stage_state = mod != nullptr ? mod->stage_state : states[i],
                .stage_hash = u64(key.stage_hashes[st]),
                .sw_stage = st,
                .flags = flags,
                .v2_bits = bits,
                .conditions = conditions,
                .valid = true,
            });
        }
    };

    struct PlannedStage {
        Shader::SwStage sw;
        const V2ProgramModule* module{};
        u64 key{};
        u64 state{};
    };
    std::array<PlannedStage, 4> planned{};
    u32 planned_count = 0;
    const auto plan = [&](Shader::SwStage sw, std::span<const u32> code, u64 state,
                          const GcnV2::Spirv::VertexStageInfo* vertex,
                          const GcnV2::Spirv::FragmentStageInfo* fragment, bool bindless) {
        const Shader::Info& info = *selection.infos[u32(sw)];
        u64 hash = stage_state(info, code, state, pipeline_state);
        hash = HashCombine(hash, u64(ShaderV2::EffectiveSubgroupSize(info, code, profile)));
        if (bindless) {
            hash = ShaderV2::BindlessStageState(info, hash);
        }
        const u64 stage_key = PipelineStore::ShaderV2ModuleKey(
            ShaderV2::StageHash(info.pgm_hash, u32(info.sw_stage), hash));
        if (!worker && ShaderV2::Allowed(info.pgm_hash)) {
            CompileV2Module(info, code, hash, vertex, fragment, float_modes_for(sw), nullptr,
                            /*table=*/false, /*tableDrawId=*/false, tess_ptr, geometry_ptr,
                            /*multistage=*/true);
        }
        planned[planned_count++] = {sw,
                                    ShaderV2::Allowed(info.pgm_hash)
                                        ? FindV2ModuleByKey(stage_key)
                                        : nullptr,
                                    stage_key, hash};
    };

    plan(Shader::SwStage::Vertex, vs_code, vs_state_hash, &vs_state, nullptr, /*bindless=*/true);
    if (tess_mode) {
        plan(Shader::SwStage::TessellationControl, Gcn::GetParams(regs.hs_program).code,
             hs_state_hash, &hs_carrier, nullptr, /*bindless=*/false);
        plan(Shader::SwStage::TessellationEval, Gcn::GetParams(regs.vs_program).code,
             ds_state_hash, &ds_state, nullptr, /*bindless=*/false);
    } else {
        plan(Shader::SwStage::Geometry, Gcn::GetParams(regs.gs_program).code, gs_state_hash,
             &gs_carrier, nullptr, /*bindless=*/false);
    }
    if (fs != nullptr) {
        plan(Shader::SwStage::Fragment, Gcn::GetParams(regs.ps_program).code, fs_state_hash,
             nullptr, &fs_state, /*bindless=*/true);
    }

    for (u32 index = 0; index < planned_count; ++index) {
        if (planned[index].module == nullptr) {
            refuse(fmt::format("multistage_not_generated:{} {}", StageLabel(planned[index].sw),
                               ShaderV2::ModuleRefusal(planned[index].key)));
            return;
        }
    }
    // The fragment stage reads what the last vertex-class producer exported. For LsHs that is
    // the domain program; for EsGs the copy shader (the VS program the geometry stage hands its
    // ring to) names where each varying lands.
    if (fs != nullptr) {
        std::string reason;
        for (u32 index = 0; index < planned_count; ++index) {
            const auto& stage = planned[index];
            if (stage.sw != Shader::SwStage::Fragment) {
                continue;
            }
            // A multi-stage pipeline's producer is a domain or copy shader, which never writes
            // the emulated clip-distance varying: the fragment module cannot read it there.
            if (!ShaderV2::FragmentStageCompatible(
                    *fs, selection.runtime_infos[u32(Shader::SwStage::Fragment)],
                    /*vs_motion_vectors=*/false, /*vs_clip_emulation=*/false, key.color_buffers,
                    profile, stage.module->interp, reason)) {
                refuse(std::move(reason));
                return;
            }
        }
    }

    // BB_V2_READY_GEOM_TESS: compile and gate Ready variants for every active stage of the
    // configuration after the Set 0 multistage modules are ready (so EnsureNonReadyFallback hits
    // pre-compiled non-Ready v2 modules). Every stage runs ReadyModule so its StagePublishInfo is
    // published on the first frame even if an image-bearing stage still awaits its first admission
    // scan.
    if (ShaderV2::ReadyGeomTessWanted() && V2Ready::FlatRootsUsable() && !suppress_ready_) {
        if (selection.motion) {
            selection.ready_refusal = ShaderV2::ReadyRefusal::Motion;
            selection.ready_refusal_stage = u32(Shader::SwStage::Vertex);
        } else if (selection.indirect) {
            selection.ready_refusal = ShaderV2::ReadyRefusal::Indirect;
            selection.ready_refusal_stage = u32(Shader::SwStage::Vertex);
        } else {
            struct ReadyPlanned {
                Shader::SwStage sw;
                const V2ProgramModule* module{};
                u64 key{};
                ShaderV2::ReadyRefusal refusal = ShaderV2::ReadyRefusal::None;
            };
            std::array<ReadyPlanned, 4> ready_planned{};
            u32 ready_count = 0;
            const auto plan_ready = [&](Shader::SwStage sw, std::span<const u32> code, u64 state,
                                        const GcnV2::Spirv::VertexStageInfo* vertex,
                                        const GcnV2::Spirv::FragmentStageInfo* fragment) {
                const Shader::Info& info = *selection.infos[u32(sw)];
                u64 hash = stage_state(info, code, state, pipeline_state);
                hash = HashCombine(hash, u64(ShaderV2::EffectiveSubgroupSize(info, code, profile)));
                u64 ready_key = 0;
                ShaderV2::ReadyRefusal refusal = ShaderV2::ReadyRefusal::Unknown;
                const V2ProgramModule* mod = ReadyModule(
                    info, code, hash, vertex, fragment, float_modes_for(sw), worker, ready_key,
                    &refusal, /*pulled=*/false, tess_ptr, geometry_ptr, /*multistage=*/true);
                ready_planned[ready_count++] = {sw, mod, ready_key, refusal};
            };
            plan_ready(Shader::SwStage::Vertex, vs_code, vs_state_hash, &vs_state, nullptr);
            if (tess_mode) {
                plan_ready(Shader::SwStage::TessellationControl,
                           Gcn::GetParams(regs.hs_program).code, hs_state_hash, &hs_carrier,
                           nullptr);
                plan_ready(Shader::SwStage::TessellationEval,
                           Gcn::GetParams(regs.vs_program).code, ds_state_hash, &ds_state, nullptr);
            } else {
                plan_ready(Shader::SwStage::Geometry, Gcn::GetParams(regs.gs_program).code,
                           gs_state_hash, &gs_carrier, nullptr);
            }
            if (fs != nullptr) {
                plan_ready(Shader::SwStage::Fragment, Gcn::GetParams(regs.ps_program).code,
                           fs_state_hash, nullptr, &fs_state);
            }
            bool all_ready = true;
            for (u32 i = 0; i < ready_count; ++i) {
                if (ready_planned[i].module == nullptr) {
                    if (all_ready) {
                        selection.ready_refusal = ready_planned[i].refusal;
                        selection.ready_refusal_stage = u32(ready_planned[i].sw);
                        selection.ready_refusal_detail = u8(ShaderV2::ReadyResourceDetailOf(
                            ShaderV2::ModuleRefusal(ready_planned[i].key)));
                    }
                    all_ready = false;
                }
            }
            if (all_ready) {
                u32 stages = Shader::AbiV2::ReadyStageBit;
                std::array<Shader::SwStage, 4> sw_list{};
                std::array<const V2ProgramModule*, 4> mod_list{};
                std::array<u64, 4> state_list{};
                for (u32 i = 0; i < ready_count; ++i) {
                    const auto& st = ready_planned[i];
                    const u32 slot = u32(st.sw);
                    selection.modules[slot] = st.module->module;
                    key.stage_hashes[slot] = st.key;
                    selection.v2_backing[slot] = old_hashes[slot];
                    selection.v2_descriptors[slot] = &st.module->descriptors;
                    selection.v2_motion[slot] = &st.module->motion;
                    selection.v2_upscale[slot] = st.module->upscale;
                    selection.v2_ready_stage_states[slot] = st.module->stage_state;
                    selection.v2_ready_root_masks[slot] = st.module->ready_root_mask;
                    selection.v2_ready_cpu_root_masks[slot] = st.module->ready_cpu_root_mask;
                    selection.v2_ready_const_only_root_masks[slot] =
                        st.module->ready_const_only_root_mask;
                    selection.v2_ready_root_bytes[slot] = st.module->ready_root_bytes;
                    selection.v2_ready_force_degamma[slot] = st.module->ready_force_degamma;
                    selection.v2_ready_has_images |= !st.module->ready_resources.empty();
                    if (st.sw == Shader::SwStage::TessellationControl) {
                        selection.v2_elided_tcs_factors = st.module->elided_tcs_factors;
                    }
                    stages |= 1u << slot;
                    sw_list[i] = st.sw;
                    mod_list[i] = st.module;
                    state_list[i] = st.module->stage_state;
                }
                key.v2_stages = stages;
                selection.ready_refusal = ShaderV2::ReadyRefusal::None;
                selection.ready_refusal_stage = 0xFF;
                publish_multistage_chosen(std::span{sw_list.data(), ready_count},
                                          std::span{mod_list.data(), ready_count},
                                          std::span{state_list.data(), ready_count}, true);
                if (!worker) {
                    ShaderV2::NotePair(true, {});
                }
                return;
            }
        }
    }

    // All stages or none: the selection and the pipeline key are only touched here.
    u32 stages = 0;
    std::array<Shader::SwStage, 4> plain_sw{};
    std::array<const V2ProgramModule*, 4> plain_mods{};
    std::array<u64, 4> plain_states{};
    for (u32 index = 0; index < planned_count; ++index) {
        const auto& stage = planned[index];
        const u32 slot = u32(stage.sw);
        selection.modules[slot] = stage.module->module;
        key.stage_hashes[slot] = stage.key;
        selection.v2_backing[slot] = old_hashes[slot];
        selection.v2_descriptors[slot] = &stage.module->descriptors;
        selection.v2_motion[slot] = &stage.module->motion;
        selection.v2_upscale[slot] = stage.module->upscale;
        if (stage.sw == Shader::SwStage::TessellationControl) {
            selection.v2_elided_tcs_factors = stage.module->elided_tcs_factors;
        }
        stages |= 1u << slot;
        if (stage.module->uses_flat_ud) {
            stages |= Shader::AbiV2::FlatStageBit(slot);
        }
        plain_sw[index] = stage.sw;
        plain_mods[index] = stage.module;
        plain_states[index] = stage.state;
    }
    key.v2_stages = stages;
    publish_multistage_chosen(std::span{plain_sw.data(), planned_count},
                              std::span{plain_mods.data(), planned_count},
                              std::span{plain_states.data(), planned_count}, false);
    if (!worker) {
        ShaderV2::NotePair(true, {});
    }
}

} // namespace Vulkan
