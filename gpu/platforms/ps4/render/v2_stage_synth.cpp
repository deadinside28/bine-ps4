// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include "render/v2_stage_synth.h"
#include "render/stage_state_hash.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <unordered_map>

#include "gcn/formats.h"
#include "platform/ps4_core_api.h"
#include "shader/profile.h"
#include "shader/runtime_info.h"
#include "shader/v2/decode/gcn_register_model.h"
#include "shader/v2/mem/common.h"
#include "shader/v2/plan/ready_root_spans.h"
#include "shader/v2/plan/wave32.h"

namespace Vulkan::ShaderV2 {

namespace {

constexpr u32 kUserDataBindingVertex = 65534u;
constexpr u32 kUserDataBindingFragment = 65535u;

[[nodiscard]] bool BindlessAll() {
    static const bool on = !bb_env_off("BB_V2_BINDLESS_ALL");
    return on;
}

enum class ValueUseClass : u8 {
    None = 0,
    Float = 1u << 0,
    Int = 1u << 1,
};

u8 ClassifyOpUse(GcnV2::Ps4Abi::Op op) noexcept {
    using Op = GcnV2::Ps4Abi::Op;
    switch (op) {
    case Op::FAdd:
    case Op::FSub:
    case Op::FMul:
    case Op::FFma:
    case Op::FMin:
    case Op::FMax:
    case Op::FMin3:
    case Op::FMax3:
    case Op::FMed3:
    case Op::FNeg:
    case Op::FAbs:
    case Op::FFloor:
    case Op::FCeil:
    case Op::FTrunc:
    case Op::FRndNe:
    case Op::FFract:
    case Op::FExp2:
    case Op::FLog2:
    case Op::FRcp:
    case Op::FRsqrt:
    case Op::FSqrt:
    case Op::FSin:
    case Op::FCos:
    case Op::FLdexp:
    case Op::FConvert:
    case Op::FIsNan:
    case Op::FIsInf:
    case Op::FPClass:
    case Op::FCmp:
    case Op::CvtFToI:
    case Op::CvtFToU:
    case Op::F32ToF16:
    case Op::Pack2xF16:
    case Op::PackNormU16:
    case Op::PackNormI16:
    case Op::PackU8:
    case Op::Export:
    case Op::ImageSample:
    case Op::ImageGather:
        return u8(ValueUseClass::Float);
    case Op::IAdd:
    case Op::ISub:
    case Op::IMul:
    case Op::IMulHi:
    case Op::IMin:
    case Op::IMax:
    case Op::IAbs:
    case Op::INeg:
    case Op::ICmp:
    case Op::And:
    case Op::Or:
    case Op::Xor:
    case Op::Not:
    case Op::Shl:
    case Op::ShrL:
    case Op::ShrA:
    case Op::BitReverse:
    case Op::BitCount:
    case Op::FindLsb:
    case Op::FindMsb:
    case Op::FindSMsb:
    case Op::Bfe:
    case Op::Bfi:
    case Op::Bfm:
    case Op::AlignBit:
    case Op::AlignByte:
    case Op::SadU32:
    case Op::Select:
    case Op::CvtIToF:
    case Op::CvtUToF:
        return u8(ValueUseClass::Int);
    default:
        return u8(ValueUseClass::None);
    }
}

/// Collects consumer Op classification for every Entry VGPR, propagating through trivial Copy/Phi
/// chains so we can distinguish FragCoord (float) from FrontFacing (int/bool) and Float vs Uint
/// vertex attributes.
std::unordered_map<u32, u8> AnalyzeEntryVgprUses(const GcnV2::Ps4Abi::IrProgram& ir) {
    std::unordered_map<u32, u32> value_to_entry_vgpr;
    const u32 val_count = ir.ValueCount();
    for (u32 vid = 0; vid < val_count; ++vid) {
        const auto val = ir.Value(vid);
        if (val.kind == GcnV2::Ps4Abi::ValueKind::Entry && val.var != GcnV2::Ps4Abi::NoVar) {
            const u16 v = u16(val.var);
            if (GcnV2::Ir::GcnReg::IsVgpr(v)) {
                value_to_entry_vgpr.emplace(vid, GcnV2::Ir::GcnReg::VgprIndex(v));
            }
        }
    }

    // Propagate Copy/Bitcast aliases to fixpoint so multi-hop copies retain their Entry VGPR.
    const u32 block_count = ir.BlockCount();
    bool changed = true;
    while (changed) {
        changed = false;
        for (u32 bi = 0; bi < block_count; ++bi) {
            const u32 inst_count = ir.Block(bi).inst_count;
            for (u32 ii = 0; ii < inst_count; ++ii) {
                const auto inst = ir.Inst(bi, ii);
                const auto args = ir.Args(inst);
                if (inst.result == GcnV2::Ps4Abi::NoValue || args.empty()) {
                    continue;
                }
                if (inst.op == GcnV2::Ps4Abi::Op::Copy || inst.op == GcnV2::Ps4Abi::Op::Bitcast) {
                    if (const auto it = value_to_entry_vgpr.find(args[0]);
                        it != value_to_entry_vgpr.end()) {
                        changed |= value_to_entry_vgpr.emplace(inst.result, it->second).second;
                    }
                }
            }
        }
    }

    std::unordered_map<u32, u8> vgpr_classes;
    for (u32 bi = 0; bi < block_count; ++bi) {
        const u32 inst_count = ir.Block(bi).inst_count;
        for (u32 ii = 0; ii < inst_count; ++ii) {
            const auto inst = ir.Inst(bi, ii);
            const u8 cls = ClassifyOpUse(inst.op);
            if (cls == 0) {
                continue;
            }
            for (const u32 arg : ir.Args(inst)) {
                if (const auto it = value_to_entry_vgpr.find(arg);
                    it != value_to_entry_vgpr.end()) {
                    vgpr_classes[it->second] |= cls;
                }
            }
        }
    }
    return vgpr_classes;
}

bool IsCubeIdSelectPattern(const GcnV2::Ps4Abi::IrProgram& ir, u32 value_id, u32 depth = 0) {
    if (depth > 8 || value_id == GcnV2::Ps4Abi::NoValue || value_id >= ir.ValueCount()) {
        return false;
    }
    const auto val = ir.Value(value_id);
    if (val.kind != GcnV2::Ps4Abi::ValueKind::Inst || val.block == GcnV2::Ps4Abi::NoBlock) {
        return false;
    }
    const auto inst = ir.Inst(val.block, val.index);
    const auto args = ir.Args(inst);
    if (inst.op == GcnV2::Ps4Abi::Op::Copy || inst.op == GcnV2::Ps4Abi::Op::Bitcast) {
        return !args.empty() && IsCubeIdSelectPattern(ir, args[0], depth + 1);
    }
    if (inst.op != GcnV2::Ps4Abi::Op::Select || args.size() < 3) {
        return false;
    }
    auto is_const_f32 = [&](u32 id, float target) -> bool {
        if (id == GcnV2::Ps4Abi::NoValue || id >= ir.ValueCount()) {
            return false;
        }
        const auto cv = ir.Value(id);
        if (cv.kind != GcnV2::Ps4Abi::ValueKind::Inst || cv.block == GcnV2::Ps4Abi::NoBlock) {
            return false;
        }
        const auto cinst = ir.Inst(cv.block, cv.index);
        if (cinst.op != GcnV2::Ps4Abi::Op::Const) {
            return false;
        }
        float f = 0.0f;
        std::memcpy(&f, &cinst.imm, sizeof(f));
        return f == target;
    };
    // V_CUBEID_F32 emits Select(z < 0, 5.0f, 4.0f) in its Z-major branch.
    if (is_const_f32(args[1], 5.0f) && is_const_f32(args[2], 4.0f)) {
        return true;
    }
    return IsCubeIdSelectPattern(ir, args[1], depth + 1) ||
           IsCubeIdSelectPattern(ir, args[2], depth + 1);
}

void SynthesizeImageAndSamplerSpecs(
    const GcnV2::FrontEnd& front,
    std::vector<GcnV2::Spirv::ImageSpecialization>& out_images,
    std::vector<GcnV2::Spirv::SamplerSpecialization>& out_samplers) {
    out_images.clear();
    out_samplers.clear();
    const auto& ir = front.ir;
    const auto& plan = front.plan;
    if (plan.resources.empty()) {
        return;
    }

    std::vector<bool> slot_cube(plan.resources.size(), false);
    std::vector<bool> slot_3d(plan.resources.size(), false);

    const u32 block_count = ir.BlockCount();
    const u32 mem_count = ir.MemCount();
    for (u32 bi = 0; bi < block_count; ++bi) {
        const u32 inst_count = ir.Block(bi).inst_count;
        for (u32 ii = 0; ii < inst_count; ++ii) {
            const auto inst = ir.Inst(bi, ii);
            if (inst.imm >= mem_count || inst.imm >= plan.node_slots.size()) {
                continue;
            }
            const auto mem = ir.Mem(inst.imm);
            if (mem.kind != GcnV2::Ps4Abi::MemKind::ImageSample &&
                mem.kind != GcnV2::Ps4Abi::MemKind::ImageGather &&
                mem.kind != GcnV2::Ps4Abi::MemKind::ImageLoad &&
                mem.kind != GcnV2::Ps4Abi::MemKind::ImageStore &&
                mem.kind != GcnV2::Ps4Abi::MemKind::ImageAtomic) {
                continue;
            }
            const u32 slot = plan.node_slots[inst.imm];
            if (slot == GcnV2::Plan::NoSlot || slot >= plan.resources.size()) {
                continue;
            }
            const u32 mod_words = GcnV2::Spirv::ImageModifierWords(mem.image_mods);
            if (mem.address_words <= mod_words) {
                continue;
            }
            const u32 coord_words = mem.address_words - mod_words;
            if (coord_words == 3 && mem.address_arg != GcnV2::Ps4Abi::NoArg) {
                const auto args = ir.Args(inst);
                const u32 third_coord_idx = mem.address_arg + mod_words + 2u;
                if (third_coord_idx < args.size() &&
                    IsCubeIdSelectPattern(ir, args[third_coord_idx])) {
                    slot_cube[slot] = true;
                } else if ((plan.resources[slot].usage & GcnV2::Plan::UsageArray) == 0) {
                    slot_3d[slot] = true;
                }
            }
        }
    }

    for (size_t i = 0; i < plan.resources.size(); ++i) {
        const auto& res = plan.resources[i];
        if (res.kind != GcnV2::Plan::ResourceKind::Image) {
            continue;
        }
        const bool is_cube = slot_cube[i];
        const bool is_3d = !is_cube && slot_3d[i];
        if (!is_cube && !is_3d) {
            continue;
        }
        GcnV2::Spirv::ImageSpecialization spec{};
        spec.slot = res.slot;
        spec.dim = is_3d ? GcnV2::Spirv::ImageDim::Dim3D : GcnV2::Spirv::ImageDim::Dim2D;
        spec.arrayed = !is_3d && ((res.usage & GcnV2::Plan::UsageArray) != 0);
        spec.cube = is_cube;
        out_images.push_back(spec);
    }
}

} // namespace

bool ShouldUseFragmentColorSpecConstants() noexcept {
    return bb_env_off("BB_GPL_FS_DYNAMIC_SPEC") != 0;
}

std::array<u32, Shader::AbiV2::SpecConstantCount> IdentityColorSpecConstants() {
    std::array<Shader::PsColorBuffer, Shader::MaxColorBuffers> buffers{};
    for (auto& cb : buffers) {
        cb.data_format = Gcn::DataFormat::Format8_8_8_8;
        cb.num_format = Gcn::NumberFormat::Unorm;
        cb.num_conversion = Gcn::NumberConversion::None;
        cb.export_format = Gcn::ShaderExportFormat::ABGR_32;
        cb.swizzle = Gcn::IdentityMapping;
    }
    std::array<u32, Shader::AbiV2::SpecConstantCount> values{};
    Shader::AbiV2::FillColorConstants(values, buffers);
    return values;
}

GcnV2::Spirv::ReadyInfo MakeCanonicalReadyInfo(const Shader::Profile& profile, bool flat_only,
                                               bool index_only, bool slim_6mrt) {
    GcnV2::Spirv::ReadyInfo ready{};
    ready.page_shift = profile.sparse_page_shift;
    ready.allow_images = true;
    ready.verify = false;
    ready.page_cache = true;
    ready.one_walk = true;
    ready.srt_direct = true;
    ready.typed_fast = true;
    ready.typed_spec = false;
    ready.typed_hw = false;
    ready.cost = 0;
    ready.tsharp_index = true;
    ready.flat_roots = true;
    ready.uniform_reads = true;
    ready.uniform_index = true;
    ready.lazy_sharp = true;
    ready.index_prologue = true;
    ready.index_only = index_only;
    ready.flat_cache = true;
    ready.slim_6mrt = slim_6mrt;
    ready.lane_ops = true;
    ready.scene_mip_bias = false;
    ready.smart_mip_bias = true;
    ready.allow_motion = false;
    ready.multistage = false;
    ready.gpu_flat_prep = false;
    ready.motion_param_from_row = false;
    ready.allow_formatted = true;
    ready.uniform_flat = true;
    ready.flat_only = flat_only;
    ready.bda_const = true;
    ready.typed_lazy_window = false;
    ready.nested_srt = true;
    return ready;
}

GcnV2::Spirv::FragmentStageInfo SynthesizeCanonicalFragmentStageInfo(
    const GcnV2::FrontEnd& front, const Shader::Profile& profile) {
    GcnV2::Spirv::FragmentStageInfo out{};
    out.bindless_all = BindlessAll();
    out.integer_interpolation_fix = profile.needs_integer_interpolation_fix;
    out.barycentrics = profile.supports_amd_shader_explicit_vertex_parameter
                           ? GcnV2::Spirv::BarycentricMode::Amd
                       : profile.supports_fragment_shader_barycentric
                           ? GcnV2::Spirv::BarycentricMode::Khr
                           : GcnV2::Spirv::BarycentricMode::None;
    out.manual_interpolation = profile.needs_manual_interpolation;
    out.num_samples = 1;

    u32 interp_attrs = 0;
    u32 p2_attrs = 0;
    u32 mov_attrs = 0;
    u32 max_bary_pair = 0;
    bool has_bary = false;

    const u32 mem_count = front.ir.MemCount();
    for (u32 mid = 0; mid < mem_count; ++mid) {
        const auto mem = front.ir.Mem(mid);
        if (mem.kind != GcnV2::Ps4Abi::MemKind::Interp) {
            continue;
        }
        if (mem.attr < 32u) {
            interp_attrs |= 1u << mem.attr;
            if (mem.interp_mode == 2u) {
                mov_attrs |= 1u << mem.attr;
            } else {
                p2_attrs |= 1u << mem.attr;
            }
        }
        if (mem.interp_mode != 2u) {
            has_bary = true;
            max_bary_pair = std::max<u32>(max_bary_pair, u32(mem.interp_source) / 2u);
        }
    }

    if (has_bary) {
        const u32 pair_count = max_bary_pair + 1u;
        out.persp_center = true;
        if (pair_count >= 2u) {
            out.persp_centroid = true;
        }
        if (pair_count >= 3u) {
            out.persp_sample = true;
        }
    }

    const u32 bary_vgprs =
        (out.persp_sample ? 2u : 0u) + (out.persp_center ? 2u : 0u) + (out.persp_centroid ? 2u : 0u);

    const auto vgpr_uses = AnalyzeEntryVgprUses(front.ir);
    u32 max_pos_slot = 0;
    bool has_pos = false;
    bool has_front_face = false;
    for (const auto& [vgpr, cls] : vgpr_uses) {
        if (vgpr < bary_vgprs) {
            continue;
        }
        const u32 rel = vgpr - bary_vgprs;
        if (rel < 4u && (cls & u8(ValueUseClass::Float)) != 0) {
            has_pos = true;
            max_pos_slot = std::max(max_pos_slot, rel + 1u);
        } else if ((cls & u8(ValueUseClass::Int)) != 0) {
            has_front_face = true;
        }
    }

    if (has_pos) {
        if (max_pos_slot >= 1u) {
            out.pos_x = true;
            out.en_pos_x = true;
        }
        if (max_pos_slot >= 2u) {
            out.pos_y = true;
            out.en_pos_y = true;
        }
        if (max_pos_slot >= 3u) {
            out.pos_z = true;
            out.en_pos_z = true;
        }
        if (max_pos_slot >= 4u) {
            out.pos_w = true;
            out.en_pos_w = true;
        }
    }
    if (has_front_face) {
        out.front_face = true;
        out.en_front_face = true;
        out.front_face_all_bits = BinePs4::StageHashUtil::CanonicalStateWanted();
    }

    out.num_inputs = interp_attrs == 0u ? 0u : std::min<u32>(32u, u32(std::bit_width(interp_attrs)));
    for (u32 i = 0; i < out.num_inputs; ++i) {
        out.inputs[i].location = i;
        out.inputs[i].default_value = 0;
        out.inputs[i].is_default = false;
        out.inputs[i].is_flat = (((mov_attrs & ~p2_attrs) >> i) & 1u) != 0u;
        out.inputs[i].is_passthrough = false;
    }

    SynthesizeImageAndSamplerSpecs(front, out.images, out.samplers);
    return out;
}

GcnV2::Spirv::VertexStageInfo SynthesizeCanonicalVertexStageInfo(const GcnV2::FrontEnd& front,
                                                                 const Shader::Profile& profile,
                                                                 bool pulled) {
    GcnV2::Spirv::VertexStageInfo out{};
    out.max_viewport_width = profile.max_viewport_width;
    out.max_viewport_height = profile.max_viewport_height;
    const bool canonical_vi = !bb_env_off("BB_V2_CANONICAL_VERTEX_INPUT");
    bool misc_export = !BinePs4::StageHashUtil::CanonicalStateWanted();
    std::array<u8, 3> pos_export_mask{};
    for (u32 id = 0; id < front.ir.MemCount(); ++id) {
        const auto mem = front.ir.Mem(id);
        if (mem.kind == GcnV2::Ps4Abi::MemKind::Export &&
            mem.exp_target >= 13u && mem.exp_target <= 15u) {
            misc_export = true;
            pos_export_mask[mem.exp_target - 13u] |= u8(mem.exp_en & 0xFu);
        }
    }
    if (misc_export) {
        out.exports = GcnV2::Spirv::DefaultVertexExportMap();
        if (canonical_vi && !profile.needs_clip_distance_emulation) {
            for (u32 p = 0; p < 3u; ++p) {
                for (u32 c = 0; c < 4u; ++c) {
                    if (((pos_export_mask[p] >> c) & 1u) == 0u) {
                        out.exports.position[p][c] = {};
                    }
                }
            }
        }
    }
    out.clip_distance_emulation = profile.needs_clip_distance_emulation;

    const auto vgpr_uses = AnalyzeEntryVgprUses(front.ir);
    u32 num_sys_vgprs = 0;
    std::vector<u32> attr_bases;

    for (const auto& [vgpr, cls] : vgpr_uses) {
        (void)cls;
        if (vgpr < 4u) {
            // VGPR_COMP_CNT is 0..3: v0 is always loaded when num_input_vgprs == 0, while
            // v1..v3 require num_input_vgprs >= 1..3 respectively.
            num_sys_vgprs =
                std::max(num_sys_vgprs, canonical_vi ? vgpr : (vgpr + 1u));
        } else if (front.has_fetch_shader && !pulled) {
            attr_bases.push_back((vgpr / 4u) * 4u);
        }
    }
    out.num_input_vgprs = num_sys_vgprs;

    if (!attr_bases.empty()) {
        std::sort(attr_bases.begin(), attr_bases.end());
        attr_bases.erase(std::unique(attr_bases.begin(), attr_bases.end()), attr_bases.end());
        u32 location = 0;
        for (const u32 base : attr_bases) {
            if (location >= 32u) {
                break;
            }
            bool any_float = false;
            bool any_int = false;
            for (u32 c = 0; c < 4u; ++c) {
                if (const auto it = vgpr_uses.find(base + c); it != vgpr_uses.end()) {
                    any_float |= (it->second & u8(ValueUseClass::Float)) != 0;
                    any_int |= (it->second & u8(ValueUseClass::Int)) != 0;
                }
            }
            GcnV2::Spirv::VertexInputAttribute attr{};
            attr.location = location++;
            attr.dest_vgpr = base;
            attr.number_format =
                (any_int && !any_float) ? Gcn::NumberFormat::Uint : Gcn::NumberFormat::Float;
            attr.number_conversion = Gcn::NumberConversion::None;
            attr.swizzle = Gcn::IdentityMapping;
            out.attributes.push_back(attr);
        }
    }

    SynthesizeImageAndSamplerSpecs(front, out.images, out.samplers);
    return out;
}

GcnV2::Spirv::ComputeInfo SynthesizeCanonicalComputeInfo(
    const GcnV2::FrontEnd& front, std::span<const u32> code,
    std::optional<std::array<u32, 3>> num_thread_override) {
    (void)code;
    GcnV2::Spirv::ComputeInfo out{};
    out.num_thread = num_thread_override.value_or(std::array<u32, 3>{64u, 1u, 1u});
    out.tgid_enable = {true, true, true};

    u32 max_ud = 0;
    const u32 val_count = front.ir.ValueCount();
    for (u32 vid = 0; vid < val_count; ++vid) {
        const auto val = front.ir.Value(vid);
        if (val.kind != GcnV2::Ps4Abi::ValueKind::Entry || val.var == GcnV2::Ps4Abi::NoVar) {
            continue;
        }
        const u16 v = u16(val.var);
        if (GcnV2::Ir::GcnReg::IsSgpr(v) && GcnV2::Ir::GcnReg::SgprIndex(v) < 16u) {
            max_ud = std::max(max_ud, u32(GcnV2::Ir::GcnReg::SgprIndex(v)) + 1u);
        }
    }
    out.user_data_dwords = max_ud;

    u32 max_lds = 0;
    bool has_shared = false;
    const u32 mem_count = front.ir.MemCount();
    for (u32 mid = 0; mid < mem_count; ++mid) {
        const auto mem = front.ir.Mem(mid);
        if (mem.kind != GcnV2::Ps4Abi::MemKind::SharedLoad &&
            mem.kind != GcnV2::Ps4Abi::MemKind::SharedStore &&
            mem.kind != GcnV2::Ps4Abi::MemKind::SharedAtomic) {
            continue;
        }
        has_shared = true;
        const char* raw_name = front.ir.MemName(mem.name);
        const std::string_view name = raw_name ? std::string_view{raw_name} : std::string_view{};
        const u32 bytes = GcnV2::Ir::DsElementBytes(name, u8(mem.size));
        const u32 elem_bytes = bytes != 0u ? bytes : 4u;
        const u32 end0 = u32(mem.ds_offset0) + elem_bytes;
        const u32 end1 = (mem.flags & GcnV2::Ps4Abi::MemFlags::MemDual) != 0
                             ? (u32(mem.ds_offset1) + elem_bytes)
                             : 0u;
        max_lds = std::max<u32>({max_lds, end0, end1, u32(mem.ds_offset) + elem_bytes});
    }
    if (has_shared) {
        const u32 aligned = (std::max(max_lds, 256u) + 255u) & ~255u;
        out.lds_size = std::min(aligned, 65536u);
    }

    SynthesizeImageAndSamplerSpecs(front, out.images, out.samplers);
    return out;
}

CanonicalStageCompileResult TryCompileCanonicalStageSpirv(
    const GcnV2::FrontEnd& front, GcnV2::Spirv::Stage stage, const Shader::Profile& profile,
    const GcnV2::Spirv::ReadyInfo& ready_info, u64 program_hash, u32 subgroup_size,
    std::optional<std::array<u32, 3>> compute_num_thread) {
    CanonicalStageCompileResult res{};
    res.stage = stage;
    res.ready_info = ready_info;
    if (!front.ok) {
        res.reason = front.reason;
        res.detail = front.detail;
        return res;
    }
    res.requires_wave64 = GcnV2::Plan::RequiresWave64(front.ir, front.plan, stage);
    if (subgroup_size == 0u) {
        const u32 profile_sg = profile.subgroup_size != 0u ? profile.subgroup_size : 64u;
        const bool auto_w32 = bb_env_on("BB_V2_AUTO_WAVE32") != 0 &&
                              (stage == GcnV2::Spirv::Stage::Vertex ||
                               stage == GcnV2::Spirv::Stage::Fragment);
        if (res.requires_wave64) {
            subgroup_size = 64u;
        } else if (auto_w32) {
            subgroup_size = std::min(profile_sg, 32u);
        } else {
            subgroup_size = profile_sg;
        }
    }
    res.subgroup_size = subgroup_size;

    GcnV2::TranslateOptions options{};
    options.subgroup_size = subgroup_size;
    options.user_data_binding = GcnV2::Spirv::IsVertexClass(stage) ? kUserDataBindingVertex
                                                                   : kUserDataBindingFragment;
    options.user_data_vertex = GcnV2::Spirv::IsVertexClass(stage);
    options.buffer_offsets = false;
    options.program_hash = program_hash;
    if (stage != GcnV2::Spirv::Stage::Compute && ready_info.dynamic_bda && ready_info.flat_only) {
        u16 mask = 0;
        std::array<uint32_t, 16> bytes{};
        std::string root_reason;
        std::vector<GcnV2::Plan::ReadyNestedSrtSpanRaw> nested;
        bool has_unbounded = false;
        if (GcnV2::Plan::AnalyzeReadyRootSpans(front.ir, mask, bytes, root_reason, &nested,
                                               ready_info.nested_srt, true, &has_unbounded) &&
            has_unbounded) {
            res.ready_info.flat_only = false;
        }
    }
    options.ready = (stage == GcnV2::Spirv::Stage::Compute) ? nullptr : &res.ready_info;

    u32 ud_mask = 0;
    const u32 val_count = front.ir.ValueCount();
    for (u32 vid = 0; vid < val_count; ++vid) {
        const auto val = front.ir.Value(vid);
        if (val.kind == GcnV2::Ps4Abi::ValueKind::Entry && val.var != GcnV2::Ps4Abi::NoVar) {
            const u16 v = u16(val.var);
            if (GcnV2::Ir::GcnReg::IsSgpr(v) && GcnV2::Ir::GcnReg::SgprIndex(v) < 16u) {
                ud_mask |= 1u << GcnV2::Ir::GcnReg::SgprIndex(v);
            }
        }
    }
    options.user_data_mask = ud_mask;
    if (stage != GcnV2::Spirv::Stage::Compute &&
        BinePs4::StageHashUtil::CanonicalStateWanted()) {
        // Canonical FP32 state: GCN FP_DENORM_MODE32=0 (flush in/out) and rounding to
        // nearest. The host-supported signed-zero/Inf/NaN mode is independent of the
        // register. Programs with other modes still select a separate runtime module.
        res.float_modes.denorm_flush32 = profile.support_fp32_denorm_flush;
        res.float_modes.signed_zero_inf_nan32 = profile.support_fp32_signed_zero_inf_nan_preserve;
        options.float_modes = &res.float_modes;
    }

    if (stage == GcnV2::Spirv::Stage::Fragment) {
        res.fragment_info = SynthesizeCanonicalFragmentStageInfo(front, profile);
        options.fragment = &*res.fragment_info;
        options.bindless = false;
    } else if (GcnV2::Spirv::IsVertexClass(stage)) {
        res.vertex_info = SynthesizeCanonicalVertexStageInfo(front, profile, false);
        res.vertex_info->scene_jitter = res.ready_info.dynamic_scene_jitter;
        options.vertex = &*res.vertex_info;
        options.exports = &res.vertex_info->exports;
    } else if (stage == GcnV2::Spirv::Stage::Compute) {
        res.compute_info =
            SynthesizeCanonicalComputeInfo(front, front.code, compute_num_thread);
        options.compute = &*res.compute_info;
        options.ready = nullptr;
    } else {
        res.reason = "unsupported_stage";
        return res;
    }

    GcnV2::Translation tr = GcnV2::Translate(front, stage, options);
    res.ok = tr.ok;
    res.reason = tr.reason;
    res.detail = tr.detail;
    res.spirv = std::move(tr.spirv);
    res.translation = std::move(tr);
    return res;
}

CanonicalStageCompileResult TryCompileCanonicalStageSpirv(
    const CachedFrontEnd& cached, const Shader::Profile& profile,
    const GcnV2::Spirv::ReadyInfo& ready_info,
    std::optional<std::array<u32, 3>> compute_num_thread) {
    if (cached.front == nullptr) {
        CanonicalStageCompileResult res{};
        res.stage = cached.stage;
        res.reason = "null_frontend";
        return res;
    }
    return TryCompileCanonicalStageSpirv(*cached.front, cached.stage, profile, ready_info,
                                         cached.code_hash, cached.subgroup_size,
                                         compute_num_thread);
}

bool CanSynthesizeMotionVariant(const GcnV2::FrontEnd& front, GcnV2::Spirv::Stage stage,
                                const GcnV2::Spirv::VertexStageInfo* canonical_vs,
                                const GcnV2::Spirv::FragmentStageInfo* canonical_fs) noexcept {
    if (!bb_env_on("BB_PRECOMPILE_MOTION_VARIANTS") || !front.ok) {
        return false;
    }
    if (stage == GcnV2::Spirv::Stage::Vertex) {
        if (canonical_vs == nullptr || canonical_vs->clip_disabled ||
            Shader::MotionVectors::params_address == 0 ||
            Shader::MotionVectors::positions_address == 0) {
            return false;
        }
        bool has_pos0 = false;
        const u32 mem_count = front.ir.MemCount();
        for (u32 mid = 0; mid < mem_count; ++mid) {
            const auto mem = front.ir.Mem(mid);
            if (mem.kind != GcnV2::Ps4Abi::MemKind::Export) {
                continue;
            }
            if (mem.exp_target == 12u && mem.exp_en != 0u) {
                has_pos0 = true;
            }
            if (mem.exp_target == 32u + Shader::MotionVectors::CurrentLocation ||
                mem.exp_target == 32u + Shader::MotionVectors::PreviousLocation) {
                return false;
            }
        }
        if (!has_pos0) {
            return false;
        }
        const auto hints = GcnV2::Plan::AnalyzeUpscale(
            front.ir, front.plan, GcnV2::Spirv::Stage::Vertex, canonical_vs, nullptr);
        return hints.vs_role == GcnV2::Ps4Abi::VsRole::Scene3D ||
               hints.vs_role == GcnV2::Ps4Abi::VsRole::Unknown;
    }
    if (stage == GcnV2::Spirv::Stage::Fragment) {
        if (canonical_fs == nullptr) {
            return false;
        }
        if (bb_env_on("BB_V2_REFUSE_FS_MOTION") != 0) {
            return false;
        }
        const u32 shift = canonical_fs->clip_distance_emulation ? 1u : 0u;
        bool writes_color = false;
        const u32 mem_count = front.ir.MemCount();
        for (u32 mid = 0; mid < mem_count; ++mid) {
            const auto mem = front.ir.Mem(mid);
            if (mem.kind == GcnV2::Ps4Abi::MemKind::Export) {
                if (mem.exp_target == Shader::MotionVectors::Output) {
                    return false;
                }
                if (mem.exp_target < 8u && mem.exp_en != 0u) {
                    writes_color = true;
                }
            } else if (mem.kind == GcnV2::Ps4Abi::MemKind::Interp && mem.attr < 32u) {
                const u32 loc =
                    (mem.attr < canonical_fs->num_inputs && !canonical_fs->inputs[mem.attr].is_default)
                        ? (canonical_fs->inputs[mem.attr].location + shift)
                        : (u32(mem.attr) + shift);
                if (loc == Shader::MotionVectors::CurrentLocation ||
                    loc == Shader::MotionVectors::PreviousLocation) {
                    return false;
                }
            }
        }
        return writes_color;
    }
    return false;
}

CanonicalStageCompileResult TryCompileCanonicalMotionStageSpirv(
    const GcnV2::FrontEnd& front, GcnV2::Spirv::Stage stage, const Shader::Profile& profile,
    const GcnV2::Spirv::ReadyInfo& ready_info, u64 program_hash, u32 subgroup_size) {
    CanonicalStageCompileResult res{};
    res.stage = stage;
    res.ready_info = ready_info;
    if (!front.ok || (stage != GcnV2::Spirv::Stage::Vertex &&
                      stage != GcnV2::Spirv::Stage::Fragment)) {
        res.reason = !front.ok ? front.reason : "unsupported_motion_stage";
        return res;
    }
    res.requires_wave64 = GcnV2::Plan::RequiresWave64(front.ir, front.plan, stage);
    if (subgroup_size == 0u) {
        const u32 profile_sg = profile.subgroup_size != 0u ? profile.subgroup_size : 64u;
        const bool auto_w32 = bb_env_on("BB_V2_AUTO_WAVE32") != 0;
        if (res.requires_wave64) {
            subgroup_size = 64u;
        } else if (auto_w32) {
            subgroup_size = std::min(profile_sg, 32u);
        } else {
            subgroup_size = profile_sg;
        }
    }
    res.subgroup_size = subgroup_size;

    GcnV2::TranslateOptions options{};
    options.subgroup_size = subgroup_size;
    options.user_data_binding = GcnV2::Spirv::IsVertexClass(stage) ? kUserDataBindingVertex
                                                                   : kUserDataBindingFragment;
    options.user_data_vertex = GcnV2::Spirv::IsVertexClass(stage);
    options.buffer_offsets = false;
    options.program_hash = program_hash;
    options.sparse_page_shift = profile.sparse_page_shift;
    if (ready_info.dynamic_bda && ready_info.flat_only) {
        u16 mask = 0;
        std::array<uint32_t, 16> bytes{};
        std::string root_reason;
        std::vector<GcnV2::Plan::ReadyNestedSrtSpanRaw> nested;
        bool has_unbounded = false;
        if (GcnV2::Plan::AnalyzeReadyRootSpans(front.ir, mask, bytes, root_reason, &nested,
                                               ready_info.nested_srt, true, &has_unbounded) &&
            has_unbounded) {
            res.ready_info.flat_only = false;
        }
    }
    options.ready = &res.ready_info;

    u32 ud_mask = 0;
    const u32 val_count = front.ir.ValueCount();
    for (u32 vid = 0; vid < val_count; ++vid) {
        const auto val = front.ir.Value(vid);
        if (val.kind == GcnV2::Ps4Abi::ValueKind::Entry && val.var != GcnV2::Ps4Abi::NoVar) {
            const u16 v = u16(val.var);
            if (GcnV2::Ir::GcnReg::IsSgpr(v) && GcnV2::Ir::GcnReg::SgprIndex(v) < 16u) {
                ud_mask |= 1u << GcnV2::Ir::GcnReg::SgprIndex(v);
            }
        }
    }
    options.user_data_mask = ud_mask;
    if (BinePs4::StageHashUtil::CanonicalStateWanted()) {
        res.float_modes.denorm_flush32 = profile.support_fp32_denorm_flush;
        res.float_modes.signed_zero_inf_nan32 = profile.support_fp32_signed_zero_inf_nan_preserve;
        options.float_modes = &res.float_modes;
    }

    if (stage == GcnV2::Spirv::Stage::Vertex) {
        res.vertex_info = SynthesizeCanonicalVertexStageInfo(front, profile, false);
        res.vertex_info->scene_jitter = res.ready_info.dynamic_scene_jitter;
        if (!CanSynthesizeMotionVariant(front, stage, &*res.vertex_info, nullptr)) {
            res.reason = "motion_ineligible";
            return res;
        }
        res.vertex_info->motion_vectors = true;
        res.vertex_info->motion_params_address = Shader::MotionVectors::params_address;
        res.vertex_info->motion_positions_address = Shader::MotionVectors::positions_address;
        options.vertex = &*res.vertex_info;
        options.exports = &res.vertex_info->exports;
    } else {
        res.fragment_info = SynthesizeCanonicalFragmentStageInfo(front, profile);
        if (!CanSynthesizeMotionVariant(front, stage, nullptr, &*res.fragment_info)) {
            res.reason = "motion_ineligible";
            return res;
        }
        res.fragment_info->motion_vectors = true;
        options.fragment = &*res.fragment_info;
        options.bindless = false;
    }

    GcnV2::Translation tr = GcnV2::Translate(front, stage, options);
    res.ok = tr.ok;
    res.reason = tr.reason;
    res.detail = tr.detail;
    res.spirv = std::move(tr.spirv);
    res.translation = std::move(tr);
    return res;
}

CanonicalStageCompileResult TryCompileCanonicalMotionStageSpirv(
    const CachedFrontEnd& cached, const Shader::Profile& profile,
    const GcnV2::Spirv::ReadyInfo& ready_info) {
    if (cached.front == nullptr) {
        CanonicalStageCompileResult res{};
        res.stage = cached.stage;
        res.reason = "null_frontend";
        return res;
    }
    return TryCompileCanonicalMotionStageSpirv(*cached.front, cached.stage, profile, ready_info,
                                               cached.code_hash, cached.subgroup_size);
}

} // namespace Vulkan::ShaderV2
