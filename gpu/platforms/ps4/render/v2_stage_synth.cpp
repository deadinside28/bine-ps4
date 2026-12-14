// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include "render/v2_stage_synth.h"
#include "render/stage_state_hash.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <unordered_map>

#include "gcn/formats.h"
#include "gcn/regs_raster.h"
#include "gcn/regs_shader.h"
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

[[nodiscard]] bool UnifySynthEnabled() noexcept {
    return !bb_env_off("BB_GPL_UNIFY_SYNTH");
}

enum class ValueUseClass : u8 {
    None = 0,
    Float = 1u << 0,
    Int = 1u << 1,
    Sint = 1u << 2,
    Uint = 1u << 3,
    SignedIntCmp = 1u << 4,
};

[[nodiscard]] bool IsSideEffectingOp(GcnV2::Ps4Abi::Op op) noexcept {
    using Op = GcnV2::Ps4Abi::Op;
    switch (op) {
    case Op::BufferStore:
    case Op::BufferAtomic:
    case Op::ImageStore:
    case Op::ImageAtomic:
    case Op::SharedStore:
    case Op::SharedAtomic:
    case Op::DataAppend:
    case Op::DataConsume:
    case Op::Export:
    case Op::CacheOp:
    case Op::Barrier:
    case Op::EmitVertex:
    case Op::EndPrimitive:
    case Op::Demote:
    case Op::Opaque:
    case Op::LaneRegionBegin:
    case Op::LaneRegionEnd:
        return true;
    default:
        return false;
    }
}

u8 ClassifyOpUse(const GcnV2::Ps4Abi::InstInfo& inst, bool unify_select) noexcept {
    using Op = GcnV2::Ps4Abi::Op;
    const bool is_signed = (inst.flags & BINE_IR_FLAG_SIGNED) != 0u;
    switch (inst.op) {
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
    case Op::F16ToF32:
    case Op::Pack2xF16:
    case Op::UnpackF16:
    case Op::PackNormU16:
    case Op::PackNormI16:
    case Op::PackU8:
    case Op::Export:
    case Op::ImageSample:
    case Op::ImageGather:
        return u8(ValueUseClass::Float);
    case Op::CvtIToF:
    case Op::ShrA:
    case Op::IAbs:
    case Op::INeg:
    case Op::FindSMsb:
    case Op::SignExtend:
        return u8(ValueUseClass::Int) | u8(ValueUseClass::Sint);
    case Op::CvtUToF:
    case Op::ShrL:
    case Op::ZeroExtend:
    case Op::FindMsb:
    case Op::SadU32:
        return u8(ValueUseClass::Int) | u8(ValueUseClass::Uint);
    case Op::IMin:
    case Op::IMax:
    case Op::Bfe:
        return u8(ValueUseClass::Int) |
               u8(is_signed ? ValueUseClass::Sint : ValueUseClass::Uint);
    case Op::ICmp: {
        const u32 cond = inst.imm;
        if (cond >= BINE_IR_INT_LT && cond <= BINE_IR_INT_GE) {
            return u8(ValueUseClass::Int) |
                   u8(is_signed ? (u8(ValueUseClass::Sint) | u8(ValueUseClass::SignedIntCmp))
                                : u8(ValueUseClass::Uint));
        }
        return u8(ValueUseClass::Int);
    }
    case Op::IAdd:
    case Op::ISub:
    case Op::IMul:
    case Op::IMulHi:
    case Op::And:
    case Op::Or:
    case Op::Xor:
    case Op::Not:
    case Op::Shl:
    case Op::BitReverse:
    case Op::BitCount:
    case Op::FindLsb:
    case Op::Bfi:
    case Op::Bfm:
    case Op::AlignBit:
    case Op::AlignByte:
        return u8(ValueUseClass::Int);
    case Op::Select:
        return unify_select ? u8(ValueUseClass::None) : u8(ValueUseClass::Int);
    default:
        return u8(ValueUseClass::None);
    }
}

struct VgprMask256 {
    std::array<u64, 4> words{};

    void Set(u32 vgpr) noexcept {
        if (vgpr < 256u) {
            words[vgpr >> 6] |= (1ull << (vgpr & 63u));
        }
    }
    [[nodiscard]] bool Test(u32 vgpr) const noexcept {
        return vgpr < 256u && ((words[vgpr >> 6] >> (vgpr & 63u)) & 1ull) != 0ull;
    }
    [[nodiscard]] bool Empty() const noexcept {
        return (words[0] | words[1] | words[2] | words[3]) == 0ull;
    }
    bool OrWith(const VgprMask256& rhs) noexcept {
        bool changed = false;
        for (size_t i = 0; i < 4u; ++i) {
            const u64 nw = words[i] | rhs.words[i];
            changed |= (nw != words[i]);
            words[i] = nw;
        }
        return changed;
    }
};

/// Collects consumer Op classification for every Entry VGPR, propagating through Copy/Bitcast
/// (and Phi/Select value arms under BB_GPL_UNIFY_SYNTH=1) so we can distinguish FragCoord (float)
/// from FrontFacing (int/bool) and Float vs Uint vertex attributes, plus exact Entry VGPR liveness.
std::unordered_map<u32, u8> AnalyzeEntryVgprUses(const GcnV2::Ps4Abi::IrProgram& ir,
                                                 VgprMask256* out_live_vgprs = nullptr,
                                                 VgprMask256* out_direct_vgprs = nullptr) {
    const bool unify = UnifySynthEnabled();
    const u32 val_count = ir.ValueCount();
    const u32 block_count = ir.BlockCount();

    if (out_live_vgprs != nullptr) {
        *out_live_vgprs = {};
        // Replicate DecodePlanImages (gpu/render/shader_v2_stage.cpp) backward Entry VGPR liveness
        // line-for-line so dead instructions/moves are ignored while real uses propagate.
        std::vector<u8> live_val(val_count, 0u);
        for (u32 bi = 0; bi < block_count; ++bi) {
            const auto blk = ir.Block(bi);
            if (blk.branch_cond != GcnV2::Ps4Abi::NoValue && blk.branch_cond < val_count) {
                live_val[blk.branch_cond] = 1u;
            }
            if (!unify) {
                for (u32 pi = 0; pi < blk.phi_count; ++pi) {
                    const auto phi = ir.Phi(bi, pi);
                    for (const u32 inc : ir.Incoming(phi)) {
                        if (inc != GcnV2::Ps4Abi::NoValue && inc < val_count) {
                            live_val[inc] = 1u;
                        }
                    }
                }
            }
            for (u32 ii = 0; ii < blk.inst_count; ++ii) {
                const auto inst = ir.Inst(bi, ii);
                if (unify) {
                    if (!IsSideEffectingOp(inst.op)) {
                        continue;
                    }
                } else if (inst.op == GcnV2::Ps4Abi::Op::Copy ||
                           inst.op == GcnV2::Ps4Abi::Op::Bitcast) {
                    continue;
                }
                const auto inst_args = ir.Args(inst);
                for (u32 ai = 0; ai < inst_args.size(); ++ai) {
                    if (inst.op == GcnV2::Ps4Abi::Op::Interp && ai == 1u &&
                        inst.imm < ir.MemCount() && ir.Mem(inst.imm).interp_mode == 0u) {
                        continue;
                    }
                    const u32 arg = inst_args[ai];
                    if (arg != GcnV2::Ps4Abi::NoValue && arg < val_count) {
                        live_val[arg] = 1u;
                    }
                }
            }
        }
        bool live_changed = true;
        while (live_changed) {
            live_changed = false;
            if (unify) {
                for (u32 vid = 0; vid < val_count; ++vid) {
                    if (live_val[vid] == 0u) {
                        continue;
                    }
                    const auto val = ir.Value(vid);
                    if (val.kind == GcnV2::Ps4Abi::ValueKind::Phi &&
                        val.block != GcnV2::Ps4Abi::NoBlock) {
                        const auto phi = ir.Phi(val.block, val.index);
                        for (const u32 inc : ir.Incoming(phi)) {
                            if (inc != GcnV2::Ps4Abi::NoValue && inc < val_count &&
                                live_val[inc] == 0u) {
                                live_val[inc] = 1u;
                                live_changed = true;
                            }
                        }
                    }
                }
            }
            for (u32 bi = 0; bi < block_count; ++bi) {
                const u32 icount = ir.Block(bi).inst_count;
                for (u32 ii = 0; ii < icount; ++ii) {
                    const auto inst = ir.Inst(bi, ii);
                    if (!unify && inst.op != GcnV2::Ps4Abi::Op::Copy &&
                        inst.op != GcnV2::Ps4Abi::Op::Bitcast) {
                        continue;
                    }
                    if (inst.result == GcnV2::Ps4Abi::NoValue || inst.result >= val_count ||
                        live_val[inst.result] == 0u) {
                        continue;
                    }
                    const auto inst_args = ir.Args(inst);
                    for (u32 ai = 0; ai < inst_args.size(); ++ai) {
                        if (inst.op == GcnV2::Ps4Abi::Op::Interp && ai == 1u &&
                            inst.imm < ir.MemCount() && ir.Mem(inst.imm).interp_mode == 0u) {
                            continue;
                        }
                        const u32 arg = inst_args[ai];
                        if (arg != GcnV2::Ps4Abi::NoValue && arg < val_count &&
                            live_val[arg] == 0u) {
                            live_val[arg] = 1u;
                            live_changed = true;
                        }
                    }
                }
            }
        }
        for (u32 vid = 0; vid < val_count; ++vid) {
            if (live_val[vid] == 0u) {
                continue;
            }
            const auto val = ir.Value(vid);
            if (val.kind == GcnV2::Ps4Abi::ValueKind::Entry &&
                val.var != GcnV2::Ps4Abi::NoVar) {
                const u16 v = u16(val.var);
                if (GcnV2::Ir::GcnReg::IsVgpr(v)) {
                    out_live_vgprs->Set(GcnV2::Ir::GcnReg::VgprIndex(v));
                }
            }
        }
    }

    if (!unify) {
        std::unordered_map<u32, u32> value_to_entry_vgpr;
        for (u32 vid = 0; vid < val_count; ++vid) {
            const auto val = ir.Value(vid);
            if (val.kind == GcnV2::Ps4Abi::ValueKind::Entry && val.var != GcnV2::Ps4Abi::NoVar) {
                const u16 v = u16(val.var);
                if (GcnV2::Ir::GcnReg::IsVgpr(v)) {
                    value_to_entry_vgpr.emplace(vid, GcnV2::Ir::GcnReg::VgprIndex(v));
                }
            }
        }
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
                    if (inst.op == GcnV2::Ps4Abi::Op::Copy ||
                        inst.op == GcnV2::Ps4Abi::Op::Bitcast) {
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
                const u8 cls = ClassifyOpUse(inst, false);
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

    if (out_direct_vgprs != nullptr) {
        *out_direct_vgprs = {};
    }
    std::vector<VgprMask256> direct_masks(val_count);
    std::vector<VgprMask256> val_masks(val_count);
    for (u32 vid = 0; vid < val_count; ++vid) {
        const auto val = ir.Value(vid);
        if (val.kind == GcnV2::Ps4Abi::ValueKind::Entry && val.var != GcnV2::Ps4Abi::NoVar) {
            const u16 v = u16(val.var);
            if (GcnV2::Ir::GcnReg::IsVgpr(v)) {
                const u32 vgpr_idx = GcnV2::Ir::GcnReg::VgprIndex(v);
                direct_masks[vid].Set(vgpr_idx);
                val_masks[vid].Set(vgpr_idx);
            }
        }
    }

    bool direct_changed = true;
    while (direct_changed) {
        direct_changed = false;
        for (u32 bi = 0; bi < block_count; ++bi) {
            const u32 inst_count = ir.Block(bi).inst_count;
            for (u32 ii = 0; ii < inst_count; ++ii) {
                const auto inst = ir.Inst(bi, ii);
                const auto args = ir.Args(inst);
                if (inst.result == GcnV2::Ps4Abi::NoValue || inst.result >= val_count ||
                    args.empty()) {
                    continue;
                }
                using Op = GcnV2::Ps4Abi::Op;
                if ((inst.op == Op::Copy || inst.op == Op::Bitcast) && args[0] < val_count) {
                    direct_changed |= direct_masks[inst.result].OrWith(direct_masks[args[0]]);
                }
            }
        }
    }

    bool changed = true;
    while (changed) {
        changed = false;
        for (u32 vid = 0; vid < val_count; ++vid) {
            const auto val = ir.Value(vid);
            if (val.kind == GcnV2::Ps4Abi::ValueKind::Phi &&
                val.block != GcnV2::Ps4Abi::NoBlock) {
                const auto phi = ir.Phi(val.block, val.index);
                for (const u32 inc : ir.Incoming(phi)) {
                    if (inc < val_count) {
                        changed |= val_masks[vid].OrWith(val_masks[inc]);
                    }
                }
            }
        }
        for (u32 bi = 0; bi < block_count; ++bi) {
            const u32 inst_count = ir.Block(bi).inst_count;
            for (u32 ii = 0; ii < inst_count; ++ii) {
                const auto inst = ir.Inst(bi, ii);
                const auto args = ir.Args(inst);
                if (inst.result == GcnV2::Ps4Abi::NoValue || inst.result >= val_count ||
                    args.empty()) {
                    continue;
                }
                using Op = GcnV2::Ps4Abi::Op;
                if (inst.op == Op::Copy || inst.op == Op::Bitcast) {
                    if (args[0] < val_count) {
                        changed |= val_masks[inst.result].OrWith(val_masks[args[0]]);
                    }
                } else if (inst.op == Op::Select || inst.op == Op::LaneSelect) {
                    for (size_t ai = 1; ai < args.size(); ++ai) {
                        if (args[ai] < val_count) {
                            changed |= val_masks[inst.result].OrWith(val_masks[args[ai]]);
                        }
                    }
                }
            }
        }
    }

    auto add_mask_class = [](std::unordered_map<u32, u8>& out, const VgprMask256& m, u8 cls) {
        for (u32 w = 0; w < 4u; ++w) {
            u64 bits = m.words[w];
            while (bits != 0ull) {
                const u32 b = u32(std::countr_zero(bits));
                out[w * 64u + b] |= cls;
                bits &= (bits - 1ull);
            }
        }
    };

    std::unordered_map<u32, u8> direct_classes;
    std::unordered_map<u32, u8> merged_classes;
    for (u32 bi = 0; bi < block_count; ++bi) {
        const u32 inst_count = ir.Block(bi).inst_count;
        for (u32 ii = 0; ii < inst_count; ++ii) {
            const auto inst = ir.Inst(bi, ii);
            const auto args = ir.Args(inst);
            if ((inst.op == GcnV2::Ps4Abi::Op::Select ||
                 inst.op == GcnV2::Ps4Abi::Op::LaneSelect) &&
                !args.empty() && args[0] < val_count) {
                if (!direct_masks[args[0]].Empty()) {
                    add_mask_class(direct_classes, direct_masks[args[0]], u8(ValueUseClass::Int));
                    if (out_direct_vgprs != nullptr) {
                        out_direct_vgprs->OrWith(direct_masks[args[0]]);
                    }
                }
                if (!val_masks[args[0]].Empty()) {
                    add_mask_class(merged_classes, val_masks[args[0]], u8(ValueUseClass::Int));
                }
                continue;
            }
            if (out_direct_vgprs != nullptr && inst.op != GcnV2::Ps4Abi::Op::Copy &&
                inst.op != GcnV2::Ps4Abi::Op::Bitcast && inst.op != GcnV2::Ps4Abi::Op::Select &&
                inst.op != GcnV2::Ps4Abi::Op::LaneSelect) {
                for (const u32 arg : args) {
                    if (arg < val_count && !direct_masks[arg].Empty()) {
                        out_direct_vgprs->OrWith(direct_masks[arg]);
                    }
                }
            }
            const u8 cls = ClassifyOpUse(inst, true);
            if (cls == 0) {
                continue;
            }
            for (const u32 arg : args) {
                if (arg < val_count) {
                    if (!direct_masks[arg].Empty()) {
                        add_mask_class(direct_classes, direct_masks[arg], cls);
                    }
                    if (!val_masks[arg].Empty()) {
                        add_mask_class(merged_classes, val_masks[arg], cls);
                    }
                }
            }
        }
    }
    // Prefer direct (Copy/Bitcast-only) consumer classification when available so Phi/LaneSelect
    // merges from later scratch reuse of the same VGPR number never pollute an integer attribute
    // with Float.
    std::unordered_map<u32, u8> vgpr_classes = std::move(direct_classes);
    for (const auto& [vgpr, cls] : merged_classes) {
        auto [it, inserted] = vgpr_classes.try_emplace(vgpr, cls);
        if (!inserted && it->second == 0u) {
            it->second = cls;
        }
    }
    if (out_live_vgprs != nullptr) {
        for (u32 w = 0; w < 4u; ++w) {
            u64 bits = out_live_vgprs->words[w];
            while (bits != 0ull) {
                const u32 b = u32(std::countr_zero(bits));
                vgpr_classes.try_emplace(w * 64u + b, u8(ValueUseClass::None));
                bits &= (bits - 1ull);
            }
        }
    }
    return vgpr_classes;
}

bool IsCubeIdSelectPattern(const GcnV2::Ps4Abi::IrProgram& ir, u32 value_id, bool unify,
                           u32 depth = 0) {
    if (depth > 16 || value_id == GcnV2::Ps4Abi::NoValue || value_id >= ir.ValueCount()) {
        return false;
    }
    const auto val = ir.Value(value_id);
    if (unify && val.kind == GcnV2::Ps4Abi::ValueKind::Phi &&
        val.block != GcnV2::Ps4Abi::NoBlock) {
        const auto phi = ir.Phi(val.block, val.index);
        for (const u32 inc : ir.Incoming(phi)) {
            if (IsCubeIdSelectPattern(ir, inc, unify, depth + 1)) {
                return true;
            }
        }
        return false;
    }
    if (val.kind != GcnV2::Ps4Abi::ValueKind::Inst || val.block == GcnV2::Ps4Abi::NoBlock) {
        return false;
    }
    const auto inst = ir.Inst(val.block, val.index);
    const auto args = ir.Args(inst);
    using Op = GcnV2::Ps4Abi::Op;
    if (inst.op == Op::Copy || inst.op == Op::Bitcast) {
        return !args.empty() && IsCubeIdSelectPattern(ir, args[0], unify, depth + 1);
    }
    if (unify && (inst.op == Op::FAdd || inst.op == Op::FSub || inst.op == Op::FMul ||
                  inst.op == Op::FFma || inst.op == Op::FMin || inst.op == Op::FMax ||
                  inst.op == Op::FFloor || inst.op == Op::FTrunc ||
                  inst.op == Op::FAbs || inst.op == Op::FNeg)) {
        for (const u32 arg : args) {
            if (IsCubeIdSelectPattern(ir, arg, unify, depth + 1)) {
                return true;
            }
        }
        return false;
    }
    if (inst.op != Op::Select || args.size() < 3) {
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
        if (cinst.op != Op::Const) {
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
    return IsCubeIdSelectPattern(ir, args[1], unify, depth + 1) ||
           IsCubeIdSelectPattern(ir, args[2], unify, depth + 1);
}

void SynthesizeImageAndSamplerSpecs(
    const GcnV2::FrontEnd& front,
    std::vector<GcnV2::Spirv::ImageSpecialization>& out_images,
    std::vector<GcnV2::Spirv::SamplerSpecialization>& out_samplers,
    bool is_compute = false) {
    out_images.clear();
    out_samplers.clear();
    const auto& ir = front.ir;
    const auto& plan = front.plan;
    if (plan.resources.empty()) {
        return;
    }

    const bool unify = UnifySynthEnabled();
    // plan.node_slots[mid] holds Resource::slot (NOT the vector index into plan.resources!), so
    // map slot -> resource index first instead of indexing a vector sized to plan.resources.size().
    std::unordered_map<u32, size_t> slot_to_res_idx;
    slot_to_res_idx.reserve(plan.resources.size());
    for (size_t i = 0; i < plan.resources.size(); ++i) {
        slot_to_res_idx.emplace(plan.resources[i].slot, i);
    }
    std::vector<bool> slot_cube(plan.resources.size(), false);
    std::vector<bool> slot_3d(plan.resources.size(), false);

    if (unify) {
        for (const u32 mid : front.cube_mem_nodes) {
            if (mid >= plan.node_slots.size()) {
                continue;
            }
            const u32 slot = plan.node_slots[mid];
            if (slot == GcnV2::Plan::NoSlot) {
                continue;
            }
            if (const auto res_it = slot_to_res_idx.find(slot); res_it != slot_to_res_idx.end()) {
                slot_cube[res_it->second] = true;
            }
        }
    }

    const u32 block_count = ir.BlockCount();
    const u32 mem_count = ir.MemCount();
    const u32 val_count = ir.ValueCount();
    std::vector<bool> slot_resinfo_z(plan.resources.size(), false);
    std::vector<bool> slot_1d(plan.resources.size(), false);
    if (unify) {
        std::vector<u8> val_used(val_count, 0u);
        for (u32 bi = 0; bi < block_count; ++bi) {
            const auto blk = ir.Block(bi);
            if (blk.branch_cond != GcnV2::Ps4Abi::NoValue && blk.branch_cond < val_count) {
                val_used[blk.branch_cond] = 1u;
            }
            for (u32 pi = 0; pi < blk.phi_count; ++pi) {
                for (const u32 inc : ir.Incoming(ir.Phi(bi, pi))) {
                    if (inc != GcnV2::Ps4Abi::NoValue && inc < val_count) {
                        val_used[inc] = 1u;
                    }
                }
            }
            for (u32 ii = 0; ii < blk.inst_count; ++ii) {
                for (const u32 a : ir.Args(ir.Inst(bi, ii))) {
                    if (a != GcnV2::Ps4Abi::NoValue && a < val_count) {
                        val_used[a] = 1u;
                    }
                }
            }
        }
        // Detect 3D volume/LUT textures without false positives on 2D samples: a non-array,
        // non-cube image slot whose IMAGE_GET_RESINFO depth result (word == 2, .z) is consumed.
        for (u32 bi = 0; bi < block_count; ++bi) {
            const u32 inst_count = ir.Block(bi).inst_count;
            for (u32 ii = 0; ii < inst_count; ++ii) {
                const auto inst = ir.Inst(bi, ii);
                if (!GcnV2::Ps4Abi::IsMemoryOp(inst.op) || inst.imm >= mem_count ||
                    inst.imm >= plan.node_slots.size() ||
                    inst.result == GcnV2::Ps4Abi::NoValue || inst.result >= val_count ||
                    val_used[inst.result] == 0u) {
                    continue;
                }
                const auto mem = ir.Mem(inst.imm);
                if (mem.kind == GcnV2::Ps4Abi::MemKind::ImageQuery &&
                    mem.image_query_op == GcnV2::Ps4Abi::ImageQueryOp::ResInfo &&
                    mem.word == 2u) {
                    const u32 slot = plan.node_slots[inst.imm];
                    if (slot != GcnV2::Plan::NoSlot) {
                        if (const auto res_it = slot_to_res_idx.find(slot);
                            res_it != slot_to_res_idx.end()) {
                            slot_resinfo_z[res_it->second] = true;
                        }
                    }
                }
            }
        }
    }

    for (u32 bi = 0; bi < block_count; ++bi) {
        const u32 inst_count = ir.Block(bi).inst_count;
        for (u32 ii = 0; ii < inst_count; ++ii) {
            const auto inst = ir.Inst(bi, ii);
            if (!GcnV2::Ps4Abi::IsMemoryOp(inst.op) || inst.imm >= mem_count ||
                inst.imm >= plan.node_slots.size()) {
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
            if (slot == GcnV2::Plan::NoSlot) {
                continue;
            }
            const auto res_it = slot_to_res_idx.find(slot);
            if (res_it == slot_to_res_idx.end()) {
                continue;
            }
            const size_t res_idx = res_it->second;
            const u32 mod_words = GcnV2::Spirv::ImageModifierWords(mem.image_mods);
            if (mem.address_words <= mod_words || mem.address_arg == GcnV2::Ps4Abi::NoArg) {
                continue;
            }
            const u32 coord_words = mem.address_words - mod_words;
            const auto args = ir.Args(inst);
            const u32 third_coord_idx = mem.address_arg + mod_words + 2u;
            if (unify) {
                const bool is_arrayed =
                    (plan.resources[res_idx].usage & GcnV2::Plan::UsageArray) != 0;
                if (third_coord_idx < args.size() &&
                    IsCubeIdSelectPattern(ir, args[third_coord_idx], true)) {
                    slot_cube[res_idx] = true;
                } else if (is_compute &&
                           ((!is_arrayed && coord_words == 1u) ||
                            (is_arrayed && coord_words == 2u))) {
                    slot_1d[res_idx] = true;
                } else if (!slot_cube[res_idx] && !is_arrayed &&
                           (coord_words == 3 || slot_resinfo_z[res_idx])) {
                    slot_3d[res_idx] = true;
                }
            } else if (coord_words == 3) {
                if (third_coord_idx < args.size() &&
                    IsCubeIdSelectPattern(ir, args[third_coord_idx], false)) {
                    slot_cube[res_idx] = true;
                } else if ((plan.resources[res_idx].usage & GcnV2::Plan::UsageArray) == 0) {
                    slot_3d[res_idx] = true;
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
        const bool is_1d = !is_cube && slot_1d[i];
        const bool is_3d = !is_cube && !is_1d && slot_3d[i];
        const bool is_cs_atomic = is_compute && (res.usage & GcnV2::Plan::UsageAtomic) != 0;
        const bool is_cs_rw = is_compute && !is_cs_atomic &&
                              (res.usage & GcnV2::Plan::UsageLoad) != 0 &&
                              (res.usage & GcnV2::Plan::UsageStore) != 0;
        if (!is_cube && !is_1d && !is_3d && !is_cs_atomic && !is_cs_rw) {
            continue;
        }
        GcnV2::Spirv::ImageSpecialization spec{};
        spec.slot = res.slot;
        spec.dim = is_1d ? GcnV2::Spirv::ImageDim::Dim1D
                         : (is_3d ? GcnV2::Spirv::ImageDim::Dim3D : GcnV2::Spirv::ImageDim::Dim2D);
        // Gcn::Image::GetViewType returns Color2DArray for all cube T#s regardless of da/UsageArray.
        spec.arrayed = unify ? (!is_3d && (is_cube || (res.usage & GcnV2::Plan::UsageArray) != 0))
                             : (!is_3d && ((res.usage & GcnV2::Plan::UsageArray) != 0));
        spec.cube = is_cube;
        if (is_cs_atomic) {
            spec.sample = GcnV2::Spirv::ImageSampleClass::UInt;
            spec.format = GcnV2::Spirv::ImageFormatClass::R32Uint;
        } else if (is_cs_rw) {
            spec.sample = GcnV2::Spirv::ImageSampleClass::Float;
            spec.format = GcnV2::Spirv::ImageFormatClass::R32Float;
        }
        out_images.push_back(spec);
    }
}

GcnV2::Spirv::FloatModes SynthesizeStageFloatModes(const GcnV2::Ps4Abi::IrProgram& ir,
                                                   const Shader::Profile& profile,
                                                   u32 rsrc1_override,
                                                   bool has_rsrc1) noexcept {
    GcnV2::Spirv::FloatModes modes{};
    if (!UnifySynthEnabled()) {
        modes.denorm_flush32 = profile.support_fp32_denorm_flush;
        modes.signed_zero_inf_nan32 = profile.support_fp32_signed_zero_inf_nan_preserve;
        return modes;
    }

    bool uses_fp16 = false;
    bool uses_fp64 = false;
    const u32 n = ir.ValueCount();
    for (u32 vid = 0; vid < n; ++vid) {
        const auto t = ir.Value(vid).type;
        if (t == GcnV2::Ps4Abi::Type::F16) {
            uses_fp16 = true;
        } else if (t == GcnV2::Ps4Abi::Type::F64) {
            uses_fp64 = true;
        }
    }

    // PS4 PSSL hardware defaults: fp_denorm_mode32 = InOutFlush (0), fp_denorm_mode16_64 = InOutAllow (3),
    // fp_round_mode32 = NearestEven (0), fp_round_mode16_64 = NearestEven (0).
    const u32 denorm32 = has_rsrc1 ? ((rsrc1_override >> 16) & 0x3u) : 0u;
    const u32 denorm16_64 = has_rsrc1 ? ((rsrc1_override >> 18) & 0x3u) : 3u;
    const u32 round32 = has_rsrc1 ? ((rsrc1_override >> 12) & 0x3u) : 0u;
    const u32 round16_64 = has_rsrc1 ? ((rsrc1_override >> 14) & 0x3u) : 0u;

    // Matches Vulkan::ShaderV2::MakeFloatModes (gpu/render/v2_float_modes.cpp) line-for-line:
    modes.denorm_flush32 = (denorm32 == 0u) && profile.support_fp32_denorm_flush;
    modes.round_to_zero32 = (round32 == 3u) && profile.support_fp32_round_to_zero;
    if ((uses_fp16 || uses_fp64) &&
        (denorm16_64 == denorm32 || profile.supports_denorm_behavior_independence)) {
        if (denorm16_64 == 0u) {
            modes.denorm_flush16 = profile.support_fp16_denorm_flush;
            modes.denorm_flush64 = profile.support_fp64_denorm_flush;
        } else if (denorm16_64 == 3u) {
            modes.denorm_preserve16 = profile.support_fp16_denorm_preserve;
            modes.denorm_preserve64 = profile.support_fp64_denorm_preserve;
        }
    }
    if ((uses_fp16 || uses_fp64) &&
        (round16_64 == round32 || profile.supports_rounding_mode_independence) &&
        round16_64 == 3u) {
        modes.round_to_zero16 = uses_fp16 && profile.support_fp16_round_to_zero;
        modes.round_to_zero64 = uses_fp64 && profile.support_fp64_round_to_zero;
    }
    modes.signed_zero_inf_nan16 =
        uses_fp16 && profile.support_fp16_signed_zero_inf_nan_preserve;
    modes.signed_zero_inf_nan32 = profile.support_fp32_signed_zero_inf_nan_preserve;
    modes.signed_zero_inf_nan64 =
        uses_fp64 && profile.support_fp64_signed_zero_inf_nan_preserve;
    return modes;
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

u32 SynthesizeFragmentActiveMrtMask(const GcnV2::FrontEnd& front) noexcept {
    u32 mask = 0;
    const u32 mem_count = front.ir.MemCount();
    for (u32 mid = 0; mid < mem_count; ++mid) {
        const auto mem = front.ir.Mem(mid);
        if (mem.kind == GcnV2::Ps4Abi::MemKind::Export && mem.exp_target < 8u &&
            mem.exp_en != 0u) {
            mask |= (1u << mem.exp_target);
        }
    }
    return mask;
}

u32 CountSynthesizedInfoBuffers(const GcnV2::FrontEnd& front) noexcept {
    u32 count = 0;
    for (const auto& res : front.plan.resources) {
        if (res.kind != GcnV2::Plan::ResourceKind::Buffer &&
            res.kind != GcnV2::Plan::ResourceKind::Gds) {
            continue;
        }
        const u32 dwords = std::min<u32>(res.dwords, 4u);
        bool ok = true;
        for (u32 i = 0; i < dwords; ++i) {
            const auto kind = res.sources[i].kind;
            if (kind != GcnV2::Plan::RefKind::Immediate &&
                kind != GcnV2::Plan::RefKind::UserData) {
                ok = false;
                break;
            }
        }
        if (ok) {
            ++count;
        }
    }
    return count;
}

std::array<u32, Shader::AbiV2::SpecConstantCount> MakeCanonicalMrtColorSpecConstants(
    u32 active_mrt_mask, u32 spi_shader_col_format, bool use_col_format_reg) noexcept {
    // Hardware SPI_SHADER_COL_FORMAT values: 1=32_R, 2=32_GR, 3=32_AR, 4=16_ABGR (FP16), 9=32_ABGR.
    constexpr u32 kExp32R = 1u;
    constexpr u32 kExp32GR = 2u;
    constexpr u32 kExp32AR = 3u;
    constexpr u32 kExpFp16Abgr = 4u;
    std::array<Shader::PsColorBuffer, Shader::MaxColorBuffers> buffers{};
    for (u32 cb = 0; cb < Shader::MaxColorBuffers; ++cb) {
        auto& dst = buffers[cb];
        dst.data_format = Gcn::DataFormat::Format8_8_8_8;
        dst.num_format = Gcn::NumberFormat::Unorm;
        dst.num_conversion = Gcn::NumberConversion::None;
        dst.export_format = Gcn::ShaderExportFormat::ABGR_32;
        dst.swizzle = Gcn::IdentityMapping;
        if (((active_mrt_mask >> cb) & 1u) == 0u) {
            continue;
        }
        u32 nib = kExpFp16Abgr;
        if (use_col_format_reg) {
            nib = (spi_shader_col_format >> (cb * 4u)) & 0xFu;
            if (nib == 0u || nib > u32(Gcn::ShaderExportFormat::ABGR_32)) {
                continue;
            }
        }
        dst.export_format = static_cast<Gcn::ShaderExportFormat>(nib);
        if (nib == kExpFp16Abgr) {
            dst.data_format = Gcn::DataFormat::Format16_16_16_16;
            dst.num_format = Gcn::NumberFormat::Float;
        } else if (nib == kExp32R) {
            dst.data_format = Gcn::DataFormat::Format32;
            dst.num_format = Gcn::NumberFormat::Float;
        } else if (nib == kExp32GR) {
            dst.data_format = Gcn::DataFormat::Format32_32;
            dst.num_format = Gcn::NumberFormat::Float;
        } else if (nib == kExp32AR) {
            dst.data_format = Gcn::DataFormat::Format32_32_32_32;
            dst.num_format = Gcn::NumberFormat::Float;
        }
    }
    std::array<u32, Shader::AbiV2::SpecConstantCount> values{};
    if (!bb_env_off("BB_GPL_CANONICAL_COLOR_SPEC")) {
        Shader::AbiV2::FillCanonicalColorConstants(values, buffers, active_mrt_mask);
    } else {
        Shader::AbiV2::FillColorConstants(values, buffers);
    }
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
    const GcnV2::FrontEnd& front, const Shader::Profile& profile,
    const BbShaderScan::PsShaderMeta* ps_meta) {
    const bool unify = UnifySynthEnabled();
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

    VgprMask256 live_vgprs{};
    VgprMask256 direct_vgprs{};
    const auto vgpr_uses = AnalyzeEntryVgprUses(front.ir, &live_vgprs, &direct_vgprs);

    if (unify && ps_meta != nullptr) {
        const u32 addr = ps_meta->spi_ps_input_addr;
        const u32 en = ps_meta->spi_ps_input_ena;
        out.persp_sample = (addr & (1u << 0)) != 0u;
        out.persp_center = (addr & (1u << 1)) != 0u;
        out.persp_centroid = (addr & (1u << 2)) != 0u;
        out.persp_pull_model = (addr & (1u << 3)) != 0u;
        out.linear_sample = (addr & (1u << 4)) != 0u;
        out.linear_center = (addr & (1u << 5)) != 0u;
        out.linear_centroid = (addr & (1u << 6)) != 0u;
        out.line_stipple = (addr & (1u << 7)) != 0u;
        out.pos_x = (addr & (1u << 8)) != 0u;
        out.pos_y = (addr & (1u << 9)) != 0u;
        out.pos_z = (addr & (1u << 10)) != 0u;
        out.pos_w = (addr & (1u << 11)) != 0u;
        out.front_face = (addr & (1u << 12)) != 0u;
        out.ancillary = (addr & (1u << 13)) != 0u;
        out.sample_coverage = (addr & (1u << 14)) != 0u;

        out.en_pos_x = (en & (1u << 8)) != 0u;
        out.en_pos_y = (en & (1u << 9)) != 0u;
        out.en_pos_z = (en & (1u << 10)) != 0u;
        out.en_pos_w = (en & (1u << 11)) != 0u;
        out.en_front_face = (en & (1u << 12)) != 0u;
        out.en_ancillary = (en & (1u << 13)) != 0u;
        out.en_sample_coverage = (en & (1u << 14)) != 0u;
        out.front_face_all_bits = ((ps_meta->spi_baryc_cntl >> 24) & 1u) != 0u;

        if (!bb_env_off("BB_V2_CANONICAL_FS_INPUTS")) {
            u32 at = 0u;
            at += out.persp_sample ? 2u : 0u;
            at += out.persp_center ? 2u : 0u;
            at += out.persp_centroid ? 2u : 0u;
            at += out.persp_pull_model ? 3u : 0u;
            at += out.linear_sample ? 2u : 0u;
            at += out.linear_center ? 2u : 0u;
            at += out.linear_centroid ? 2u : 0u;
            at += out.line_stipple ? 1u : 0u;
            const u32 bary_end = at;
            const u32 at_px = out.pos_x ? at++ : ~0u;
            const u32 at_py = out.pos_y ? at++ : ~0u;
            const u32 at_pz = out.pos_z ? at++ : ~0u;
            const u32 at_pw = out.pos_w ? at++ : ~0u;
            const u32 at_ff = out.front_face ? at++ : ~0u;
            const u32 at_anc = out.ancillary ? at++ : ~0u;
            const u32 at_cov = out.sample_coverage ? at++ : ~0u;

            if (out.sample_coverage && !live_vgprs.Test(at_cov)) {
                out.sample_coverage = false;
                out.en_sample_coverage = false;
            }
            if (!out.sample_coverage && out.ancillary && !live_vgprs.Test(at_anc)) {
                out.ancillary = false;
                out.en_ancillary = false;
            }
            u32 ff_vgpr = at_ff;
            if (!out.sample_coverage && !out.ancillary && out.front_face &&
                !live_vgprs.Test(at_ff)) {
                // If ps_meta enabled pos_x..w before front_face, but the runtime context did not
                // enable pos_x..w, front_face sits at bary_end (at_px) and is used as Int, not
                // Float.
                const auto px_it = at_px != ~0u ? vgpr_uses.find(at_px) : vgpr_uses.end();
                const bool px_is_front_face =
                    out.pos_x && live_vgprs.Test(at_px) && px_it != vgpr_uses.end() &&
                    (px_it->second & u8(ValueUseClass::Float)) == 0 &&
                    (px_it->second & u8(ValueUseClass::Int)) != 0 &&
                    (!out.pos_y || !live_vgprs.Test(at_py)) &&
                    (!out.pos_z || !live_vgprs.Test(at_pz)) &&
                    (!out.pos_w || !live_vgprs.Test(at_pw));
                if (px_is_front_face) {
                    out.pos_x = out.pos_y = out.pos_z = out.pos_w = false;
                    out.en_pos_x = out.en_pos_y = out.en_pos_z = out.en_pos_w = false;
                    ff_vgpr = at_px;
                } else {
                    out.front_face = false;
                    ff_vgpr = ~0u;
                }
            }
            if (!out.front_face) {
                out.en_front_face = false;
                out.front_face_all_bits = false;
            } else if (!out.front_face_all_bits && ff_vgpr != ~0u) {
                if (const auto it = vgpr_uses.find(ff_vgpr); it != vgpr_uses.end()) {
                    const u8 cls = it->second;
                    if ((cls & u8(ValueUseClass::Float)) == 0 &&
                        (cls & u8(ValueUseClass::Int)) != 0 &&
                        (cls & u8(ValueUseClass::SignedIntCmp)) == 0) {
                        out.front_face_all_bits = true;
                    }
                }
            }
            if (!out.sample_coverage && !out.ancillary && !out.front_face) {
                if (out.pos_w && !live_vgprs.Test(at_pw)) {
                    out.pos_w = false;
                    out.en_pos_w = false;
                }
                if (!out.pos_w && out.pos_z && !live_vgprs.Test(at_pz)) {
                    out.pos_z = false;
                    out.en_pos_z = false;
                }
                if (!out.pos_w && !out.pos_z && out.pos_y && !live_vgprs.Test(at_py)) {
                    out.pos_y = false;
                    out.en_pos_y = false;
                }
                if (!out.pos_w && !out.pos_z && !out.pos_y && out.pos_x &&
                    !live_vgprs.Test(at_px)) {
                    out.pos_x = false;
                    out.en_pos_x = false;
                }
            }
            if (!has_bary && !out.pos_x && !out.pos_y && !out.pos_z && !out.pos_w &&
                !out.front_face && !out.ancillary && !out.sample_coverage) {
                bool any_bary_live = false;
                for (u32 v = 0; v < bary_end; ++v) {
                    if (live_vgprs.Test(v)) {
                        any_bary_live = true;
                        break;
                    }
                }
                if (!any_bary_live) {
                    out.persp_sample = out.persp_center = out.persp_centroid = false;
                    out.persp_pull_model = false;
                    out.linear_sample = out.linear_center = out.linear_centroid = false;
                    out.line_stipple = false;
                }
            }
        }
    } else {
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

        const u32 bary_vgprs = (out.persp_sample ? 2u : 0u) + (out.persp_center ? 2u : 0u) +
                               (out.persp_centroid ? 2u : 0u);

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
            // PS4 SPI_BARYC_CNTL.FRONT_FACE_ALL_BITS is 0 (float +/-1.0f SV_IsFrontFace).
            out.front_face_all_bits =
                unify ? false : BinePs4::StageHashUtil::CanonicalStateWanted();
        }
    }

    const bool sem_locs_ok = unify && ps_meta != nullptr && ps_meta->num_input_semantics > 0u &&
                             !bb_env_off("BB_V2_SEMANTIC_LOCATIONS") &&
                             profile.max_vertex_output_components >= 128u &&
                             profile.max_fragment_input_components >= 128u;
    bool ps_sem_valid = sem_locs_ok;
    if (ps_sem_valid) {
        for (u32 i = 0; i < ps_meta->num_input_semantics && i < 32u; ++i) {
            if (ps_meta->input_semantics[i].semantic >= 32u) {
                ps_sem_valid = false;
                break;
            }
        }
    }
    out.num_inputs = interp_attrs == 0u ? 0u : std::min<u32>(32u, u32(std::bit_width(interp_attrs)));
    for (u32 i = 0; i < out.num_inputs; ++i) {
        const bool active = ((interp_attrs >> i) & 1u) != 0u;
        out.inputs[i].location =
            (ps_sem_valid && active && i < ps_meta->num_input_semantics)
                ? ps_meta->input_semantics[i].semantic
                : i;
        out.inputs[i].default_value = 0;
        out.inputs[i].is_default = false;
        out.inputs[i].is_flat = (((mov_attrs & ~p2_attrs) >> i) & 1u) != 0u;
        out.inputs[i].is_passthrough = false;
    }

    SynthesizeImageAndSamplerSpecs(front, out.images, out.samplers);
    return out;
}

GcnV2::Spirv::VertexStageInfo SynthesizeCanonicalVertexStageInfo(
    const GcnV2::FrontEnd& front, const Shader::Profile& profile, bool pulled,
    const BbShaderScan::VsShaderMeta* vs_meta) {
    const bool unify = UnifySynthEnabled();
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
    if (unify && vs_meta != nullptr) {
        Gcn::VsOutputControl ctrl{};
        std::memcpy(&ctrl, &vs_meta->pa_cl_vs_out_cntl, sizeof(ctrl));
        out.exports = GcnV2::Spirv::VertexExportMapFromControl(ctrl);
        if (canonical_vi && !profile.needs_clip_distance_emulation) {
            for (u32 p = 0; p < 3u; ++p) {
                for (u32 c = 0; c < 4u; ++c) {
                    if (((pos_export_mask[p] >> c) & 1u) == 0u) {
                        out.exports.position[p][c] = {};
                    }
                }
            }
        }
    } else if (misc_export) {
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
    if (unify && out.exports.position[0][0].output == GcnV2::Spirv::ExportOutput::PointSize &&
        out.exports.position[0][1].output == GcnV2::Spirv::ExportOutput::None &&
        (pos_export_mask[0] & 0x2u) != 0u) {
        for (u32 c = 0; c < 4u; ++c) {
            if (((pos_export_mask[0] >> c) & 1u) != 0u) {
                out.exports.position[0][c] = {GcnV2::Spirv::ExportOutput::ClipDistance, u8(c)};
            }
        }
    }
    out.clip_distance_emulation = profile.needs_clip_distance_emulation;

    VgprMask256 live_vgprs{};
    VgprMask256 direct_vgprs{};
    const auto vgpr_uses = AnalyzeEntryVgprUses(front.ir, &live_vgprs, &direct_vgprs);
    const auto infer_attr_nfmt = [&](u32 base_vgpr, u32 count) -> Gcn::NumberFormat {
        bool any_float = false;
        bool any_int = false;
        bool any_sint = false;
        bool any_uint = false;
        for (u32 c = 0; c < count && c < 4u; ++c) {
            if (const auto it = vgpr_uses.find(base_vgpr + c); it != vgpr_uses.end()) {
                any_float |= (it->second & u8(ValueUseClass::Float)) != 0;
                any_int |= (it->second & u8(ValueUseClass::Int)) != 0;
                any_sint |= (it->second & u8(ValueUseClass::Sint)) != 0;
                any_uint |= (it->second & u8(ValueUseClass::Uint)) != 0;
            }
        }
        if (any_float) {
            return Gcn::NumberFormat::Float;
        }
        if (any_sint && !any_uint) {
            return Gcn::NumberFormat::Sint;
        }
        return any_int ? Gcn::NumberFormat::Uint : Gcn::NumberFormat::Float;
    };

    if (unify) {
        if (front.has_fetch_shader && !pulled) {
            if (vs_meta != nullptr && vs_meta->num_input_semantics > 0u) {
                for (u32 i = 0; i < vs_meta->num_input_semantics; ++i) {
                    const auto& sem = vs_meta->input_semantics[i];
                    GcnV2::Spirv::VertexInputAttribute attr{};
                    attr.location = i;
                    attr.dest_vgpr = sem.vgpr;
                    attr.number_format = infer_attr_nfmt(sem.vgpr, sem.size_in_elements);
                    attr.number_conversion = Gcn::NumberConversion::None;
                    attr.swizzle = Gcn::IdentityMapping;
                    if (sem.size_in_elements <= 3u &&
                        (attr.number_format == Gcn::NumberFormat::Sint ||
                         attr.number_format == Gcn::NumberFormat::Uint) &&
                        live_vgprs.Test(sem.vgpr + 3u) && !direct_vgprs.Test(sem.vgpr + 3u)) {
                        attr.swizzle.array[3] = Gcn::CompSwizzle::Zero;
                    }
                    out.attributes.push_back(attr);
                }
            } else {
                std::vector<u32> attr_bases;
                for (const auto& [vgpr, cls] : vgpr_uses) {
                    (void)cls;
                    if (vgpr >= 4u && live_vgprs.Test(vgpr)) {
                        attr_bases.push_back((vgpr / 4u) * 4u);
                    }
                }
                std::sort(attr_bases.begin(), attr_bases.end());
                attr_bases.erase(std::unique(attr_bases.begin(), attr_bases.end()),
                                 attr_bases.end());
                u32 location = 0;
                for (const u32 base : attr_bases) {
                    if (location >= 32u) {
                        break;
                    }
                    GcnV2::Spirv::VertexInputAttribute attr{};
                    attr.location = location++;
                    attr.dest_vgpr = base;
                    attr.number_format = infer_attr_nfmt(base, 4u);
                    attr.number_conversion = Gcn::NumberConversion::None;
                    attr.swizzle = Gcn::IdentityMapping;
                    out.attributes.push_back(attr);
                }
            }
        }

        // Exact runtime CanonicalizeVertexStageInfoForIr owner_attr + step_rate_0/1 rules.
        std::array<u32, 256> owner_attr;
        owner_attr.fill(~0u);
        for (u32 idx = 0; idx < out.attributes.size(); ++idx) {
            const u32 base = out.attributes[idx].dest_vgpr;
            for (u32 c = 0; c < 4u && base + c < owner_attr.size(); ++c) {
                owner_attr[base + c] = idx;
            }
        }
        const u32 max_sys_vgprs =
            vs_meta != nullptr ? ((vs_meta->spi_shader_pgm_rsrc1_vs >> 24) & 0x3u) : 3u;
        const auto sys_live = [&](u32 vgpr) noexcept {
            return vgpr < owner_attr.size() && owner_attr[vgpr] == ~0u && live_vgprs.Test(vgpr);
        };
        if (canonical_vi) {
            // Gnmx patches SPI_SHADER_PGM_RSRC1_VS.vgpr_comp_cnt at fetch-shader bind time when
            // v1..v3 (e.g. v3 InstanceId) is read, even if the offline Shdr header stores 0.
            const bool live_v1 = sys_live(1u);
            const bool live_v2 = sys_live(2u);
            const bool live_v3 = sys_live(3u);
            out.num_input_vgprs = live_v3 ? 3u : live_v2 ? 2u : live_v1 ? 1u : 0u;
            // PS4 hardware/GNM default VGT_INSTANCE_STEP_RATE_0/1 is 1.
            out.step_rate_0 = live_v1 ? 1u : 0u;
            out.step_rate_1 = live_v2 ? 1u : 0u;

            if (!out.attributes.empty()) {
                std::vector<GcnV2::Spirv::VertexInputAttribute> kept;
                kept.reserve(out.attributes.size());
                for (u32 idx = 0; idx < out.attributes.size(); ++idx) {
                    const auto& attr = out.attributes[idx];
                    bool any_live = false;
                    for (u32 c = 0; c < 4u; ++c) {
                        const u32 v = attr.dest_vgpr + c;
                        if (v < owner_attr.size() && owner_attr[v] == idx && live_vgprs.Test(v)) {
                            any_live = true;
                            break;
                        }
                    }
                    if (any_live) {
                        kept.push_back(attr);
                    }
                }
                out.attributes = std::move(kept);
            }
        } else {
            out.num_input_vgprs = max_sys_vgprs;
            out.step_rate_0 = 1u;
            out.step_rate_1 = 1u;
        }
    } else {
        u32 num_sys_vgprs = 0;
        std::vector<u32> attr_bases;
        for (const auto& [vgpr, cls] : vgpr_uses) {
            (void)cls;
            if (vgpr < 4u) {
                num_sys_vgprs = std::max(num_sys_vgprs, canonical_vi ? vgpr : (vgpr + 1u));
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
    }

    if (unify && vs_meta != nullptr && vs_meta->num_export_semantics > 0u &&
        !bb_env_off("BB_V2_SEMANTIC_LOCATIONS") &&
        profile.max_vertex_output_components >= 128u &&
        profile.max_fragment_input_components >= 128u) {
        std::array<u8, 32> locs{};
        for (u32 i = 0; i < locs.size(); ++i) {
            locs[i] = u8(i);
        }
        bool ok = true;
        for (u32 i = 0; i < vs_meta->num_export_semantics; ++i) {
            const auto& e = vs_meta->export_semantics[i];
            if (e.out_index >= 32u || e.semantic >= 32u) {
                ok = false;
                break;
            }
            locs[e.out_index] = e.semantic;
        }
        if (ok) {
            out.has_param_locations = true;
            out.param_locations = locs;
        }
    }

    SynthesizeImageAndSamplerSpecs(front, out.images, out.samplers);
    return out;
}

GcnV2::Spirv::ComputeInfo SynthesizeCanonicalComputeInfo(
    const GcnV2::FrontEnd& front, std::span<const u32> code,
    std::optional<std::array<u32, 3>> num_thread_override,
    const BbShaderScan::CsShaderMeta* cs_meta,
    const Shader::Profile* profile, u64 program_hash) {
    (void)code;
    GcnV2::Spirv::ComputeInfo out{};
    if (profile != nullptr) {
        out.sparse_page_shift = profile->sparse_page_shift;
        out.bda_pagetable_binding = Shader::AbiV2::BdaPageTableBinding;
        out.is_buffer_copy_shader =
            profile->buffer_copy_shader_hash != 0 &&
            program_hash == profile->buffer_copy_shader_hash;
    }
    if (cs_meta != nullptr) {
        out.num_thread = cs_meta->num_thread;
        const u32 tgid_bits = (cs_meta->compute_pgm_rsrc2 >> 7) & 0x7u;
        out.tgid_enable = {
            (tgid_bits & 1u) != 0u,
            (tgid_bits & 2u) != 0u,
            (tgid_bits & 4u) != 0u,
        };
        out.user_data_dwords = (cs_meta->compute_pgm_rsrc2 >> 1) & 0x1Fu;
        const u32 lds_dwords = (cs_meta->compute_pgm_rsrc2 >> 15) & 0x1FFu;
        out.lds_size = lds_dwords * 128u * 4u;
        if (profile != nullptr) {
            out.float_modes =
                SynthesizeStageFloatModes(front.ir, *profile, cs_meta->compute_pgm_rsrc1, true);
        }
    } else {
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
        if (profile != nullptr) {
            out.float_modes = SynthesizeStageFloatModes(front.ir, *profile, 0u, false);
        }
    }

    SynthesizeImageAndSamplerSpecs(front, out.images, out.samplers, true);
    return out;
}

CanonicalStageCompileResult TryCompileCanonicalStageSpirv(
    const GcnV2::FrontEnd& front, GcnV2::Spirv::Stage stage, const Shader::Profile& profile,
    const GcnV2::Spirv::ReadyInfo& ready_info, u64 program_hash, u32 subgroup_size,
    std::optional<std::array<u32, 3>> compute_num_thread,
    const BbShaderScan::VsShaderMeta* vs_meta, const BbShaderScan::PsShaderMeta* ps_meta,
    bool force_clip_disabled, const BbShaderScan::CsShaderMeta* cs_meta) {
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
        const u32 sw_idx = (stage == GcnV2::Spirv::Stage::Fragment) ? 0u
                         : (stage == GcnV2::Spirv::Stage::Compute)  ? 5u
                                                                    : 3u;
        const u32 stage_sg =
            UnifySynthEnabled() ? profile.SubgroupSize(sw_idx) : profile.subgroup_size;
        const u32 profile_sg = stage_sg != 0u ? stage_sg : 64u;
        const bool auto_w32 = bb_env_on("BB_V2_AUTO_WAVE32") != 0 &&
                              (stage == GcnV2::Spirv::Stage::Fragment ||
                               stage == GcnV2::Spirv::Stage::Compute ||
                               (!UnifySynthEnabled() && stage == GcnV2::Spirv::Stage::Vertex));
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
        const u32 rsrc1 = (stage == GcnV2::Spirv::Stage::Fragment && ps_meta != nullptr)
                              ? ps_meta->spi_shader_pgm_rsrc1_ps
                          : (GcnV2::Spirv::IsVertexClass(stage) && vs_meta != nullptr)
                              ? vs_meta->spi_shader_pgm_rsrc1_vs
                              : 0u;
        const bool has_rsrc1 = (stage == GcnV2::Spirv::Stage::Fragment && ps_meta != nullptr) ||
                               (GcnV2::Spirv::IsVertexClass(stage) && vs_meta != nullptr);
        res.float_modes = SynthesizeStageFloatModes(front.ir, profile, rsrc1, has_rsrc1);
        options.float_modes = &res.float_modes;
    }

    if (stage == GcnV2::Spirv::Stage::Fragment) {
        res.fragment_info = SynthesizeCanonicalFragmentStageInfo(front, profile, ps_meta);
        options.fragment = &*res.fragment_info;
        options.bindless = false;
    } else if (GcnV2::Spirv::IsVertexClass(stage)) {
        res.vertex_info = SynthesizeCanonicalVertexStageInfo(front, profile, false, vs_meta);
        if (force_clip_disabled) {
            res.vertex_info->clip_disabled = true;
            res.vertex_info->scene_jitter = false;
            res.vertex_info->scene_jitter_address = 0;
        } else {
            res.vertex_info->scene_jitter = res.ready_info.dynamic_scene_jitter;
        }
        options.vertex = &*res.vertex_info;
        options.exports = &res.vertex_info->exports;
    } else if (stage == GcnV2::Spirv::Stage::Compute) {
        res.compute_info = SynthesizeCanonicalComputeInfo(
            front, front.code, compute_num_thread, cs_meta, &profile, program_hash);
        res.float_modes = res.compute_info->float_modes;
        options.user_data_mask = 0;
        options.buffer_offsets = true;
        options.compute = &*res.compute_info;
        options.float_modes = &res.float_modes;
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
    std::optional<std::array<u32, 3>> compute_num_thread,
    const BbShaderScan::VsShaderMeta* vs_meta, const BbShaderScan::PsShaderMeta* ps_meta,
    bool force_clip_disabled, const BbShaderScan::CsShaderMeta* cs_meta) {
    if (cached.front == nullptr) {
        CanonicalStageCompileResult res{};
        res.stage = cached.stage;
        res.reason = "null_frontend";
        return res;
    }
    return TryCompileCanonicalStageSpirv(*cached.front, cached.stage, profile, ready_info,
                                         cached.code_hash, cached.subgroup_size,
                                         compute_num_thread, vs_meta, ps_meta,
                                         force_clip_disabled, cs_meta);
}

bool CanSynthesizeMotionVariant(const GcnV2::FrontEnd& front, GcnV2::Spirv::Stage stage,
                                const GcnV2::Spirv::VertexStageInfo* canonical_vs,
                                const GcnV2::Spirv::FragmentStageInfo* canonical_fs) noexcept {
    const char* mv_env = std::getenv("BB_PRECOMPILE_MOTION_VARIANTS");
    const bool explicit_on = bb_env_on("BB_PRECOMPILE_MOTION_VARIANTS") != 0;
    const bool explicit_off = mv_env != nullptr && !explicit_on;
    const bool targeted_auto =
        mv_env == nullptr && UnifySynthEnabled() && !bb_env_off("BB_V2_READY_MOTION");
    if (explicit_off || (!explicit_on && !targeted_auto) || !front.ok) {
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
        if (targeted_auto) {
            return hints.vs_role == GcnV2::Ps4Abi::VsRole::Scene3D;
        }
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
        u32 mrt_mask = 0u;
        const u32 mem_count = front.ir.MemCount();
        for (u32 mid = 0; mid < mem_count; ++mid) {
            const auto mem = front.ir.Mem(mid);
            if (mem.kind == GcnV2::Ps4Abi::MemKind::Export) {
                if (mem.exp_target == Shader::MotionVectors::Output) {
                    return false;
                }
                if (mem.exp_target < 8u && mem.exp_en != 0u) {
                    mrt_mask |= (1u << mem.exp_target);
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
        if (targeted_auto) {
            return std::popcount(mrt_mask | (1u << Shader::MotionVectors::Output)) >= 3 ||
                   (mrt_mask == 1u && canonical_fs->num_inputs >= 2u);
        }
        return mrt_mask != 0u;
    }
    return false;
}

CanonicalStageCompileResult TryCompileCanonicalMotionStageSpirv(
    const GcnV2::FrontEnd& front, GcnV2::Spirv::Stage stage, const Shader::Profile& profile,
    const GcnV2::Spirv::ReadyInfo& ready_info, u64 program_hash, u32 subgroup_size,
    const BbShaderScan::VsShaderMeta* vs_meta, const BbShaderScan::PsShaderMeta* ps_meta) {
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
        const u32 sw_idx = (stage == GcnV2::Spirv::Stage::Fragment) ? 0u : 3u;
        const u32 stage_sg =
            UnifySynthEnabled() ? profile.SubgroupSize(sw_idx) : profile.subgroup_size;
        const u32 profile_sg = stage_sg != 0u ? stage_sg : 64u;
        const bool auto_w32 = bb_env_on("BB_V2_AUTO_WAVE32") != 0 &&
                              (stage == GcnV2::Spirv::Stage::Fragment || !UnifySynthEnabled());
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
        const u32 rsrc1 = (stage == GcnV2::Spirv::Stage::Fragment && ps_meta != nullptr)
                              ? ps_meta->spi_shader_pgm_rsrc1_ps
                          : (stage == GcnV2::Spirv::Stage::Vertex && vs_meta != nullptr)
                              ? vs_meta->spi_shader_pgm_rsrc1_vs
                              : 0u;
        const bool has_rsrc1 = (stage == GcnV2::Spirv::Stage::Fragment && ps_meta != nullptr) ||
                               (stage == GcnV2::Spirv::Stage::Vertex && vs_meta != nullptr);
        res.float_modes = SynthesizeStageFloatModes(front.ir, profile, rsrc1, has_rsrc1);
        options.float_modes = &res.float_modes;
    }

    if (stage == GcnV2::Spirv::Stage::Vertex) {
        res.vertex_info = SynthesizeCanonicalVertexStageInfo(front, profile, false, vs_meta);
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
        res.fragment_info = SynthesizeCanonicalFragmentStageInfo(front, profile, ps_meta);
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
    const GcnV2::Spirv::ReadyInfo& ready_info,
    const BbShaderScan::VsShaderMeta* vs_meta, const BbShaderScan::PsShaderMeta* ps_meta) {
    if (cached.front == nullptr) {
        CanonicalStageCompileResult res{};
        res.stage = cached.stage;
        res.reason = "null_frontend";
        return res;
    }
    return TryCompileCanonicalMotionStageSpirv(*cached.front, cached.stage, profile, ready_info,
                                               cached.code_hash, cached.subgroup_size, vs_meta,
                                               ps_meta);
}

} // namespace Vulkan::ShaderV2
