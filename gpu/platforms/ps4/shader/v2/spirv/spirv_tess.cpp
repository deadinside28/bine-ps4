// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2, step 5: the tessellation patch interface. GCN passes the patch through
// LDS: the local stage writes the input control points there, the hull shader reads them and
// writes the output control points and the per-patch attributes after them, and the domain
// shader reads the result. Vulkan has no Workgroup storage in tessellation stages, so the
// accesses become the arrayed patch interface the old backend declares: one input variable at
// location 0 holding `hs_cp_stride / 16` attribute locations per control point, one output
// variable of the same shape for the hull stage, and one vec4 input/output per per-patch
// attribute at the locations after them. The addressing is recovered by folding the driver's
// tessellation-constants reads into the constants the translator is given (TessellationInfo),
// which is what the old frontend's hull transform does with ResolveTessConstantReads.
#include <array>
#include <bit>
#include <optional>
#include <unordered_set>
#include <vector>

#include "shader/v2/decode/gcn_register_model.h"
#include "shader/v2/spirv/ps4_spirv_emitter.h"

namespace GcnV2::Spirv {

namespace {

/// The instruction that defines `value`, or nullopt for an entry and a phi.
std::optional<Ir::Inst> InstOf(const Ir::Program& program, u32 value) {
    if (value == Ir::NoValue || value >= program.ValueCount()) {
        return std::nullopt;
    }
    const Ir::ValueInfo info = program.Value(value);
    if (info.kind != Ir::ValueKind::Inst || info.block == Ir::NoBlock ||
        info.block >= program.BlockCount()) {
        return std::nullopt;
    }
    const Ir::Block block = program.Block(info.block);
    if (info.index >= block.inst_count) {
        return std::nullopt;
    }
    return program.Inst(info.block, info.index);
}

/// The driver's tessellation-constants buffer is the nine-dword structure the old frontend reads
/// from guest memory (frontend/tessellation.h). Field order is that structure's.
constexpr u32 TessConstantCount = 9;

} // namespace

bool Ps4SpirvContext::TessConstantDword(u32 index, u32& bits) const {
    if (tess_ == nullptr || index >= TessConstantCount) {
        return false;
    }
    const Shader::TessellationDataConstantBuffer& c = tess_->constants;
    const std::array<u32, TessConstantCount> dwords{
        c.ls_stride,
        c.hs_cp_stride,
        c.num_patches,
        c.hs_output_base,
        c.patch_const_size,
        c.patch_const_base,
        c.patch_output_size,
        std::bit_cast<u32>(c.off_chip_tessellation_factor_threshold),
        c.first_edge_tess_factor_index,
    };
    bits = dwords[index];
    return true;
}

bool Ps4SpirvContext::TessFold(u32 value, u32& bits, u32 depth) const {
    if (depth > 24 || value == Ir::NoValue || value >= program_.ValueCount()) {
        return false;
    }
    const Ir::ValueInfo info = program_.Value(value);
    if (info.kind == Ir::ValueKind::Entry) {
        // The domain shader's V2 is the patch id within the VGT group; Vulkan evaluates one
        // patch per invocation, so the old frontend pins it to 0 (translate.cpp:317).
        if (stage_ == Stage::Domain && info.type == Ir::Type::B32 && info.var != Ir::NoVar) {
            if (Ir::GcnReg::IsVgpr(u16(info.var)) && Ir::GcnReg::VgprIndex(u16(info.var)) == 2) {
                bits = 0;
                return true;
            }
        }
        return false;
    }
    const std::optional<Ir::Inst> inst = InstOf(program_, value);
    if (!inst.has_value()) {
        return false;
    }
    const auto args = program_.Args(*inst);
    const auto fold = [&](u32 arg, u32& out) { return TessFold(arg, out, depth + 1); };
    switch (inst->op) {
    case Ir::Op::Const:
        bits = inst->imm;
        return true;
    case Ir::Op::Copy:
    case Ir::Op::Bitcast:
        return !args.empty() && fold(args[0], bits);
    case Ir::Op::IAdd:
    case Ir::Op::ISub:
    case Ir::Op::IMul:
    case Ir::Op::And:
    case Ir::Op::Or:
    case Ir::Op::Shl:
    case Ir::Op::ShrL: {
        u32 left = 0;
        u32 right = 0;
        if (args.size() < 2 || !fold(args[0], left) ||
            !fold(args[1], right)) {
            return false;
        }
        switch (inst->op) {
        case Ir::Op::IAdd:
            bits = left + right;
            break;
        case Ir::Op::ISub:
            bits = left - right;
            break;
        case Ir::Op::IMul:
            bits = left * right;
            break;
        case Ir::Op::And:
            bits = left & right;
            break;
        case Ir::Op::Or:
            bits = left | right;
            break;
        case Ir::Op::Shl:
            bits = right >= 32 ? 0 : left << right;
            break;
        default:
            bits = right >= 32 ? 0 : left >> right;
            break;
        }
        return true;
    }
    case Ir::Op::Bfe: {
        // The hull shader's packed V1: bits 0-7 are the patch id (Vulkan evaluates one patch
        // per invocation, so the old frontend pins it to 0) and bits 8-12 the invocation id,
        // which only a passthrough shader can fold (it runs one invocation).
        if (stage_ == Stage::Hull && args.size() >= 3) {
            u32 field_offset = 0;
            u32 field_count = 0;
            if (fold(args[1], field_offset) && fold(args[2], field_count)) {
                const Ir::ValueInfo& source_info = program_.Value(args[0]);
                if (source_info.kind == Ir::ValueKind::Entry && source_info.type == Ir::Type::B32 &&
                    source_info.var != Ir::NoVar) {
                    if (Ir::GcnReg::IsVgpr(u16(source_info.var)) &&
                        Ir::GcnReg::VgprIndex(u16(source_info.var)) == 1) {
                        if (field_offset == 0 && field_count <= 8) {
                            bits = 0;
                            return true;
                        }
                        if (field_offset == 8 && field_count <= 5 && TessPassthrough()) {
                            bits = 0;
                            return true;
                        }
                        return false;
                    }
                }
            }
        }
        u32 source = 0;
        u32 offset = 0;
        u32 count = 0;
        if (args.size() < 3 || !fold(args[0], source) ||
            !fold(args[1], offset) || !fold(args[2], count)) {
            return false;
        }
        if (offset >= 32) {
            bits = 0;
            return true;
        }
        const u32 room = 32 - offset;
        const u32 width = count < room ? count : room;
        const u32 mask = width == 32 ? ~0u : ((1u << width) - 1u);
        bits = (source >> offset) & mask;
        if ((inst->flags & Ir::FlagSigned) != 0 && width != 0 && width < 32 &&
            (bits & (1u << (width - 1))) != 0) {
            bits |= ~mask;
        }
        return true;
    }
    case Ir::Op::ScalarLoad: {
        // A read from the descriptor the LDS addresses are built from: the driver's
        // tessellation constants, whose values are draw state the caller passed in.
        if (!tess_constants_found_ || inst->imm >= program_.MemCount()) {
            return false;
        }
        const u32 slot =
            inst->imm < plan_.node_slots.size() ? plan_.node_slots[inst->imm] : Plan::NoSlot;
        if (slot == Plan::NoSlot || slot != tess_constants_slot_) {
            return false;
        }
        const Ir::MemInfo mem = program_.Mem(inst->imm);
        const u32 index = mem.offset / 4 + mem.word;
        // The region-base constants (HsNumPatch, HsOutputBase, PatchConstBase) are replaced
        // with zero, as the old frontend's ResolveTessConstantReads does: an address is then
        // relative to its region and the region itself comes from TessRegionOf.
        if (index == 2 || index == 3 || index == 5) {
            bits = 0;
            return true;
        }
        return TessConstantDword(index, bits);
    }
    default:
        return false;
    }
}

bool Ps4SpirvContext::TessFindConstants(u32 value) {
    // The old frontend finds the tessellation-constants V# the same way: the buffer descriptor
    // a constant-buffer read in an LDS address goes through (FindTessConstants). Every such
    // read in the program must name the same descriptor; two would make the address ambiguous.
    std::unordered_set<u32> visited;
    std::vector<u32> work{value};
    bool saw_load = false;
    while (!work.empty()) {
        const u32 current = work.back();
        work.pop_back();
        if (current == Ir::NoValue || current >= program_.ValueCount() ||
            !visited.insert(current).second) {
            continue;
        }
        const std::optional<Ir::Inst> inst = InstOf(program_, current);
        if (!inst.has_value()) {
            continue;
        }
        if (inst->op == Ir::Op::ScalarLoad) {
            saw_load = true;
            if (inst->imm >= program_.MemCount()) {
                return Fail("tess_address", "scalar load without payload");
            }
            const u32 slot =
                inst->imm < plan_.node_slots.size() ? plan_.node_slots[inst->imm] : Plan::NoSlot;
            if (slot != Plan::NoSlot && tess_constants_slot_ == Plan::NoSlot) {
                tess_constants_slot_ = slot;
            } else if (slot != Plan::NoSlot && slot != tess_constants_slot_) {
                return Fail("tess_address", "two constant buffers feed an LDS address");
            }
            continue;
        }
        const auto args = program_.Args(*inst);
        work.insert(work.end(), args.begin(), args.end());
    }
    if (saw_load && tess_constants_slot_ == Plan::NoSlot) {
        // A descriptor the planner could not trace cannot be replaced by values; the address
        // would silently read another buffer.
        return Fail("tess_address", "untraced descriptor in an LDS address");
    }
    tess_constants_found_ = true;
    return true;
}

Sirit::Id Ps4SpirvContext::TessAddressValue(u32 value) {
    u32 folded = 0;
    if (TessFold(value, folded)) {
        return ConstU32(folded);
    }
    if (const auto it = tess_values_.find(value); it != tess_values_.end()) {
        return it->second;
    }
    const std::optional<Ir::Inst> inst = InstOf(program_, value);
    if (!inst.has_value()) {
        // An entry or phi value: the module already holds it (the domain entry mapping puts
        // gl_TessCoord and gl_PrimitiveID there), so the address uses it as is.
        return ValueOrUndef(value);
    }
    const auto args = program_.Args(*inst);
    Sirit::Id result{};
    Sirit::Id result_type = T(Basic::U32);
    const auto arg = [&](u32 index) { return TessAddressValue(args[index]); };
    switch (inst->op) {
    case Ir::Op::IAdd:
        result = module_.OpIAdd(T(Basic::U32), arg(0), arg(1));
        break;
    case Ir::Op::ISub:
        result = module_.OpISub(T(Basic::U32), arg(0), arg(1));
        break;
    case Ir::Op::IMul:
        result = module_.OpIMul(T(Basic::U32), arg(0), arg(1));
        break;
    case Ir::Op::IMulHi: {
        // Only the high dword is an address in these programs (the low one is a separate
        // instruction), so extract it from SPIR-V's two-word multiply.
        const bool signed_op = (inst->flags & Ir::FlagSigned) != 0;
        const Sirit::Id component = signed_op ? T(Basic::I32) : T(Basic::U32);
        const Sirit::Id pair =
            module_.TypeStruct(std::span<const Sirit::Id>({component, component}));
        const Sirit::Id product =
            signed_op
                ? module_.OpSMulExtended(pair, AsI32(arg(0)), AsI32(arg(1)))
                : module_.OpUMulExtended(pair, AsU32(arg(0)), AsU32(arg(1)));
        const Sirit::Id high = module_.OpCompositeExtract(component, product, 1u);
        result = signed_op ? module_.OpBitcast(T(Basic::U32), high) : high;
        break;
    }
    case Ir::Op::Make64: {
        // The lane-select mask is two user-data dwords. The result stays 64-bit: LaneSelect is
        // its only consumer, and every other address term is 32-bit.
        const Sirit::Id lo = module_.OpUConvert(T(Basic::U64), AsU32(arg(0)));
        const Sirit::Id hi = module_.OpShiftLeftLogical(
            T(Basic::U64), module_.OpUConvert(T(Basic::U64), AsU32(arg(1))), ConstU32(32));
        result = module_.OpBitwiseOr(T(Basic::U64), lo, hi);
        result_type = T(Basic::U64);
        break;
    }
    case Ir::Op::Ballot: {
        // The hull prologue turns a per-lane comparison into the exec pair (Lo32/Hi32) and back
        // into a lane-select mask. The predicate itself is an ordinary ALU value that the
        // module already holds: an address may only use values defined before the access, and
        // a missing one is reported as a forward reference.
        result = BallotMask(As(ValueOrUndef(args[0]), T(Basic::Bool)));
        result_type = T(Basic::U64);
        break;
    }
    case Ir::Op::Lo32:
        // The lane-select mask feeds the address as its low dword; SPIR-V's convert truncates.
        result = module_.OpUConvert(T(Basic::U32), AsU64(arg(0)));
        break;
    case Ir::Op::Hi32:
        result = module_.OpUConvert(
            T(Basic::U32),
            module_.OpShiftRightLogical(T(Basic::U64), AsU64(arg(0)), ConstU32(32)));
        break;
    case Ir::Op::And:
        if (inst->type == Ir::Type::U1) {
            result = module_.OpLogicalAnd(T(Basic::Bool), As(arg(0), T(Basic::Bool)),
                                          As(arg(1), T(Basic::Bool)));
            result_type = T(Basic::Bool);
        } else {
            result = module_.OpBitwiseAnd(T(Basic::U32), arg(0), arg(1));
        }
        break;
    case Ir::Op::Or:
        if (inst->type == Ir::Type::U1) {
            result = module_.OpLogicalOr(T(Basic::Bool), As(arg(0), T(Basic::Bool)),
                                         As(arg(1), T(Basic::Bool)));
            result_type = T(Basic::Bool);
        } else {
            result = module_.OpBitwiseOr(T(Basic::U32), arg(0), arg(1));
        }
        break;
    case Ir::Op::Select: {
        if (args.size() < 3) {
            Fail("tess_address", "Select operands");
            return ConstU32(0);
        }
        result = module_.OpSelect(T(Basic::U32), As(arg(0), T(Basic::Bool)), arg(1), arg(2));
        break;
    }
    case Ir::Op::Shl:
        result = module_.OpShiftLeftLogical(T(Basic::U32), arg(0), arg(1));
        break;
    case Ir::Op::ShrL:
        result = module_.OpShiftRightLogical(T(Basic::U32), arg(0), arg(1));
        break;
    case Ir::Op::LaneSelect: {
        // V_CNDMASK_B32 selects between two address terms with the lane's VCC bit. The module
        // is a subgroup per wave (the scan and the runtime pass the wave size).
        if (args.size() < 3) {
            Fail("tess_address", "LaneSelect operands");
            return ConstU32(0);
        }
        module_.AddCapability(spv::Capability::GroupNonUniform);
        module_.AddCapability(spv::Capability::GroupNonUniformBallot);
        const Sirit::Id mask = AsU64(arg(0));
        const Sirit::Id lane = module_.OpUConvert(T(Basic::U64), SubgroupLane());
        const Sirit::Id shifted = module_.OpShiftRightLogical(T(Basic::U64), mask, lane);
        const Sirit::Id bit = module_.OpUConvert(
            T(Basic::U32),
            module_.OpBitwiseAnd(T(Basic::U64), shifted, ConstU64(1)));
        const Sirit::Id condition = module_.OpINotEqual(T(Basic::Bool), bit, ConstU32(0));
        result = module_.OpSelect(T(Basic::U32), condition, arg(1), arg(2));
        break;
    }
    case Ir::Op::Bfe: {
        // A field of a runtime value (the hull shader's packed V1 beyond the folded fields, or
        // a user-data dword): SPIR-V's bit-field extract takes the same operands, including a
        // dynamic offset and width.
        if (args.size() < 3) {
            Fail("tess_address", "Bfe operands");
            return ConstU32(0);
        }
        const Sirit::Id source = AsU32(arg(0));
        const Sirit::Id offset = arg(1);
        const Sirit::Id count = arg(2);
        if ((inst->flags & Ir::FlagSigned) != 0) {
            result = module_.OpBitcast(T(Basic::U32),
                                       module_.OpBitFieldSExtract(T(Basic::I32), AsI32(source),
                                                                  offset, count));
        } else {
            result = module_.OpBitFieldUExtract(T(Basic::U32), source, offset, count);
        }
        break;
    }
    default:
        Fail("tess_address", "op=" + std::to_string(u32(inst->op)));
        return ConstU32(0);
    }
    // Record the type so later AsU32/AsI32/AsU64 calls see the truth: SPIR-V instructions built
    // directly through the module builder are not tracked, and an untracked value makes As()
    // skip the conversion it owes (that produced a uint base for a signed bit-field extract).
    NoteType(result, result_type);
    tess_values_.emplace(value, result);
    return result;
}

bool Ps4SpirvContext::TessAddress(const Ir::Inst& inst, const Ir::MemInfo& mem, Sirit::Id& value,
                          bool& constant, u32& bits) {
    if (tess_ == nullptr) {
        return Fail("tess_state", "missing tessellation state");
    }
    const auto args = program_.Args(inst);
    if (mem.address_arg == Ir::NoArg || mem.address_arg >= args.size()) {
        return Fail("tess_address", "LDS access without a VADDR");
    }
    const u32 address = args[mem.address_arg];
    if (!tess_constants_found_ && !TessFindConstants(address)) {
        return false;
    }
    constant = TessFold(address, bits);
    value = constant ? ConstU32(bits) : TessAddressValue(address);
    return !HasFailed();
}

u32 Ps4SpirvContext::TessNumAttributes() const {
    return tess_ == nullptr ? 0 : (tess_->constants.hs_cp_stride + 15) / 16;
}

bool Ps4SpirvContext::TessPassthrough() const {
    // The old frontend's TcsRuntimeInfo::IsPassthrough: one invocation, no separate output
    // region, and the same stride on both sides. The header also documents output_control_points
    // 1 as the marker; both must agree, so a caller that sets only one is refused in
    // CheckSupported rather than copied with the wrong control-point count.
    return tess_ != nullptr && tess_->output_control_points == 1 &&
           tess_->constants.hs_output_base == 0 &&
           tess_->constants.ls_stride == tess_->constants.hs_cp_stride;
}

u32 Ps4SpirvContext::TessPatchSize() const {
    // A passthrough hull shader writes no control points: the module copies the input patch and
    // runs as many invocations as the input patch has control points.
    return TessPassthrough() ? tess_->input_control_points : tess_->output_control_points;
}

u32 Ps4SpirvContext::TessInputAttributes() const {
    if (tess_ == nullptr) {
        return 0;
    }
    const u32 stride = stage_ == Stage::Hull ? tess_->constants.ls_stride
                                             : tess_->constants.hs_cp_stride;
    return (stride + 15) / 16;
}

Ps4SpirvContext::TessRegion Ps4SpirvContext::TessRegionOf(const Ir::Inst& inst, const Ir::MemInfo& mem) {
    const auto args = program_.Args(inst);
    if (tess_ == nullptr || mem.address_arg == Ir::NoArg ||
        mem.address_arg >= args.size()) {
        return TessRegion::Input;
    }
    const u32 address = args[mem.address_arg];
    if (!tess_constants_found_ && !TessFindConstants(address)) {
        return TessRegion::Input;
    }
    // The old frontend's RegionBaseWalker: a per-patch base counts twice, an output-region base
    // once, and an access whose address reaches none of them is the input control points.
    u32 weight = 0;
    std::unordered_set<u32> visited;
    std::vector<u32> work{address};
    while (!work.empty()) {
        const u32 current = work.back();
        work.pop_back();
        if (current == Ir::NoValue || current >= program_.ValueCount() ||
            !visited.insert(current).second) {
            continue;
        }
        const std::optional<Ir::Inst> node = InstOf(program_, current);
        if (!node.has_value()) {
            continue;
        }
        if (node->op == Ir::Op::ScalarLoad && node->imm < program_.MemCount()) {
            const u32 slot =
                node->imm < plan_.node_slots.size() ? plan_.node_slots[node->imm] : Plan::NoSlot;
            if (slot != Plan::NoSlot && slot == tess_constants_slot_) {
                const Ir::MemInfo load = program_.Mem(node->imm);
                const u32 index = load.offset / 4 + load.word;
                if (index == 2 || index == 3) {
                    weight += 1;
                } else if (index == 5) {
                    weight += 2;
                }
            }
            continue;
        }
        const auto node_args = program_.Args(*node);
        work.insert(work.end(), node_args.begin(), node_args.end());
    }
    if (weight == 0) {
        return TessRegion::Input;
    }
    if (stage_ == Stage::Hull && TessPassthrough()) {
        // No output control points in LDS: such a shader writes per-patch constants only.
        if (weight > 1) {
            Fail("tess_region", "ambiguous passthrough LDS region");
            return TessRegion::Input;
        }
        return TessRegion::Patch;
    }
    if (weight == 1) {
        return TessRegion::Output;
    }
    if (weight == 2) {
        return TessRegion::Patch;
    }
    Fail("tess_region", "ambiguous LDS region");
    return TessRegion::Input;
}

bool Ps4SpirvContext::TessFoldAddress(u32 value, u32& bits) {
    return TessFold(value, bits);
}

bool Ps4SpirvContext::TessFactorBuffer(u32 value) const {
    if (tess_ == nullptr || tess_->factor_buffer_sgpr >= Ir::GcnReg::SgprCount) {
        return false;
    }
    // The prologue may move the register through a copy; an arithmetic expression is not the
    // register any more, and matching it would misclassify a guest-memory store.
    for (u32 depth = 0; depth < 8; ++depth) {
        if (value == Ir::NoValue || value >= program_.ValueCount()) {
            return false;
        }
        const Ir::ValueInfo info = program_.Value(value);
        if (info.kind == Ir::ValueKind::Entry) {
            if (info.type != Ir::Type::B32 || info.var == Ir::NoVar) {
                return false;
            }
            return Ir::GcnReg::IsSgpr(u16(info.var)) &&
                   Ir::GcnReg::SgprIndex(u16(info.var)) == tess_->factor_buffer_sgpr;
        }
        const std::optional<Ir::Inst> inst = InstOf(program_, value);
        if (!inst.has_value() || program_.Args(*inst).empty() ||
            (inst->op != Ir::Op::Copy && inst->op != Ir::Op::Bitcast)) {
            return false;
        }
        value = program_.Args(*inst)[0];
    }
    return false;
}


bool Ps4SpirvContext::TessAccessConstant(u32 offset, TessRegion region, bool store, Sirit::Id value,
                                 Sirit::Id& loaded) {
    const Shader::TessellationDataConstantBuffer& c = tess_->constants;
    if (offset % 4 != 0) {
        return Fail("tess_address", "LDS offset " + std::to_string(offset));
    }
    // Addresses built from the driver's constants have the region bases folded to zero, so the
    // region comes from TessRegionOf. A literal address may still carry a base; fall back to the
    // layout thresholds only when that base is nonzero and the literal reaches it.
    const bool literal_patch = region == TessRegion::Input && c.patch_const_base != 0 &&
                               c.patch_const_size != 0 && offset >= c.patch_const_base;
    const bool literal_output = region == TessRegion::Input && stage_ == Stage::Hull &&
                                c.hs_output_base != 0 && c.patch_output_size != 0 &&
                                offset >= c.hs_output_base && !literal_patch;
    if (region == TessRegion::Patch || literal_patch) {
        // Per-patch attribute: the patch itself is implicit in Vulkan's Patch storage.
        const u32 relative = literal_patch ? offset - c.patch_const_base : offset;
        const u32 attribute = relative / 16;
        const u32 component = (relative % 16) / 4;
        if (attribute >= 30) {
            return Fail("tess_attr", std::to_string(attribute));
        }
        if (store) {
            if (stage_ != Stage::Hull) {
                return Fail("tess_region", "per-patch store outside a hull program");
            }
            WriteComponent(TessPatchVar(attribute, true), component, value);
            return true;
        }
        if (stage_ != Stage::Domain) {
            // A hull shader has no per-patch input: the old backend declares none either.
            return Fail("tess_region", "per-patch read outside a domain program");
        }
        const Sirit::Id var = TessPatchVar(attribute, false);
        const Sirit::Id pointer =
            module_.OpAccessChain(Ptr(spv::StorageClass::Input, T(Basic::F32)), var,
                                  ConstU32(component));
        loaded = module_.OpLoad(T(Basic::F32), pointer);
        return true;
    }
    const u32 output_stride = c.hs_cp_stride;
    if ((region == TessRegion::Output && stage_ == Stage::Hull) || literal_output) {
        if (output_stride == 0 || output_stride % 16 != 0) {
            return Fail("tess_state", "output stride " + std::to_string(output_stride));
        }
        const u32 relative = literal_output ? offset - c.hs_output_base : offset;
        const u32 control_point = relative / output_stride;
        const u32 attribute = (relative % output_stride) / 16;
        const u32 component = (relative % 16) / 4;
        if (attribute >= TessNumAttributes()) {
            return Fail("tess_attr", std::to_string(attribute));
        }
        if (store) {
            // A hull invocation writes its own output control point; the address's control
            // point is the invocation id (the old frontend's hull transform drops it the same
            // way).
            const Sirit::Id pointer = module_.OpAccessChain(
                Ptr(spv::StorageClass::Output, T(Basic::F32)), TessOutputVar(),
                module_.OpLoad(T(Basic::U32), TessInvocationIdVar()), ConstU32(attribute),
                ConstU32(component));
            module_.OpStore(pointer, value);
            return true;
        }
        if (control_point >= tess_->output_control_points) {
            return Fail("tess_region", "output control point " + std::to_string(control_point));
        }
        const Sirit::Id pointer = module_.OpAccessChain(
            Ptr(spv::StorageClass::Output, T(Basic::F32)), TessOutputVar(),
            ConstU32(control_point), ConstU32(attribute), ConstU32(component));
        loaded = module_.OpLoad(T(Basic::F32), pointer);
        return true;
    }
    // The input patch: the local stage's output for a hull shader, the hull shader's output
    // control points for a domain shader.
    const u32 stride = stage_ == Stage::Hull ? c.ls_stride : c.hs_cp_stride;
    if (stride == 0 || stride % 16 != 0) {
        return Fail("tess_state", "input stride " + std::to_string(stride));
    }
    const u32 control_point = offset / stride;
    const u32 attribute = (offset % stride) / 16;
    const u32 component = (offset % 16) / 4;
    if (store) {
        // The old hull transform allows only output control points and per-patch constants.
        return Fail("tess_region", "store in the input control-point region");
    }
    const u32 attributes = stage_ == Stage::Hull ? TessInputAttributes() : TessNumAttributes();
    if (attribute >= attributes) {
        return Fail("tess_attr", std::to_string(attribute));
    }
    if (control_point >= tess_->input_control_points) {
        return Fail("tess_region", "control point " + std::to_string(control_point));
    }
    const Sirit::Id pointer = module_.OpAccessChain(
        Ptr(spv::StorageClass::Input, T(Basic::F32)), TessInputVar(), ConstU32(control_point),
        ConstU32(attribute), ConstU32(component));
    loaded = module_.OpLoad(T(Basic::F32), pointer);
    return true;
}

bool Ps4SpirvContext::TessAccessDynamic(Sirit::Id address, TessRegion region, bool store, Sirit::Id value,
                                Sirit::Id& loaded) {
    const Shader::TessellationDataConstantBuffer& c = tess_->constants;
    if (region == TessRegion::Patch) {
        // A per-patch offset has to name one Vulkan location; a runtime one has none.
        return Fail("tess_region", "dynamic per-patch address");
    }
    // The bases are already folded to zero, so the address starts at its region.
    const u32 stride =
        stage_ == Stage::Hull && region == TessRegion::Input ? c.ls_stride : c.hs_cp_stride;
    if (stride == 0 || stride % 16 != 0) {
        return Fail("tess_state", "control point stride " + std::to_string(stride));
    }
    const Sirit::Id control_point = module_.OpUDiv(T(Basic::U32), address, ConstU32(stride));
    const Sirit::Id remainder = module_.OpUMod(T(Basic::U32), address, ConstU32(stride));
    const Sirit::Id attribute =
        module_.OpShiftRightLogical(T(Basic::U32), remainder, ConstU32(4));
    const Sirit::Id component = module_.OpShiftRightLogical(
        T(Basic::U32), module_.OpBitwiseAnd(T(Basic::U32), remainder, ConstU32(15u)),
        ConstU32(2));
    if (store) {
        if (stage_ != Stage::Hull || region != TessRegion::Output) {
            return Fail("tess_region", "dynamic store outside the hull output region");
        }
        const Sirit::Id pointer = module_.OpAccessChain(
            Ptr(spv::StorageClass::Output, T(Basic::F32)), TessOutputVar(),
            module_.OpLoad(T(Basic::U32), TessInvocationIdVar()), attribute, component);
        module_.OpStore(pointer, value);
        return true;
    }
    const Sirit::Id pointer = module_.OpAccessChain(
        Ptr(spv::StorageClass::Input, T(Basic::F32)), TessInputVar(), control_point, attribute,
        component);
    loaded = module_.OpLoad(T(Basic::F32), pointer);
    return true;
}

bool Ps4SpirvContext::TessWriteFactor(u32 index, Sirit::Id value) {
    // Triangles store three edge factors then the interior one; quads four edges and two
    // interior; isolines two edges (frontend/ir/passes/hull_shader_transform.cpp, TessFactor).
    u32 outer = 0;
    u32 inner = 0;
    bool use_inner = false;
    switch (tess_->primitive) {
    case ::Gcn::TessellationType::Isoline:
        if (index >= 2) {
            return Fail("tess_factor", "isoline factor " + std::to_string(index));
        }
        outer = index;
        break;
    case ::Gcn::TessellationType::Triangle:
        if (index >= 4) {
            return Fail("tess_factor", "triangle factor " + std::to_string(index));
        }
        if (index == 3) {
            inner = 0;
            use_inner = true;
        } else {
            outer = index;
        }
        break;
    case ::Gcn::TessellationType::Quad:
        if (index >= 6) {
            return Fail("tess_factor", "quad factor " + std::to_string(index));
        }
        if (index >= 4) {
            inner = index - 4;
            use_inner = true;
        } else {
            outer = index;
        }
        break;
    default:
        return Fail("tess_factor", "unknown topology");
    }
    if (use_inner) {
        WriteComponent(TessLevelInnerVar(), inner, value);
    } else {
        WriteComponent(TessLevelOuterVar(), outer, value);
    }
    return true;
}

bool Ps4SpirvContext::EmitHullFactorStore(const Ir::Inst& inst, const Ir::MemInfo& mem) {
    if (stage_ != Stage::Hull) {
        return Fail("tess_factor", "factor store outside a hull program");
    }
    const auto args = program_.Args(inst);
    if (mem.data_arg == Ir::NoArg || mem.data_words == 0 ||
        mem.data_arg + mem.data_words > args.size()) {
        return Fail("tess_factor", "factor store data operands");
    }
    u32 offset = 0;
    if ((mem.flags & Ir::MemOffen) != 0) {
        if (mem.address_arg == Ir::NoArg || mem.address_arg >= args.size() ||
            !TessFoldAddress(args[mem.address_arg], offset)) {
            // A runtime factor address would alias another factor's built-in.
            return Fail("tess_factor", "dynamic tessellation-factor address");
        }
    }
    offset += mem.offset;
    if (offset % 4 != 0) {
        return Fail("tess_factor", "factor offset " + std::to_string(offset));
    }
    for (u32 word = 0; word < mem.data_words; ++word) {
        if (!TessWriteFactor(offset / 4 + word, Value(args[mem.data_arg + word]))) {
            return false;
        }
    }
    return true;
}

bool Ps4SpirvContext::EmitHullCopy() {
    // A passthrough hull shader writes no control points; the old frontend copies each
    // invocation's input control point to its output (CopyInputsToOutputs).
    if (stage_ != Stage::Hull || !TessPassthrough()) {
        return true;
    }
    const Sirit::Id invocation = module_.OpLoad(T(Basic::U32), TessInvocationIdVar());
    const Sirit::Id input_pointer_type = Ptr(spv::StorageClass::Input, T(Basic::F32));
    const Sirit::Id output_pointer_type = Ptr(spv::StorageClass::Output, T(Basic::F32));
    for (u32 attribute = 0; attribute < TessInputAttributes(); ++attribute) {
        for (u32 component = 0; component < 4; ++component) {
            const Sirit::Id input = module_.OpAccessChain(
                input_pointer_type, TessInputVar(), invocation, ConstU32(attribute),
                ConstU32(component));
            const Sirit::Id value = module_.OpLoad(T(Basic::F32), input);
            const Sirit::Id output = module_.OpAccessChain(
                output_pointer_type, TessOutputVar(), invocation, ConstU32(attribute),
                ConstU32(component));
            module_.OpStore(output, value);
        }
    }
    return true;
}

bool Ps4SpirvContext::EmitTessShared(const Ir::Inst& inst, const Ir::MemInfo& mem) {
    const bool store = mem.kind == Ir::MemKind::SharedStore;
    if (stage_ != Stage::Hull && stage_ != Stage::Domain) {
        return Fail("shared_or_atomic", "LDS in " + std::string(StageName(stage_)));
    }
    if (mem.size != 4 && mem.size != 8) {
        const std::string name = program_.MemName(mem.name);
        return Fail("tess_size", name.empty() ? std::string("?") : name);
    }
    Sirit::Id base{};
    bool constant = false;
    u32 bits = 0;
    if (!TessAddress(inst, mem, base, constant, bits)) {
        return false;
    }
    const u32 bytes = mem.size != 0 ? mem.size : 4;
    const u32 element_words = (bytes + 3) / 4;
    const bool dual = (mem.flags & Ir::MemDual) != 0;
    const u32 scale = bytes * ((mem.flags & Ir::MemStride) != 0 ? 64u : 1u);
    const u32 lanes = dual ? 2 : 1;
    const TessRegion region = TessRegionOf(inst, mem);
    const std::vector<u32> results = store ? std::vector<u32>{} : MemResults(inst.imm);
    u32 data = mem.data_arg;
    for (u32 lane = 0; lane < lanes; ++lane) {
        const u32 lane_offset = dual ? u32(lane == 0 ? mem.ds_offset0 : mem.ds_offset1) * scale
                                     : u32(mem.ds_offset);
        for (u32 word = 0; word < element_words; ++word) {
            const u32 immediate = lane_offset + word * 4;
            Sirit::Id loaded{};
            Sirit::Id stored{};
            if (store) {
                const auto args = program_.Args(inst);
                if (data + word >= args.size()) {
                    return Fail("tess_address", "store data operands");
                }
                stored = Value(args[data + word]);
            }
            if (constant) {
                if (!TessAccessConstant(bits + immediate, region, store, stored, loaded)) {
                    return false;
                }
            } else {
                const Sirit::Id address = immediate == 0
                                              ? base
                                              : module_.OpIAdd(T(Basic::U32), base,
                                                               ConstU32(immediate));
                if (!TessAccessDynamic(address, region, store, stored, loaded)) {
                    return false;
                }
            }
            if (!store) {
                const u32 result = lane * element_words + word;
                if (result < results.size() && results[result] != Ir::NoValue) {
                    SetValue(results[result],
                             module_.OpBitcast(T(Basic::U32), loaded), T(Basic::U32));
                }
            }
        }
        if (store) {
            data += element_words;
        }
    }
    return true;
}

} // namespace GcnV2::Spirv
