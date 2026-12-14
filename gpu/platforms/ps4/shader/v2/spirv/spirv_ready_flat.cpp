// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2: BB_V2_READY_FLAT_ROOTS. The recording CPU resolves a Ready draw's root
// SRTs and its first dense V# slots into device addresses (render/v2_ready_flat.cpp) and pushes
// the ReadyFlatArgs row's BDA. This file reads a pushed root word or typed V# element straight
// through PhysicalStorageBuffer behind a non-zero root/slot guard; a root or V# the CPU could
// not resolve is zero, and that read keeps the page-table reader (spirv_ready.cpp).
#include <optional>

#include "shader/abi_v2/ready.h"
#include "shader/abi_v2/ready_gpu_prep.h"
#include "shader/v2/decode/gcn_register_model.h"
#include "shader/v2/spirv/ps4_spirv_emitter.h"

namespace GcnV2::Spirv {

namespace {
/// The instruction behind an IR value (as RootSpans in render/v2_ready_gate.cpp).
std::optional<Ir::Inst> DefInst(const Ir::Program& program, u32 value) {
    if (value == Ir::NoValue || value >= program.ValueCount()) {
        return std::nullopt;
    }
    const Ir::ValueInfo info = program.Value(value);
    return info.kind == Ir::ValueKind::Inst && info.block != Ir::NoBlock
               ? std::optional<Ir::Inst>{program.Inst(info.block, info.index)}
               : std::nullopt;
}

u32 StripValue(const Ir::Program& program, u32 value) {
    for (u32 depth = 0; depth < 32; ++depth) {
        const auto inst = DefInst(program, value);
        if (!inst.has_value() || (inst->op != Ir::Op::Copy && inst->op != Ir::Op::Bitcast) ||
            program.Args(*inst).empty()) {
            break;
        }
        value = program.Args(*inst)[0];
    }
    return value;
}

u32 SgprOf(const Ir::Program& program, u32 value) {
    value = StripValue(program, value);
    if (value == Ir::NoValue || value >= program.ValueCount()) {
        return ~0u;
    }
    const Ir::ValueInfo info = program.Value(value);
    if (info.kind != Ir::ValueKind::Entry || info.var == Ir::NoVar) {
        return ~0u;
    }
    const u16 v = u16(info.var);
    return Ir::GcnReg::IsSgpr(v) ? Ir::GcnReg::SgprIndex(v) : ~0u;
}

bool Level1SrtLoad(const Ir::Program& program, u32 value, u32& out_root, u32& out_offset) {
    const auto inst = DefInst(program, StripValue(program, value));
    if (!inst.has_value() || inst->op != Ir::Op::ScalarLoad || inst->imm >= program.MemCount()) {
        return false;
    }
    const Ir::MemInfo m = program.Mem(inst->imm);
    const auto args = program.Args(*inst);
    if (m.kind != Ir::MemKind::ScalarLoad || m.resource_arg != Ir::NoArg ||
        m.address_arg == Ir::NoArg || m.address_arg >= args.size()) {
        return false;
    }
    const auto ptr = DefInst(program, StripValue(program, args[m.address_arg]));
    if (!ptr.has_value() || ptr->op != Ir::Op::Make64 || program.Args(*ptr).size() != 2) {
        return false;
    }
    const auto ptr_args = program.Args(*ptr);
    const u32 r = SgprOf(program, ptr_args[0]);
    if (r >= 15 || SgprOf(program, ptr_args[1]) != r + 1) {
        return false;
    }
    u64 off = u64(m.offset) + 4ull * u64(m.word);
    if ((m.flags & Ir::MemImmOffset) == 0) {
        if (m.offset_arg == Ir::NoArg || m.offset_arg >= args.size()) {
            return false;
        }
        const auto o = DefInst(program, StripValue(program, args[m.offset_arg]));
        if (!o.has_value() || o->op != Ir::Op::Const) {
            return false;
        }
        off += o->imm;
    }
    if (off + 4ull > 4096ull) {
        return false;
    }
    out_root = r;
    out_offset = u32(off);
    return true;
}

bool NestedSrtKey(const Ir::Program& program, const Ir::Inst& inst, const Ir::MemInfo& mem,
                  u32& out_root, u32& out_ptr_offset) {
    const auto args = program.Args(inst);
    if (mem.kind != Ir::MemKind::ScalarLoad || mem.resource_arg != Ir::NoArg ||
        mem.address_arg == Ir::NoArg || mem.address_arg >= args.size()) {
        return false;
    }
    const auto pointer = DefInst(program, StripValue(program, args[mem.address_arg]));
    if (!pointer.has_value() || pointer->op != Ir::Op::Make64 ||
        program.Args(*pointer).size() != 2) {
        return false;
    }
    const auto ptr_args = program.Args(*pointer);
    u32 r0 = 0, off0 = 0, r1 = 0, off1 = 0;
    if (!Level1SrtLoad(program, ptr_args[0], r0, off0) ||
        !Level1SrtLoad(program, ptr_args[1], r1, off1) || r0 != r1 || off1 != off0 + 4u ||
        off0 + 8u > 4096u) {
        return false;
    }
    out_root = r0;
    out_ptr_offset = off0;
    return true;
}
} // namespace

int Ps4SpirvContext::ReadyRootIndex(const Ir::Inst& inst, const Ir::MemInfo& mem) const {
    const auto args = program_.Args(inst);
    if (mem.kind != Ir::MemKind::ScalarLoad || mem.resource_arg != Ir::NoArg ||
        mem.address_arg == Ir::NoArg || mem.address_arg >= args.size()) {
        return -1;
    }
    const auto pointer = DefInst(program_, StripValue(program_, args[mem.address_arg]));
    if (!pointer.has_value() || pointer->op != Ir::Op::Make64 ||
        program_.Args(*pointer).size() != 2) {
        return -1;
    }
    const auto ptr_args = program_.Args(*pointer);
    const u32 root = SgprOf(program_, ptr_args[0]);
    if (root >= 15 || SgprOf(program_, ptr_args[1]) != root + 1) {
        return -1;
    }
    return int(root);
}

int Ps4SpirvContext::ReadyNestedSrtIndex(const Ir::Inst& inst, const Ir::MemInfo& mem) const {
    if (ready_ == nullptr || !ready_->nested_srt || ready_->multistage) {
        return -1;
    }
    u32 root = 0, ptr_offset = 0;
    if (!NestedSrtKey(program_, inst, mem, root, ptr_offset)) {
        return -1;
    }
    for (size_t i = 0; i < ready_nested_srt_list_.size(); ++i) {
        if (ready_nested_srt_list_[i].first == root &&
            ready_nested_srt_list_[i].second == ptr_offset) {
            return int(i);
        }
    }
    return -1;
}

int Ps4SpirvContext::ReadyBufferOrdinal(u32 slot) const {
    if (slot >= plan_.resources.size() ||
        plan_.resources[slot].kind != Plan::ResourceKind::Buffer ||
        (ready_ != nullptr && ready_->dynamic_bda &&
         IsDynamicReadOnlyGraphicsPlanResource(plan_.resources[slot]))) {
        return -1;
    }
    u32 ordinal = 0;
    for (u32 i = 0; i < slot; ++i) {
        if (plan_.resources[i].kind == Plan::ResourceKind::Buffer) {
            if (ready_ != nullptr && ready_->dynamic_bda &&
                !IsLoweredStageBufferResource(program_, plan_, stage_, i) &&
                IsDynamicReadOnlyGraphicsPlanResource(plan_.resources[i])) {
                continue;
            }
            ++ordinal;
        }
    }
    const bool ext_usable =
        ready_ != nullptr && ready_->nested_srt && (!ready_->multistage || ready_->gpu_flat_prep);
    const u32 limit = ext_usable ? Shader::AbiV2::ReadyFlatTotalVSharpSlots
                                 : Shader::AbiV2::ReadyFlatVSharpSlots;
    return ordinal < limit ? int(ordinal) : -1;
}

void Ps4SpirvContext::DeclareReadyFlat() {
    if (ready_ == nullptr || (!ready_->flat_roots && !IsAuxReadyStage())) {
        return;
    }
    const auto fn = spv::StorageClass::Function;
    const auto u32_type = T(Basic::U32);
    const auto u64_type = T(Basic::U64);
    ready_flat_bda_var_ = module_.AddLocalVariable(Ptr(fn, u64_type), fn);
    module_.Name(ready_flat_bda_var_, "ready_flat_bda");
    if (ready_->gpu_flat_prep) {
        ready_row_bda_var_ = module_.AddLocalVariable(Ptr(fn, u64_type), fn);
        module_.Name(ready_row_bda_var_, "ready_row_bda");
    }
    if (ready_->slim_6mrt && ready_->flat_roots) {
        ready_zero_bda_var_ = module_.AddLocalVariable(Ptr(fn, u64_type), fn);
        module_.Name(ready_zero_bda_var_, "ready_zero_bda");
    }
    if (IsAuxReadyStage()) {
        for (auto& var : ready_aux_ud_vars_) {
            var = module_.AddLocalVariable(Ptr(fn, u32_type), fn);
            module_.Name(var, "ready_aux_ud");
        }
    }
    if (!ready_->flat_roots) {
        return;
    }
    for (auto& var : ready_flat_root_vars_) {
        var = module_.AddLocalVariable(Ptr(fn, u64_type), fn);
        module_.Name(var, "ready_flat_root");
    }
    const auto vec_ptr = Ptr(fn, Vec(u32_type, 4));
    const u32 vsharp_limit = ready_->nested_srt ? Shader::AbiV2::ReadyFlatTotalVSharpSlots
                                                : Shader::AbiV2::ReadyFlatVSharpSlots;
    for (u32 i = 0; i < vsharp_limit; ++i) {
        ready_flat_vsharp_vars_[i] = module_.AddLocalVariable(vec_ptr, fn);
        module_.Name(ready_flat_vsharp_vars_[i], "ready_flat_vsharp");
    }
    if (ready_->nested_srt) {
        for (auto& var : ready_flat_nested_vars_) {
            var = module_.AddLocalVariable(Ptr(fn, u64_type), fn);
            module_.Name(var, "ready_flat_nested");
        }
    }
    for (auto& var : ready_flat_word_vars_) {
        var = module_.AddLocalVariable(Ptr(fn, u32_type), fn);
        module_.Name(var, "ready_flat_word");
    }
    for (auto& var : ready_flat_buf_word_vars_) {
        var = module_.AddLocalVariable(Ptr(fn, u32_type), fn);
        module_.Name(var, "ready_flat_buf_word");
    }
    ready_flat_word_var_ = module_.AddLocalVariable(Ptr(fn, u32_type), fn);
    module_.Name(ready_flat_word_var_, "ready_flat_scalar");
}

void Ps4SpirvContext::EmitReadyFlatPrologue() {
    if (ready_ == nullptr || (!ready_->flat_roots && !IsAuxReadyStage())) {
        return;
    }
    const auto u32_type = T(Basic::U32);
    const auto u64_type = T(Basic::U64);
    const auto b1 = T(Basic::Bool);
    const int aux_slot = ReadyAuxSlot();
    const bool vertex = IsVertexClass(stage_);
    const u32 roots_offset =
        aux_slot >= 0
            ? Shader::AbiV2::ReadyAuxRootsOffset(u32(aux_slot), ready_->gpu_flat_prep)
            : (vertex ? 0u : Shader::AbiV2::ReadyFlatRootsPerStage * u32(sizeof(u64)));
    const u32 vsharp_offset =
        aux_slot >= 0
            ? Shader::AbiV2::ReadyAuxVsharpOffset(u32(aux_slot), ready_->gpu_flat_prep)
            : ((vertex ? 0u : Shader::AbiV2::ReadyFlatRootsPerStage * u32(sizeof(u64))) +
               2u * Shader::AbiV2::ReadyFlatRootsPerStage * u32(sizeof(u64)));
    // Only the roots and V# slots this module can read are fetched: the prologue runs per
    // invocation, and an unused slot would cost a load for nothing.
    std::array<bool, 15> roots{};
    std::array<bool, 16> buffers{};
    bool need_img_idx = false;
    bool need_smp_idx = false;
    bool need_img_ext_idx = false;
    bool need_smp_ext_idx = false;
    if (ready_->tsharp_index && ready_->index_prologue && ready_->allow_images &&
        (aux_slot >= 0 || ready_->gpu_flat_prep)) {
        const bool ps_ext = ReadyPsExtIndicesActive();
        u32 img_count = 0;
        u32 smp_count = 0;
        for (const Plan::Resource& res : plan_.resources) {
            if (res.kind == Plan::ResourceKind::Image) {
                if (img_count < Shader::AbiV2::ReadyIndexPerStage) {
                    need_img_idx = true;
                } else if (ps_ext && img_count < Shader::AbiV2::ReadyIndexPerStage +
                                                     Shader::AbiV2::ReadyPsExtIndexCount) {
                    need_img_ext_idx = true;
                }
                ++img_count;
            } else if (res.kind == Plan::ResourceKind::Sampler) {
                if (smp_count < Shader::AbiV2::ReadyIndexPerStage) {
                    need_smp_idx = true;
                } else if (ps_ext && smp_count < Shader::AbiV2::ReadyIndexPerStage +
                                                     Shader::AbiV2::ReadyPsExtIndexCount) {
                    need_smp_ext_idx = true;
                }
                ++smp_count;
            }
        }
    }
    ready_nested_srt_list_.clear();
    if (ready_->flat_roots) {
        const u32 block_count = program_.BlockCount();
        const u32 mem_count = program_.MemCount();
        for (u32 b = 0; b < block_count; ++b) {
            const Ir::Block block = program_.Block(b);
            for (u32 idx = 0; idx < block.inst_count; ++idx) {
                const Ir::Inst inst = program_.Inst(b, idx);
                if (!Ir::IsMemoryOp(inst.op) || inst.imm >= mem_count) {
                    continue;
                }
                const Ir::MemInfo mem = program_.Mem(inst.imm);
                const int root = ReadyRootIndex(inst, mem);
                if (root >= 0) {
                    roots[root] = true;
                } else if (ready_->nested_srt && !ready_->multistage) {
                    u32 nroot = 0, nptr_off = 0;
                    if (NestedSrtKey(program_, inst, mem, nroot, nptr_off)) {
                        const auto key = std::make_pair(nroot, nptr_off);
                        if (std::find(ready_nested_srt_list_.begin(),
                                      ready_nested_srt_list_.end(), key) ==
                                ready_nested_srt_list_.end() &&
                            ready_nested_srt_list_.size() <
                                Shader::AbiV2::ReadyFlatNestedSrtSlots) {
                            ready_nested_srt_list_.push_back(key);
                        }
                    }
                }
                if (mem.resource_arg != Ir::NoArg && inst.imm < plan_.node_slots.size()) {
                    const u32 slot = plan_.node_slots[inst.imm];
                    if (ready_->multistage &&
                        IsLoweredStageBufferResource(program_, plan_, stage_, slot)) {
                        continue;
                    }
                    const int ordinal = ReadyBufferOrdinal(slot);
                    if (ordinal >= 0) {
                        buffers[ordinal] = true;
                    }
                }
            }
        }
    }
    const auto uniform_value = [&](Sirit::Id value, Sirit::Id type) {
        const Sirit::Id typed = NoteType(value, type);
        return ready_->uniform_flat ? ReadyBroadcast(typed) : typed;
    };
    Sirit::Id prologue_row{};
    if (ready_->gpu_flat_prep) {
        // The compute-prepared row: the flat block is the row's first 512/1664 bytes, so every
        // existing flat reader keeps its offsets.
        const auto row = uniform_value(ReadyRowBdaInline(), u64_type);
        module_.OpStore(ready_row_bda_var_, row);
        module_.OpStore(ready_flat_bda_var_, row);
        prologue_row = row;
    } else {
        const auto row = uniform_value(
            ReadyPointer(ReadyPushWord(Shader::AbiV2::ReadyFirstFlatMember),
                         ReadyPushWord(Shader::AbiV2::ReadyFirstFlatMember + 1u)),
            u64_type);
        module_.OpStore(ready_flat_bda_var_, row);
        prologue_row = row;
    }
    if (ready_->slim_6mrt && ready_zero_bda_var_.value != 0) {
        module_.OpStore(ready_zero_bda_var_,
                        ReadyPointer(ReadyPushWord(8), ReadyPushWord(9)));
    }
    if (ready_->tsharp_index && ready_->index_prologue && ready_index_epoch_ok_var_.value != 0 &&
        ready_control_var_.value != 0) {
        // BB_V2_READY_INDEX_PROLOGUE: one SSBO read and one epoch_ok comparison for every image
        // the program samples, instead of one per sample inside each picker.
        auto ctrl_epoch = module_.OpLoad(
            u32_type,
            module_.OpAccessChain(Ptr(spv::StorageClass::StorageBuffer, u32_type),
                                  ready_control_var_, ConstU32(0), ConstU32(5)));
        ctrl_epoch = NoteType(ctrl_epoch, u32_type);
        if (ready_->uniform_flat) {
            ctrl_epoch = ReadyBroadcast(ctrl_epoch);
        }
        module_.OpStore(ready_index_epoch_ok_var_,
                        module_.OpIEqual(b1, ctrl_epoch, ReadyPushWord(10)));
        if (need_img_idx || need_smp_idx || need_img_ext_idx || need_smp_ext_idx) {
            const std::vector<Sirit::Id> no_idx(4, ConstU32(0xFFFFFFFFu));
            const auto no_idx_vec = module_.ConstantComposite(Vec(u32_type, 4), no_idx);
            if (need_img_idx && ready_index_image_vec_var_.value != 0) {
                module_.OpStore(ready_index_image_vec_var_, no_idx_vec);
            }
            if (need_smp_idx && ready_index_sampler_vec_var_.value != 0) {
                module_.OpStore(ready_index_sampler_vec_var_, no_idx_vec);
            }
            if (need_img_ext_idx && ready_index_image_ext_vec_var_.value != 0) {
                module_.OpStore(ready_index_image_ext_vec_var_, no_idx_vec);
            }
            if (need_smp_ext_idx && ready_index_sampler_ext_vec_var_.value != 0) {
                module_.OpStore(ready_index_sampler_ext_vec_var_, no_idx_vec);
            }
        }
    }
    if (aux_slot >= 0) {
        for (u32 i = 0; i < ready_aux_ud_vars_.size(); ++i) {
            module_.OpStore(ready_aux_ud_vars_[i], ConstU32(0));
        }
    }
    if (ready_->flat_roots) {
        const std::vector<Sirit::Id> zeros(4, ConstU32(0));
        const auto zero_vec = module_.ConstantComposite(Vec(u32_type, 4), zeros);
        for (u32 root = 0; root < roots.size(); ++root) {
            if (roots[root]) {
                module_.OpStore(ready_flat_root_vars_[root], ConstU64(0));
            }
        }
        for (u32 ordinal = 0; ordinal < buffers.size(); ++ordinal) {
            if (buffers[ordinal] && ready_flat_vsharp_vars_[ordinal].value != 0) {
                module_.OpStore(ready_flat_vsharp_vars_[ordinal], zero_vec);
            }
        }
        if (ready_->nested_srt) {
            for (size_t i = 0; i < ready_nested_srt_list_.size(); ++i) {
                module_.OpStore(ready_flat_nested_vars_[i], ConstU64(0));
            }
        }
    }
    const auto load = module_.OpLabel();
    const auto merge = module_.OpLabel();
    const auto row_val = ready_->slim_6mrt
                             ? prologue_row
                             : uniform_value(module_.OpLoad(u64_type, ready_flat_bda_var_), u64_type);
    const auto flat = module_.OpINotEqual(b1, row_val, ConstU64(0));
    module_.OpSelectionMerge(merge, spv::SelectionControlMask::MaskNone);
    module_.OpBranchConditional(flat, load, merge);
    module_.AddLabel(load);
    const auto row = ready_->slim_6mrt
                         ? prologue_row
                         : uniform_value(module_.OpLoad(u64_type, ready_flat_bda_var_), u64_type);
    if (aux_slot >= 0) {
        for (u32 chunk = 0; chunk < 4u; ++chunk) {
            const u32 byte_off =
                Shader::AbiV2::ReadyAuxUdOffset(u32(aux_slot), chunk * 4u, ready_->gpu_flat_prep);
            const auto vec = ReadyBdaLoad(
                Vec(u32_type, 4), module_.OpIAdd(u64_type, row, ConstU64(byte_off)), 16u);
            for (u32 c = 0; c < 4u; ++c) {
                module_.OpStore(ready_aux_ud_vars_[chunk * 4u + c],
                                module_.OpCompositeExtract(u32_type, vec, c));
            }
        }
    }
    if (ready_->flat_roots) {
        for (u32 root = 0; root < roots.size(); ++root) {
            if (!roots[root]) {
                continue;
            }
            const auto ptr = module_.OpIAdd(u64_type, row, ConstU64(roots_offset + u64(root) * 8u));
            module_.OpStore(
                ready_flat_root_vars_[root],
                uniform_value(ReadyBdaLoad(u64_type, ptr, 8u), u64_type));
        }
        const u32 ext_offset =
            ready_->gpu_flat_prep
                ? Shader::AbiV2::ReadyGpuRowExtOffset(ready_->multistage)
                : (Shader::AbiV2::ReadyFlatPullAttrRowOffsetSingle +
                   Shader::AbiV2::ReadyFlatPullAttrCount *
                       u32(sizeof(Shader::AbiV2::ReadyFlatPullAttr)));
        for (u32 ordinal = 0; ordinal < buffers.size(); ++ordinal) {
            if (!buffers[ordinal] || ready_flat_vsharp_vars_[ordinal].value == 0) {
                continue;
            }
            const u32 slot_off =
                ordinal < Shader::AbiV2::ReadyFlatVSharpSlots
                    ? (vsharp_offset + ordinal * 16u)
                    : (ext_offset +
                       (vertex ? u32(offsetof(Shader::AbiV2::ReadyFlatExtArgs, vs_vsharp_ext))
                               : u32(offsetof(Shader::AbiV2::ReadyFlatExtArgs, ps_vsharp_ext))) +
                       (ordinal - Shader::AbiV2::ReadyFlatVSharpSlots) * 16u);
            const auto ptr = module_.OpIAdd(u64_type, row, ConstU64(slot_off));
            module_.OpStore(
                ready_flat_vsharp_vars_[ordinal],
                uniform_value(ReadyBdaLoad(Vec(u32_type, 4), ptr, 16u), Vec(u32_type, 4)));
        }
        if (ready_->nested_srt) {
            const u32 nested_base =
                ext_offset +
                (vertex ? u32(offsetof(Shader::AbiV2::ReadyFlatExtArgs, vs_nested_bda))
                        : u32(offsetof(Shader::AbiV2::ReadyFlatExtArgs, ps_nested_bda)));
            for (size_t i = 0; i < ready_nested_srt_list_.size(); ++i) {
                const auto ptr =
                    module_.OpIAdd(u64_type, row, ConstU64(nested_base + u64(i) * 8u));
                module_.OpStore(
                    ready_flat_nested_vars_[i],
                    uniform_value(ReadyBdaLoad(u64_type, ptr, 8u), u64_type));
            }
        }
    }
    if (need_img_idx && ready_index_image_vec_var_.value != 0) {
        const u32 img_off = aux_slot >= 0
                                ? Shader::AbiV2::ReadyAuxImageIndexOffset(u32(aux_slot), 0,
                                                                           ready_->gpu_flat_prep)
                                : (Shader::AbiV2::ReadyGpuRowImageIndexOffset(ready_->multistage) +
                                   (vertex ? 16u : 0u));
        const auto img_ptr = module_.OpIAdd(u64_type, row, ConstU64(img_off));
        module_.OpStore(
            ready_index_image_vec_var_,
            uniform_value(ReadyBdaLoad(Vec(u32_type, 4), img_ptr, 16u, true), Vec(u32_type, 4)));
    }
    if (need_smp_idx && ready_index_sampler_vec_var_.value != 0) {
        const u32 smp_off =
            aux_slot >= 0
                ? Shader::AbiV2::ReadyAuxSamplerIndexOffset(u32(aux_slot), 0,
                                                             ready_->gpu_flat_prep)
                : (Shader::AbiV2::ReadyGpuRowSamplerIndexOffset(ready_->multistage) +
                   (vertex ? 16u : 0u));
        const auto smp_ptr = module_.OpIAdd(u64_type, row, ConstU64(smp_off));
        module_.OpStore(
            ready_index_sampler_vec_var_,
            uniform_value(ReadyBdaLoad(Vec(u32_type, 4), smp_ptr, 16u, true), Vec(u32_type, 4)));
    }
    if (need_img_ext_idx && ready_index_image_ext_vec_var_.value != 0) {
        const u32 img_ext_off =
            Shader::AbiV2::ReadyGpuRowPsImageIndexExtOffset(ready_->multistage);
        const auto img_ext_ptr = module_.OpIAdd(u64_type, row, ConstU64(img_ext_off));
        module_.OpStore(
            ready_index_image_ext_vec_var_,
            uniform_value(ReadyBdaLoad(Vec(u32_type, 4), img_ext_ptr, 16u, true),
                          Vec(u32_type, 4)));
    }
    if (need_smp_ext_idx && ready_index_sampler_ext_vec_var_.value != 0) {
        const u32 smp_ext_off =
            Shader::AbiV2::ReadyGpuRowPsSamplerIndexExtOffset(ready_->multistage);
        const auto smp_ext_ptr = module_.OpIAdd(u64_type, row, ConstU64(smp_ext_off));
        module_.OpStore(
            ready_index_sampler_ext_vec_var_,
            uniform_value(ReadyBdaLoad(Vec(u32_type, 4), smp_ext_ptr, 16u, true),
                          Vec(u32_type, 4)));
    }
    module_.OpBranch(merge);
    AddLabel(merge);
    // The entry block's code continues in the merge: a phi of the first IR block names it as
    // the predecessor instead of the label the selection split (spirv_control.cpp, EmitPhi).
    SetEntryLabel(merge);
}

bool Ps4SpirvContext::ReadySlimBoundsActive() const noexcept {
    return ready_ != nullptr && ready_->slim_6mrt && ready_->flat_only && !ready_->verify &&
           !bb_env_off("BB_V2_READY_SLIM_BOUNDS");
}

void Ps4SpirvContext::EnsureReadyFlatCacheEpoch() {
    if (ready_flat_cache_epoch_ != LabelEpoch()) {
        ready_flat_bda_cache_.clear();
        ready_buf_size_cache_.clear();
        ready_eff_size_cache_.clear();
        ready_flat_ptr_cache_.clear();
        ready_flat_cache_epoch_ = LabelEpoch();
    }
}

Sirit::Id Ps4SpirvContext::ReadyFlatBufferBda(u32 ordinal, Sirit::Id d0, Sirit::Id d1,
                                      Sirit::Id* max_bytes_out, Sirit::Id* nonzero_out,
                                      Sirit::Id* flat_lo_out, Sirit::Id* flat_ready_out) {
    if (max_bytes_out != nullptr) {
        *max_bytes_out = ConstU32(0);
    }
    if (nonzero_out != nullptr) {
        *nonzero_out = Sirit::Id{};
    }
    if (flat_lo_out != nullptr) {
        *flat_lo_out = ConstU32(0);
    }
    if (flat_ready_out != nullptr) {
        *flat_ready_out = ConstBool(false);
    }
    if (ready_ == nullptr || !ready_->flat_roots ||
        ordinal >= ready_flat_vsharp_vars_.size() ||
        ready_flat_vsharp_vars_[ordinal].value == 0) {
        return ConstU64(0);
    }
    const bool want_slim_ready =
        (flat_ready_out != nullptr || flat_lo_out != nullptr) && ReadySlimBoundsActive();
    if (ready_->flat_cache) {
        EnsureReadyFlatCacheEpoch();
        for (auto& entry : ready_flat_bda_cache_) {
            if (entry.ordinal == ordinal && entry.d0 == d0.value && entry.d1 == d1.value) {
                if (max_bytes_out != nullptr) {
                    *max_bytes_out = entry.flat_max;
                }
                if (nonzero_out != nullptr) {
                    *nonzero_out = entry.flat_nonzero;
                }
                if (flat_lo_out != nullptr) {
                    *flat_lo_out = entry.flat_lo;
                }
                if (flat_ready_out != nullptr) {
                    if (entry.flat_ready.value == 0 && entry.flat_lo.value != 0) {
                        const auto u32_type = T(Basic::U32);
                        const auto b1 = T(Basic::Bool);
                        const auto lo_aligned = module_.OpIEqual(
                            b1, module_.OpBitwiseAnd(u32_type, entry.flat_lo, ConstU32(3u)),
                            ConstU32(0u));
                        entry.flat_ready = module_.OpLogicalAnd(b1, entry.flat_nonzero, lo_aligned);
                    }
                    *flat_ready_out = entry.flat_ready;
                }
                return entry.flat;
            }
        }
    }
    const auto u32_type = T(Basic::U32);
    const auto b1 = T(Basic::Bool);
    const auto slot = module_.OpLoad(Vec(u32_type, 4), ready_flat_vsharp_vars_[ordinal]);
    const auto word = [&](u32 index) {
        return module_.OpCompositeExtract(u32_type, slot, index);
    };
    const auto lo = word(0);
    const auto tag = word(3);
    const auto resolved_dwords = module_.OpShiftRightLogical(u32_type, tag, ConstU32(8));
    const auto flat_max = module_.OpShiftLeftLogical(u32_type, resolved_dwords, ConstU32(2));
    if (max_bytes_out != nullptr) {
        *max_bytes_out = flat_max;
    }
    const auto filled = module_.OpINotEqual(b1, resolved_dwords, ConstU32(0));
    const auto base_match = module_.OpIEqual(b1, word(2), d0);
    const auto high_match = module_.OpIEqual(
        b1, module_.OpBitwiseAnd(u32_type, d1, ConstU32(0xFFu)),
        module_.OpBitwiseAnd(u32_type, tag, ConstU32(0xFFu)));
    const auto cond =
        module_.OpLogicalAnd(b1, filled, module_.OpLogicalAnd(b1, base_match, high_match));
    const auto flat =
        module_.OpSelect(T(Basic::U64), cond, ReadyPointer(lo, word(1)), ConstU64(0));
    Sirit::Id flat_nonzero{};
    Sirit::Id flat_ready{};
    if (ready_->flat_cache || want_slim_ready) {
        flat_nonzero = ready_->slim_6mrt ? cond : module_.OpINotEqual(b1, flat, ConstU64(0));
        if (nonzero_out != nullptr) {
            *nonzero_out = flat_nonzero;
        }
        if (flat_lo_out != nullptr) {
            *flat_lo_out = lo;
        }
        if (want_slim_ready && flat_ready_out != nullptr) {
            const auto lo_aligned = module_.OpIEqual(
                b1, module_.OpBitwiseAnd(u32_type, lo, ConstU32(3u)), ConstU32(0u));
            flat_ready = module_.OpLogicalAnd(b1, flat_nonzero, lo_aligned);
            *flat_ready_out = flat_ready;
        }
        if (ready_->flat_cache) {
            ready_flat_bda_cache_.push_back(ReadyFlatBdaCacheEntry{
                ordinal, d0.value, d1.value, flat, flat_max, flat_nonzero, lo, flat_ready});
        }
    }
    return flat;
}

Sirit::Id Ps4SpirvContext::ReadyBufferSize(Sirit::Id d1, Sirit::Id records) {
    if (ready_ != nullptr && ready_->flat_cache) {
        EnsureReadyFlatCacheEpoch();
        for (const auto& entry : ready_buf_size_cache_) {
            if (entry.d1 == d1.value && entry.records == records.value) {
                return entry.size;
            }
        }
    }
    const auto u32_type = T(Basic::U32);
    const auto b1 = T(Basic::Bool);
    const auto stride = module_.OpBitFieldUExtract(u32_type, d1, ConstU32(16), ConstU32(14));
    const auto size = module_.OpSelect(
        u32_type, module_.OpIEqual(b1, stride, ConstU32(0)), records,
        module_.OpIMul(u32_type, records, stride));
    if (ready_ != nullptr && ready_->flat_cache) {
        ready_buf_size_cache_.push_back(ReadyBufSizeCacheEntry{d1.value, records.value, size});
    }
    return size;
}

Sirit::Id Ps4SpirvContext::ReadyEffectiveSize32(Sirit::Id size, Sirit::Id flat_max) {
    if (ready_ != nullptr && ready_->flat_cache) {
        EnsureReadyFlatCacheEpoch();
        for (const auto& entry : ready_eff_size_cache_) {
            if (entry.size == size.value && entry.flat_max == flat_max.value &&
                entry.eff_size32.value != 0) {
                return entry.eff_size32;
            }
        }
    }
    const auto u32_type = T(Basic::U32);
    const auto b1 = T(Basic::Bool);
    const auto eff = module_.OpSelect(
        u32_type, module_.OpULessThan(b1, size, flat_max), size, flat_max);
    if (ready_ != nullptr && ready_->flat_cache) {
        bool updated = false;
        for (auto& entry : ready_eff_size_cache_) {
            if (entry.size == size.value && entry.flat_max == flat_max.value) {
                entry.eff_size32 = eff;
                updated = true;
                break;
            }
        }
        if (!updated) {
            ready_eff_size_cache_.push_back(
                ReadyEffSizeCacheEntry{size.value, flat_max.value, eff, Sirit::Id{}});
        }
    }
    return eff;
}

Sirit::Id Ps4SpirvContext::ReadyEffectiveSize64(Sirit::Id size, Sirit::Id flat_max) {
    if (ready_ != nullptr && ready_->flat_cache) {
        EnsureReadyFlatCacheEpoch();
        for (auto& entry : ready_eff_size_cache_) {
            if (entry.size == size.value && entry.flat_max == flat_max.value) {
                if (entry.eff_size64.value != 0) {
                    return entry.eff_size64;
                }
                if (entry.eff_size32.value != 0) {
                    entry.eff_size64 = module_.OpUConvert(T(Basic::U64), entry.eff_size32);
                    return entry.eff_size64;
                }
            }
        }
    }
    const auto u32_type = T(Basic::U32);
    const auto u64_type = T(Basic::U64);
    const auto b1 = T(Basic::Bool);
    const auto eff = module_.OpSelect(
        u32_type, module_.OpULessThan(b1, size, flat_max), size, flat_max);
    const auto eff64 = module_.OpUConvert(u64_type, eff);
    if (ready_ != nullptr && ready_->flat_cache) {
        ready_eff_size_cache_.push_back(
            ReadyEffSizeCacheEntry{size.value, flat_max.value, eff, eff64});
    }
    return eff64;
}

Sirit::Id Ps4SpirvContext::ReadyFlatBoundsAndOk(Sirit::Id eff, Sirit::Id offset, u32 bytes,
                                                Sirit::Id flat_nonzero, Sirit::Id flat_lo,
                                                Sirit::Id flat_ready) {
    const auto u32_type = T(Basic::U32);
    const auto b1 = T(Basic::Bool);
    u32 c_off = 0;
    if (WordConstant(offset, c_off)) {
        const u64 end = u64(c_off) + u64(bytes);
        if (end > 0xFFFFFFFFull) {
            return ConstBool(false);
        }
        const auto bounds_ok = module_.OpUGreaterThanEqual(b1, eff, ConstU32(u32(end)));
        if ((c_off & 3u) == 0u) {
            return module_.OpLogicalAnd(b1, flat_ready, bounds_ok);
        }
        const auto aligned = module_.OpIEqual(
            b1,
            module_.OpBitwiseAnd(u32_type, module_.OpIAdd(u32_type, flat_lo, ConstU32(c_off)),
                                 ConstU32(3u)),
            ConstU32(0u));
        return module_.OpLogicalAnd(b1, flat_nonzero,
                                    module_.OpLogicalAnd(b1, bounds_ok, aligned));
    }
    const auto bounds_ok = module_.OpLogicalAnd(
        b1, module_.OpUGreaterThanEqual(b1, eff, ConstU32(bytes)),
        module_.OpULessThanEqual(b1, offset, module_.OpISub(u32_type, eff, ConstU32(bytes))));
    const auto aligned = module_.OpIEqual(
        b1,
        module_.OpBitwiseAnd(u32_type, module_.OpIAdd(u32_type, flat_lo, offset), ConstU32(3u)),
        ConstU32(0u));
    return module_.OpLogicalAnd(b1, flat_nonzero, module_.OpLogicalAnd(b1, bounds_ok, aligned));
}

Sirit::Id Ps4SpirvContext::ReadyFlatOffsetAddr(Sirit::Id flat, Sirit::Id offset) {
    const auto u64_type = T(Basic::U64);
    u32 c_off = 0;
    if (WordConstant(offset, c_off)) {
        return c_off == 0u ? flat : module_.OpIAdd(u64_type, flat, ConstU64(c_off));
    }
    return module_.OpIAdd(u64_type, flat, module_.OpUConvert(u64_type, offset));
}

void Ps4SpirvContext::ReadyFlatPtrLookup(Sirit::Id bda_var, Sirit::Id& root_bda_out,
                                         Sirit::Id& valid_out) {
    const auto u64_type = T(Basic::U64);
    const auto b1 = T(Basic::Bool);
    if (ready_ != nullptr && ready_->flat_cache && ReadySlimBoundsActive()) {
        EnsureReadyFlatCacheEpoch();
        for (const auto& entry : ready_flat_ptr_cache_) {
            if (entry.bda_var == bda_var.value) {
                root_bda_out = entry.root_bda;
                valid_out = entry.valid;
                return;
            }
        }
    }
    root_bda_out = module_.OpLoad(u64_type, bda_var);
    const auto aligned = module_.OpIEqual(
        b1, module_.OpBitwiseAnd(u64_type, root_bda_out, ConstU64(3)), ConstU64(0));
    valid_out = module_.OpLogicalAnd(
        b1, module_.OpINotEqual(b1, root_bda_out, ConstU64(0)), aligned);
    if (ready_ != nullptr && ready_->flat_cache && ReadySlimBoundsActive()) {
        ready_flat_ptr_cache_.push_back(
            ReadyFlatPtrCacheEntry{bda_var.value, root_bda_out, valid_out});
    }
}

void Ps4SpirvContext::ReadyFlatMismatch(Sirit::Id cond) {
    if (ready_ == nullptr || !ready_->verify || ready_control_var_.value == 0 ||
        cond.value == 0) {
        return;
    }
    const auto u32_type = T(Basic::U32);
    const auto then_label = module_.OpLabel();
    const auto merge = module_.OpLabel();
    module_.OpSelectionMerge(merge, spv::SelectionControlMask::MaskNone);
    module_.OpBranchConditional(cond, then_label, merge);
    module_.AddLabel(then_label);
    const auto ptr =
        module_.OpAccessChain(Ptr(spv::StorageClass::StorageBuffer, u32_type),
                              ready_control_var_, ConstU32(0), ConstU32(15));
    module_.OpAtomicIAdd(u32_type, ptr, ConstU32(u32(spv::Scope::Device)),
                         ConstU32(u32(spv::MemorySemanticsMask::MaskNone)), ConstU32(1));
    module_.OpBranch(merge);
    AddLabel(merge);
    SetBlockExitLabel(CurrentBlock(), merge);
}

std::array<Sirit::Id, 8> Ps4SpirvContext::ReadyRootWords(u32 root, u32 byte_offset, u32 words,
                                                 Sirit::Id address, bool uniform) {
    if (ready_ == nullptr || !ready_->flat_roots || root >= ready_flat_root_vars_.size() ||
        ready_flat_root_vars_[root].value == 0 || words == 0) {
        return ReadyReadWide(address, words, uniform, /*aligned4=*/true);
    }
    return ReadyFlatPtrWords(ready_flat_root_vars_[root], byte_offset, words, address, uniform);
}

std::array<Sirit::Id, 8> Ps4SpirvContext::ReadyNestedWords(u32 slot, u32 byte_offset, u32 words,
                                                   Sirit::Id address, bool uniform) {
    if (ready_ == nullptr || !ready_->flat_roots || !ready_->nested_srt ||
        slot >= ready_flat_nested_vars_.size() || ready_flat_nested_vars_[slot].value == 0 ||
        words == 0) {
        return ReadyReadWide(address, words, uniform, /*aligned4=*/true);
    }
    return ReadyFlatPtrWords(ready_flat_nested_vars_[slot], byte_offset, words, address, uniform);
}

std::array<Sirit::Id, 8> Ps4SpirvContext::ReadyFlatPtrWords(Sirit::Id bda_var, u32 byte_offset, u32 words,
                                                    Sirit::Id address, bool uniform) {
    std::array<Sirit::Id, 8> out{};
    const auto u32_type = T(Basic::U32);
    const auto u64_type = T(Basic::U64);
    const auto b1 = T(Basic::Bool);
    const auto& vars = ready_flat_word_vars_;
    // A resolved root is 4-byte aligned; the admission's extent bounds every run the fast arm
    // reads, so no read can leave the CPU-resolved span.
    Sirit::Id root_bda{};
    Sirit::Id flat{};
    ReadyFlatPtrLookup(bda_var, root_bda, flat);
    const auto zero = ready_->flat_only ? ReadyZeroBda() : Sirit::Id{};
    const auto load_flat = [&](Sirit::Id base, Sirit::Id valid) {
        const auto base_off = byte_offset == 0u && ReadySlimBoundsActive()
                                  ? base
                                  : module_.OpIAdd(u64_type, base, ConstU64(byte_offset));
        const auto safe_base = (ready_->flat_cache && valid.value != 0)
                                   ? module_.OpSelect(u64_type, valid, base_off, zero)
                                   : Sirit::Id{};
        for (u32 chunk = 0; chunk * 4 < words; ++chunk) {
            const u32 first = chunk * 4;
            const u32 remain = words - first;
            auto chunk_address = Sirit::Id{};
            if (safe_base.value != 0) {
                chunk_address =
                    chunk == 0 ? safe_base
                               : module_.OpIAdd(u64_type, safe_base, ConstU64(chunk * 16u));
            } else {
                chunk_address =
                    module_.OpIAdd(u64_type, base, ConstU64(byte_offset + chunk * 16u));
                if (valid.value != 0) {
                    chunk_address = module_.OpSelect(u64_type, valid, chunk_address, zero);
                }
            }
            const auto store = [&](Sirit::Id value, u32 index) {
                module_.OpStore(vars[index], uniform ? ReadyUniform(value) : value);
            };
            if (remain >= 4) {
                const auto vec4 = Vec(u32_type, 4);
                const auto vec = ReadyBdaLoad(vec4, chunk_address, 4u);
                for (u32 k = 0; k < 4; ++k) {
                    store(module_.OpCompositeExtract(u32_type, vec, k), first + k);
                }
            } else if (remain == 2) {
                const auto vec2 = Vec(u32_type, 2);
                const auto vec = ReadyBdaLoad(vec2, chunk_address, 4u);
                for (u32 k = 0; k < 2; ++k) {
                    store(module_.OpCompositeExtract(u32_type, vec, k), first + k);
                }
            } else if (remain == 3) {
                const auto vec2 = Vec(u32_type, 2);
                const auto vec = ReadyBdaLoad(vec2, chunk_address, 4u);
                store(module_.OpCompositeExtract(u32_type, vec, 0), first);
                store(module_.OpCompositeExtract(u32_type, vec, 1), first + 1);
                const auto last = ReadyBdaLoad(
                    u32_type, module_.OpIAdd(u64_type, chunk_address, ConstU64(8)), 4u);
                store(last, first + 2);
            } else {
                const auto value = ReadyBdaLoad(u32_type, chunk_address, 4u);
                store(value, first);
            }
        }
    };
    Sirit::Id merge{};
    if (ready_->flat_only) {
        load_flat(root_bda, flat);
    } else if (ready_->verify) {
        const auto slow = ReadyReadWide(address, words, uniform, /*aligned4=*/true);
        for (u32 i = 0; i < words; ++i) {
            module_.OpStore(vars[i], slow[i]);
        }
        const auto fast = module_.OpLabel();
        merge = module_.OpLabel();
        module_.OpSelectionMerge(merge, spv::SelectionControlMask::MaskNone);
        module_.OpBranchConditional(flat, fast, merge);
        module_.AddLabel(fast);
        load_flat(root_bda, {});
        Sirit::Id mismatch{};
        for (u32 i = 0; i < words; ++i) {
            const auto differs =
                module_.OpINotEqual(b1, module_.OpLoad(u32_type, vars[i]), slow[i]);
            mismatch = i == 0 ? differs : module_.OpLogicalOr(b1, mismatch, differs);
        }
        ReadyFlatMismatch(mismatch);
        module_.OpBranch(merge);
        AddLabel(merge);
    } else {
        const auto fast = module_.OpLabel();
        const auto slow = module_.OpLabel();
        merge = module_.OpLabel();
        module_.OpSelectionMerge(merge, spv::SelectionControlMask::MaskNone);
        module_.OpBranchConditional(flat, fast, slow);
        module_.AddLabel(fast);
        load_flat(root_bda, {});
        module_.OpBranch(merge);
        module_.AddLabel(slow);
        if (ready_->cost == 0 && !bb_env_off("BB_V2_READY_SLOW_OUTLINE")) {
            const auto base_addr =
                module_.OpBitwiseAnd(u64_type, uniform ? ReadyUniform(address) : address,
                                     ConstU64(~u64{3}));
            for (u32 i = 0; i < words; ++i) {
                const auto word_addr =
                    i == 0 ? base_addr
                           : module_.OpIAdd(u64_type, base_addr, ConstU64(u64(i) * 4u));
                auto word = module_.OpFunctionCall(u32_type, ready_read_fn_, word_addr);
                if (uniform) {
                    word = ReadyUniform(word);
                }
                module_.OpStore(vars[i], word);
            }
        } else {
            const auto wide = ReadyReadWide(address, words, uniform, /*aligned4=*/true);
            for (u32 i = 0; i < words; ++i) {
                module_.OpStore(vars[i], wide[i]);
            }
        }
        module_.OpBranch(merge);
        AddLabel(merge);
    }
    if (merge.value != 0) {
        SetBlockExitLabel(CurrentBlock(), merge);
    }
    for (u32 i = 0; i < words; ++i) {
        out[i] = NoteType(module_.OpLoad(u32_type, vars[i]), u32_type);
    }
    return out;
}

std::array<Sirit::Id, 16> Ps4SpirvContext::ReadyFlatBufferWords(const Ir::Inst& inst,
                                                        const Ir::MemInfo& mem,
                                                        Sirit::Id byte_offset, u32 words,
                                                        bool uniform) {
    std::array<Sirit::Id, 16> out{};
    const auto args = program_.Args(inst);
    if (ready_ == nullptr || !ready_->flat_roots || words < 2 || words > 16 ||
        mem.resource_arg == Ir::NoArg || mem.resource_arg + 4u > args.size() ||
        inst.imm >= plan_.node_slots.size() || ready_flat_buf_word_vars_[0].value == 0) {
        return out;
    }
    const int ordinal = ReadyBufferOrdinal(plan_.node_slots[inst.imm]);
    if (ordinal < 0) {
        return out;
    }
    const auto u32_type = T(Basic::U32);
    const auto u64_type = T(Basic::U64);
    const auto b1 = T(Basic::Bool);
    const auto& vars = ready_flat_buf_word_vars_;
    // The sharp's own range, as the per-word reader computes it: records * stride (the 32-bit
    // multiplication of Gcn::Buffer::GetSize) or records alone for a zero stride.
    const auto d0 = AsU32(Value(args[mem.resource_arg]));
    const auto d1 = AsU32(Value(args[mem.resource_arg + 1]));
    const auto records = AsU32(Value(args[mem.resource_arg + 2]));
    const auto size = ready_->flat_cache
                          ? ReadyBufferSize(d1, records)
                          : [&] {
                                const auto stride = module_.OpBitFieldUExtract(
                                    u32_type, d1, ConstU32(16), ConstU32(14));
                                return module_.OpSelect(
                                    u32_type, module_.OpIEqual(b1, stride, ConstU32(0)), records,
                                    module_.OpIMul(u32_type, records, stride));
                            }();
    Sirit::Id flat_max{};
    Sirit::Id flat_nonzero{};
    Sirit::Id flat_lo{};
    Sirit::Id flat_ready{};
    const bool slim_flat_only = ready_->slim_6mrt && ready_->flat_only && !ready_->verify;
    const bool slim_bounds = slim_flat_only && ReadySlimBoundsActive();
    const auto flat = ReadyFlatBufferBda(
        u32(ordinal), d0, d1, &flat_max, ready_->flat_cache ? &flat_nonzero : nullptr,
        slim_bounds ? &flat_lo : nullptr, slim_bounds ? &flat_ready : nullptr);
    // One admission bounds the whole run: it must lie inside the sharp (the per-word reader's
    // own range check) and inside the span the CPU resolved (never read past the mapping), and
    // its first word must be 4-byte aligned (the page-table reader's tail semantics are
    // byte-addressed; a flat read starts at a dword).
    Sirit::Id size64{};
    Sirit::Id flat_address{};
    Sirit::Id flat_ok{};
    if (slim_bounds) {
        const auto eff = ReadyEffectiveSize32(size, flat_max);
        flat_address = ReadyFlatOffsetAddr(flat, byte_offset);
        flat_ok = ReadyFlatBoundsAndOk(eff, byte_offset, words * 4u, flat_nonzero, flat_lo,
                                       flat_ready);
    } else {
        const auto offset64 = module_.OpUConvert(u64_type, byte_offset);
        Sirit::Id bounds_ok{};
        if (slim_flat_only) {
            const u32 total_bytes = words * 4u;
            const auto eff = module_.OpSelect(
                u32_type, module_.OpULessThan(b1, size, flat_max), size, flat_max);
            bounds_ok = module_.OpLogicalAnd(
                b1, module_.OpUGreaterThanEqual(b1, eff, ConstU32(total_bytes)),
                module_.OpULessThanEqual(b1, byte_offset,
                                         module_.OpISub(u32_type, eff, ConstU32(total_bytes))));
        } else if (ready_->flat_cache) {
            const auto end_bytes =
                module_.OpIAdd(u64_type, offset64, ConstU64(u64(words) * 4u));
            if (!ready_->flat_only) {
                size64 = module_.OpUConvert(u64_type, size);
            }
            bounds_ok =
                module_.OpULessThanEqual(b1, end_bytes, ReadyEffectiveSize64(size, flat_max));
        } else {
            const auto end_bytes =
                module_.OpIAdd(u64_type, offset64, ConstU64(u64(words) * 4u));
            size64 = module_.OpUConvert(u64_type, size);
            const auto in_range = module_.OpULessThanEqual(b1, end_bytes, size64);
            const auto within_resolved =
                module_.OpULessThanEqual(b1, end_bytes, module_.OpUConvert(u64_type, flat_max));
            bounds_ok = module_.OpLogicalAnd(b1, in_range, within_resolved);
        }
        flat_address = module_.OpIAdd(u64_type, flat, offset64);
        const auto aligned = module_.OpIEqual(
            b1, module_.OpBitwiseAnd(u64_type, flat_address, ConstU64(3)), ConstU64(0));
        if (flat_nonzero.value == 0) {
            flat_nonzero = module_.OpINotEqual(b1, flat, ConstU64(0));
        }
        flat_ok = module_.OpLogicalAnd(
            b1, flat_nonzero, module_.OpLogicalAnd(b1, bounds_ok, aligned));
    }
    const auto base = (!ready_->flat_only || !ready_->flat_cache)
                          ? ReadyPointer(d0, module_.OpBitwiseAnd(u32_type, d1, ConstU32(0xFF)))
                          : Sirit::Id{};
    // The per-word answer, word for word what the caller's old loop produced: a word whose end
    // leaves the sharp reads 0, an in-range word goes through the page-table reader.
    const auto slow_word = [&](u32 index) {
        const auto word_offset32 =
            index == 0 ? byte_offset
                       : module_.OpIAdd(u32_type, byte_offset, ConstU32(index * 4u));
        const auto word_offset = module_.OpUConvert(u64_type, word_offset32);
        const auto word_end = module_.OpIAdd(u64_type, word_offset, ConstU64(4u));
        const auto word_in_range = module_.OpULessThanEqual(b1, word_end, size64);
        const auto address = module_.OpSelect(
            u64_type, word_in_range, module_.OpIAdd(u64_type, base, word_offset),
            ConstU64(0));
        if (!ready_->flat_only && !ready_->verify && uniform && ready_->cost == 0 &&
            !bb_env_off("BB_V2_READY_SLOW_OUTLINE")) {
            const auto aligned_addr =
                module_.OpBitwiseAnd(u64_type, ReadyUniform(address), ConstU64(~u64{3}));
            const auto word =
                ReadyUniform(module_.OpFunctionCall(u32_type, ready_read_fn_, aligned_addr));
            return module_.OpSelect(u32_type, word_in_range, word, ConstU32(0));
        }
        return module_.OpSelect(u32_type, word_in_range,
                                ReadyRead(address, 4, uniform, /*aligned4=*/uniform),
                                ConstU32(0));
    };
    const auto zero = ready_->flat_only ? ReadyZeroBda() : Sirit::Id{};
    const auto load_flat = [&](Sirit::Id address, Sirit::Id valid) {
        const auto safe_base = (ready_->flat_cache && valid.value != 0)
                                   ? module_.OpSelect(u64_type, valid, address, zero)
                                   : Sirit::Id{};
        for (u32 chunk = 0; chunk * 4 < words; ++chunk) {
            const u32 first = chunk * 4;
            const u32 remain = words - first;
            auto chunk_address = Sirit::Id{};
            if (safe_base.value != 0) {
                chunk_address =
                    chunk == 0 ? safe_base
                               : module_.OpIAdd(u64_type, safe_base, ConstU64(u64(chunk) * 16u));
            } else {
                chunk_address =
                    module_.OpIAdd(u64_type, address, ConstU64(u64(chunk) * 16u));
                if (valid.value != 0) {
                    chunk_address = module_.OpSelect(u64_type, valid, chunk_address, zero);
                }
            }
            const auto store = [&](Sirit::Id value, u32 index) {
                module_.OpStore(vars[index], uniform ? ReadyUniform(value) : value);
            };
            if (remain >= 4) {
                const auto vec4 = Vec(u32_type, 4);
                const auto vec = ReadyBdaLoad(vec4, chunk_address, 4u);
                for (u32 k = 0; k < 4; ++k) {
                    store(module_.OpCompositeExtract(u32_type, vec, k), first + k);
                }
            } else if (remain == 2) {
                const auto vec2 = Vec(u32_type, 2);
                const auto vec = ReadyBdaLoad(vec2, chunk_address, 4u);
                for (u32 k = 0; k < 2; ++k) {
                    store(module_.OpCompositeExtract(u32_type, vec, k), first + k);
                }
            } else if (remain == 3) {
                const auto vec2 = Vec(u32_type, 2);
                const auto vec = ReadyBdaLoad(vec2, chunk_address, 4u);
                store(module_.OpCompositeExtract(u32_type, vec, 0), first);
                store(module_.OpCompositeExtract(u32_type, vec, 1), first + 1);
                const auto last = ReadyBdaLoad(
                    u32_type, module_.OpIAdd(u64_type, chunk_address, ConstU64(8)), 4u);
                store(last, first + 2);
            } else {
                const auto value = ReadyBdaLoad(u32_type, chunk_address, 4u);
                store(value, first);
            }
        }
    };
    Sirit::Id merge{};
    if (ready_->flat_only) {
        // flat_ok already carries the sharp's range, the CPU-resolved span and 4-byte
        // alignment; a failed check reads the zero page at offset 0.
        load_flat(flat_address, flat_ok);
    } else if (ready_->verify) {
        std::array<Sirit::Id, 16> slow{};
        for (u32 i = 0; i < words; ++i) {
            slow[i] = slow_word(i);
            module_.OpStore(vars[i], slow[i]);
        }
        const auto fast = module_.OpLabel();
        merge = module_.OpLabel();
        module_.OpSelectionMerge(merge, spv::SelectionControlMask::MaskNone);
        module_.OpBranchConditional(flat_ok, fast, merge);
        module_.AddLabel(fast);
        load_flat(flat_address, {});
        Sirit::Id mismatch{};
        for (u32 i = 0; i < words; ++i) {
            const auto differs =
                module_.OpINotEqual(b1, module_.OpLoad(u32_type, vars[i]), slow[i]);
            mismatch = i == 0 ? differs : module_.OpLogicalOr(b1, mismatch, differs);
        }
        ReadyFlatMismatch(mismatch);
        module_.OpBranch(merge);
        AddLabel(merge);
    } else {
        const auto fast = module_.OpLabel();
        const auto slow = module_.OpLabel();
        merge = module_.OpLabel();
        module_.OpSelectionMerge(merge, spv::SelectionControlMask::MaskNone);
        module_.OpBranchConditional(flat_ok, fast, slow);
        module_.AddLabel(fast);
        load_flat(flat_address, {});
        module_.OpBranch(merge);
        module_.AddLabel(slow);
        for (u32 i = 0; i < words; ++i) {
            module_.OpStore(vars[i], slow_word(i));
        }
        module_.OpBranch(merge);
        AddLabel(merge);
    }
    if (merge.value != 0) {
        SetBlockExitLabel(CurrentBlock(), merge);
    }
    for (u32 i = 0; i < words; ++i) {
        out[i] = NoteType(module_.OpLoad(u32_type, vars[i]), u32_type);
    }
    return out;
}

Sirit::Id Ps4SpirvContext::ReadyRootWord(u32 root, u32 byte_offset, Sirit::Id address, bool uniform) {
    if (ready_ == nullptr || !ready_->flat_roots || root >= ready_flat_root_vars_.size() ||
        ready_flat_root_vars_[root].value == 0) {
        return ReadyRead(address, 4, uniform, /*aligned4=*/true);
    }
    return ReadyFlatPtrWord(ready_flat_root_vars_[root], byte_offset, address, uniform);
}

Sirit::Id Ps4SpirvContext::ReadyNestedWord(u32 slot, u32 byte_offset, Sirit::Id address, bool uniform) {
    if (ready_ == nullptr || !ready_->flat_roots || !ready_->nested_srt ||
        slot >= ready_flat_nested_vars_.size() || ready_flat_nested_vars_[slot].value == 0) {
        return ReadyRead(address, 4, uniform, /*aligned4=*/true);
    }
    return ReadyFlatPtrWord(ready_flat_nested_vars_[slot], byte_offset, address, uniform);
}

Sirit::Id Ps4SpirvContext::ReadyFlatPtrWord(Sirit::Id bda_var, u32 byte_offset, Sirit::Id address,
                                    bool uniform) {
    const auto u32_type = T(Basic::U32);
    const auto u64_type = T(Basic::U64);
    const auto b1 = T(Basic::Bool);
    Sirit::Id root_bda{};
    Sirit::Id flat{};
    ReadyFlatPtrLookup(bda_var, root_bda, flat);
    if (ready_->flat_only) {
        // One direct load; an unresolved or unaligned root falls back to the zero page at
        // offset 0, never to an address the CPU did not resolve.
        const auto zero = ReadyZeroBda();
        const auto target = byte_offset == 0u && ReadySlimBoundsActive()
                                ? root_bda
                                : module_.OpIAdd(u64_type, root_bda, ConstU64(byte_offset));
        const auto safe = module_.OpSelect(u64_type, flat, target, zero);
        auto value = ReadyBdaLoad(u32_type, safe, 4u);
        if (uniform) {
            value = ReadyUniform(value);
        }
        return NoteType(value, u32_type);
    }
    const auto load_flat = [&] {
        auto value = ReadyBdaLoad(
            u32_type, module_.OpIAdd(u64_type, root_bda, ConstU64(byte_offset)), 4u);
        return uniform ? ReadyUniform(value) : value;
    };
    Sirit::Id result{};
    if (ready_->verify) {
        const auto slow = ReadyRead(address, 4, uniform);
        module_.OpStore(ready_flat_word_var_, slow);
        const auto fast = module_.OpLabel();
        const auto merge = module_.OpLabel();
        module_.OpSelectionMerge(merge, spv::SelectionControlMask::MaskNone);
        module_.OpBranchConditional(flat, fast, merge);
        module_.AddLabel(fast);
        const auto value = load_flat();
        module_.OpStore(ready_flat_word_var_, value);
        ReadyFlatMismatch(module_.OpINotEqual(b1, value, slow));
        module_.OpBranch(merge);
        AddLabel(merge);
        SetBlockExitLabel(CurrentBlock(), merge);
        result = NoteType(module_.OpLoad(u32_type, ready_flat_word_var_), u32_type);
    } else {
        const auto fast = module_.OpLabel();
        const auto slow = module_.OpLabel();
        const auto merge = module_.OpLabel();
        module_.OpSelectionMerge(merge, spv::SelectionControlMask::MaskNone);
        module_.OpBranchConditional(flat, fast, slow);
        module_.AddLabel(fast);
        module_.OpStore(ready_flat_word_var_, load_flat());
        module_.OpBranch(merge);
        module_.AddLabel(slow);
        if (ready_->cost == 0 && !bb_env_off("BB_V2_READY_SLOW_OUTLINE")) {
            const auto aligned_addr =
                module_.OpBitwiseAnd(u64_type, uniform ? ReadyUniform(address) : address,
                                     ConstU64(~u64{3}));
            auto word = module_.OpFunctionCall(u32_type, ready_read_fn_, aligned_addr);
            if (uniform) {
                word = ReadyUniform(word);
            }
            module_.OpStore(ready_flat_word_var_, word);
        } else {
            module_.OpStore(ready_flat_word_var_, ReadyRead(address, 4, uniform, /*aligned4=*/true));
        }
        module_.OpBranch(merge);
        AddLabel(merge);
        SetBlockExitLabel(CurrentBlock(), merge);
        result = NoteType(module_.OpLoad(u32_type, ready_flat_word_var_), u32_type);
    }
    return result;
}

} // namespace GcnV2::Spirv
