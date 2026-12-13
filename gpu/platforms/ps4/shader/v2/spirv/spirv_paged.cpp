// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2, BB_LAYER_MEMORY: a compute program whose V# spans guest memory the layer
// keeps in discontiguous host pages. The descriptor holds the buffer cache's 32-byte PagedRecord
// (base, size, write, trash, guest-mirror table start); the module follows the session's BDA page
// table exactly as the old backend's PagedPointer does.
#include "shader/abi_v2/bindings.h"
#include "shader/profile.h"
#include "shader/v2/spirv/ps4_spirv_emitter.h"

namespace GcnV2::Spirv {

Sirit::Id Ps4SpirvContext::BdaPageTableVar() {
    if (bda_pagetable_var_.value != 0) {
        return bda_pagetable_var_;
    }
    const u32 binding = compute_ != nullptr && compute_->bda_pagetable_binding != 0
                            ? compute_->bda_pagetable_binding
                            : ::Shader::AbiV2::BdaPageTableBinding;
    // The table is an array of u64 entries, but the module declares it as the same dword array
    // the other storage buffers use and reads each entry as two words: a second runtime-array
    // type would only duplicate a type declaration (Sirit caches them).
    const Sirit::Id block = BufferStruct();
    const Sirit::Id pointer = Ptr(spv::StorageClass::StorageBuffer, block);
    const Sirit::Id var = module_.AddGlobalVariable(pointer, spv::StorageClass::StorageBuffer);
    module_.Name(var, "bda_page_table");
    module_.Decorate(var, spv::Decoration::DescriptorSet, 0u);
    module_.Decorate(var, spv::Decoration::Binding, binding);
    bda_pagetable_var_ = var;
    return var;
}

Sirit::Id Ps4SpirvContext::PagedRecordWord(u32 slot, u32 word) {
    const Sirit::Id buffer = BufferVar(slot);
    if (buffer.value == 0) {
        return ConstU32(0u);
    }
    const Sirit::Id pointer = module_.OpAccessChain(
        Ptr(spv::StorageClass::StorageBuffer, T(Basic::U32)), buffer, ConstU32(0u),
        ConstU32(word));
    return NoteType(module_.OpLoad(T(Basic::U32), pointer), T(Basic::U32));
}

Sirit::Id Ps4SpirvContext::PagedLoadWord(const Ir::Inst& inst, u32 slot, Sirit::Id byte_address) {
    (void)inst;
    const Sirit::Id u32_type = T(Basic::U32);
    const Sirit::Id u64_type = T(Basic::U64);
    const Sirit::Id bool_type = T(Basic::Bool);
    const u32 shift = compute_ != nullptr && compute_->sparse_page_shift != 0
                          ? compute_->sparse_page_shift
                          : 12u;
    const auto record_u64 = [&](u32 word) {
        return module_.OpBitwiseOr(
            u64_type, module_.OpUConvert(u64_type, PagedRecordWord(slot, word)),
            module_.OpShiftLeftLogical(
                u64_type, module_.OpUConvert(u64_type, PagedRecordWord(slot, word + 1u)),
                ConstU32(32u)));
    };
    const auto load_entry = [&](Sirit::Id word_idx) {
        const Sirit::Id ptr_ty = Ptr(spv::StorageClass::StorageBuffer, u32_type);
        const Sirit::Id tbl = BdaPageTableVar();
        const Sirit::Id lo_ptr = module_.OpAccessChain(ptr_ty, tbl, ConstU32(0u), word_idx);
        const Sirit::Id hi_ptr = module_.OpAccessChain(
            ptr_ty, tbl, ConstU32(0u), module_.OpIAdd(u32_type, word_idx, ConstU32(1u)));
        const Sirit::Id lo = NoteType(module_.OpLoad(u32_type, lo_ptr), u32_type);
        const Sirit::Id hi = NoteType(module_.OpLoad(u32_type, hi_ptr), u32_type);
        return module_.OpBitwiseOr(
            u64_type, module_.OpUConvert(u64_type, lo),
            module_.OpShiftLeftLogical(u64_type, module_.OpUConvert(u64_type, hi),
                                       ConstU32(32u)));
    };
    const auto table_u64 = [&](Sirit::Id page) {
        return load_entry(module_.OpIMul(u32_type, page, ConstU32(2u)));
    };
    const Sirit::Id base = record_u64(0u);
    const Sirit::Id size = module_.OpUConvert(u64_type, PagedRecordWord(slot, 2u));
    const Sirit::Id trash = record_u64(4u);
    // The GCN address is the in-buffer byte offset; the record's base makes it a guest address.
    const Sirit::Id offset = module_.OpUConvert(u64_type, AsU32(byte_address));
    const Sirit::Id address = module_.OpIAdd(u64_type, base, offset);
    // The table covers [PageTableBase, +PageTableSpan) only; entries are window-relative.
    const Sirit::Id window =
        module_.OpISub(u64_type, address, ConstU64(::Shader::PageTableBase));
    const Sirit::Id in_window =
        module_.OpULessThan(bool_type, window, ConstU64(::Shader::PageTableSpan));
    const Sirit::Id page = module_.OpUConvert(
        u32_type, module_.OpShiftRightLogical(u64_type, window, ConstU32(shift)));
    // A page outside the window is never dereferenced: index entry zero instead.
    const Sirit::Id safe_page = module_.OpSelect(u32_type, in_window, page, ConstU32(0u));
    const Sirit::Id entry = table_u64(safe_page);
    // Dword-sized access: the last dword needs offset + 4 <= size. A smaller range reads zero.
    const Sirit::Id in_range = module_.OpULessThanEqual(
        bool_type, module_.OpIAdd(u64_type, offset, ConstU64(4u)), size);
    Sirit::Id guard = module_.OpLogicalAnd(bool_type, in_range, in_window);
    guard = module_.OpLogicalAnd(bool_type, guard,
                                 module_.OpINotEqual(bool_type, entry, ConstU64(0u)));
    const Sirit::Id in_page = module_.OpBitwiseAnd(
        u64_type, address, ConstU64((u64{1} << shift) - 1u));
    const Sirit::Id target = module_.OpSelect(
        u64_type, guard, module_.OpIAdd(u64_type, entry, in_page), trash);
    const Sirit::Id pointer = module_.OpConvertUToPtr(
        Ptr(spv::StorageClass::PhysicalStorageBuffer, u32_type), target);
    // The select needs a concrete value on both paths: the unmapped path reads the record's
    // trash dword, which the binder points at a zeroed page.
    const Sirit::Id loaded_word = NoteType(
        module_.OpLoad(u32_type, pointer, spv::MemoryAccessMask::Aligned, 4u), u32_type);
    return module_.OpSelect(u32_type, guard, loaded_word, ConstU32(0u));
}

void Ps4SpirvContext::PagedStoreWord(u32 slot, Sirit::Id byte_address, Sirit::Id value,
                             bool guest_write) {
    const Sirit::Id u32_type = T(Basic::U32);
    const Sirit::Id u64_type = T(Basic::U64);
    const Sirit::Id bool_type = T(Basic::Bool);
    const u32 shift = compute_ != nullptr && compute_->sparse_page_shift != 0
                          ? compute_->sparse_page_shift
                          : 12u;
    const auto record_u64 = [&](u32 word) {
        return module_.OpBitwiseOr(
            u64_type, module_.OpUConvert(u64_type, PagedRecordWord(slot, word)),
            module_.OpShiftLeftLogical(
                u64_type, module_.OpUConvert(u64_type, PagedRecordWord(slot, word + 1u)),
                ConstU32(32u)));
    };
    const Sirit::Id base = record_u64(0u);
    const Sirit::Id size = module_.OpUConvert(u64_type, PagedRecordWord(slot, 2u));
    const Sirit::Id write = PagedRecordWord(slot, 3u);
    const Sirit::Id trash = record_u64(4u);
    const Sirit::Id table_start = PagedRecordWord(slot, 6u);
    const Sirit::Id offset = module_.OpUConvert(u64_type, AsU32(byte_address));
    const Sirit::Id address = module_.OpIAdd(u64_type, base, offset);
    const Sirit::Id window =
        module_.OpISub(u64_type, address, ConstU64(::Shader::PageTableBase));
    const Sirit::Id in_window =
        module_.OpULessThan(bool_type, window, ConstU64(::Shader::PageTableSpan));
    const Sirit::Id page = module_.OpUConvert(
        u32_type, module_.OpShiftRightLogical(u64_type, window, ConstU32(shift)));
    const Sirit::Id in_range = module_.OpULessThanEqual(
        bool_type, module_.OpIAdd(u64_type, offset, ConstU64(4u)), size);
    const Sirit::Id in_page = module_.OpBitwiseAnd(
        u64_type, address, ConstU64((u64{1} << shift) - 1u));
    const Sirit::Id value_bits = AsU32(value);
    const auto store = [&](Sirit::Id index_extra, bool require_write) {
        const Sirit::Id index = module_.OpIAdd(
            u32_type, module_.OpIMul(u32_type, page, ConstU32(2u)), index_extra);
        const Sirit::Id safe_index =
            module_.OpSelect(u32_type, in_window, index, ConstU32(0u));
        const Sirit::Id low_pointer = module_.OpAccessChain(
            Ptr(spv::StorageClass::StorageBuffer, u32_type), BdaPageTableVar(), ConstU32(0u),
            safe_index);
        const Sirit::Id low = NoteType(module_.OpLoad(u32_type, low_pointer), u32_type);
        const Sirit::Id high_pointer = module_.OpAccessChain(
            Ptr(spv::StorageClass::StorageBuffer, u32_type), BdaPageTableVar(), ConstU32(0u),
            module_.OpIAdd(u32_type, safe_index, ConstU32(1u)));
        const Sirit::Id high = NoteType(module_.OpLoad(u32_type, high_pointer), u32_type);
        const Sirit::Id entry = module_.OpBitwiseOr(
            u64_type, module_.OpUConvert(u64_type, low),
            module_.OpShiftLeftLogical(u64_type, module_.OpUConvert(u64_type, high),
                                       ConstU32(32u)));
        Sirit::Id guard = module_.OpLogicalAnd(bool_type, in_range, in_window);
        guard = module_.OpLogicalAnd(bool_type, guard,
                                     module_.OpINotEqual(bool_type, entry, ConstU64(0u)));
        if (require_write) {
            // The guest-mirror half is only written when the binding is writable (the record's
            // write flag, set for a bind the layer lets write in place).
            guard = module_.OpLogicalAnd(
                bool_type, guard, module_.OpINotEqual(bool_type, write, ConstU32(0u)));
        }
        const Sirit::Id target = module_.OpSelect(
            u64_type, guard, module_.OpIAdd(u64_type, entry, in_page), trash);
        const Sirit::Id pointer = module_.OpConvertUToPtr(
            Ptr(spv::StorageClass::PhysicalStorageBuffer, u32_type), target);
        // Out-of-range and unmapped stores go to the record's trash page: the write is dropped
        // without a branch, and a private binding's write flag never opens the guest mirror.
        module_.OpStore(pointer, value_bits, spv::MemoryAccessMask::Aligned, 4u);
    };
    store(ConstU32(0u), false);
    if (guest_write) {
        // The buffer copy shader: the CPU reads what it wrote, so the store also lands in the
        // guest-view half of the table (the record's table_start names its first entry).
        store(module_.OpIMul(u32_type, table_start, ConstU32(2u)), true);
    }
}

bool Ps4SpirvContext::IsDynamicComputeSlot(u32 slot) const noexcept {
    if (!has_dynamic_bda_ || stage_ != Stage::Compute || ready_ != nullptr) {
        return false;
    }
    return slot == Plan::NoSlot ||
           (slot < dynamic_slots_.size() && dynamic_slots_[slot] != 0);
}

bool Ps4SpirvContext::IsDynamicBdaLoadSlot(u32 slot) const noexcept {
    if (!has_dynamic_bda_ || ready_ != nullptr) {
        return false;
    }
    if (stage_ != Stage::Compute && bb_env_on("BB_V2_GRAPHICS_DYNAMIC_BDA") == 0) {
        return false;
    }
    return slot == Plan::NoSlot ||
           (slot < dynamic_slots_.size() && dynamic_slots_[slot] != 0);
}

Sirit::Id Ps4SpirvContext::DynamicComputeLoadWord(const Ir::Inst& inst,
                                                  const Ir::MemInfo& mem,
                                                  Sirit::Id byte_address) {
    const Sirit::Id u32_type = T(Basic::U32);
    const Sirit::Id u64_type = T(Basic::U64);
    const Sirit::Id bool_type = T(Basic::Bool);
    const u32 shift = compute_ != nullptr && compute_->sparse_page_shift != 0
                          ? compute_->sparse_page_shift
                          : (sparse_page_shift_ != 0 ? sparse_page_shift_ : 12u);
    const auto args = program_.Args(inst);
    Sirit::Id base{};
    Sirit::Id size{};
    Sirit::Id valid{};
    if (mem.kind == Ir::MemKind::ScalarLoad && mem.resource_arg == Ir::NoArg) {
        if (mem.address_arg == Ir::NoArg || mem.address_arg >= args.size()) {
            return ConstU32(0u);
        }
        base = module_.OpBitwiseAnd(u64_type, AsU64(Value(args[mem.address_arg])),
                                    ConstU64(0xFFFFFFFFFFFFull));
        size = ConstU64(0xFFFFFFFFFFFFull);
        valid = module_.OpINotEqual(bool_type, base, ConstU64(0u));
    } else {
        if (mem.resource_arg == Ir::NoArg || mem.resource_arg + 4 > args.size()) {
            return ConstU32(0u);
        }
        const Sirit::Id w0 = AsU32(Value(args[mem.resource_arg + 0u]));
        const Sirit::Id w1 = AsU32(Value(args[mem.resource_arg + 1u]));
        const Sirit::Id w2 = AsU32(Value(args[mem.resource_arg + 2u]));
        const Sirit::Id w3 = AsU32(Value(args[mem.resource_arg + 3u]));
        const Sirit::Id hi16 = module_.OpBitwiseAnd(u32_type, w1, ConstU32(0xFFFFu));
        base = module_.OpBitwiseOr(
            u64_type, module_.OpUConvert(u64_type, w0),
            module_.OpShiftLeftLogical(u64_type, module_.OpUConvert(u64_type, hi16),
                                       ConstU32(32u)));
        const Sirit::Id stride =
            module_.OpBitFieldUExtract(u32_type, w1, ConstU32(16u), ConstU32(14u));
        const Sirit::Id nrec64 = module_.OpUConvert(u64_type, w2);
        const Sirit::Id stride64 = module_.OpUConvert(u64_type, stride);
        size = module_.OpSelect(u64_type, module_.OpIEqual(bool_type, stride, ConstU32(0u)),
                                nrec64, module_.OpIMul(u64_type, nrec64, stride64));
        if (stage_ == Stage::Compute) {
            const Sirit::Id type_bits =
                module_.OpShiftRightLogical(u32_type, w3, ConstU32(30u));
            valid = module_.OpLogicalAnd(
                bool_type, module_.OpINotEqual(bool_type, type_bits, ConstU32(0u)),
                module_.OpINotEqual(bool_type, base, ConstU64(0u)));
        } else {
            (void)w3;
            valid = module_.OpINotEqual(bool_type, base, ConstU64(0u));
        }
    }
    const Sirit::Id offset = module_.OpUConvert(u64_type, AsU32(byte_address));
    const Sirit::Id address = module_.OpIAdd(u64_type, base, offset);
    const Sirit::Id in_range = module_.OpLogicalAnd(
        bool_type, valid,
        module_.OpULessThanEqual(bool_type, module_.OpIAdd(u64_type, offset, ConstU64(4u)),
                                 size));
    const Sirit::Id window =
        module_.OpISub(u64_type, address, ConstU64(::Shader::PageTableBase));
    const Sirit::Id in_window =
        module_.OpULessThan(bool_type, window, ConstU64(::Shader::PageTableSpan));
    const Sirit::Id page = module_.OpUConvert(
        u32_type, module_.OpShiftRightLogical(u64_type, window, ConstU32(shift)));
    const Sirit::Id safe_page = module_.OpSelect(u32_type, in_window, page, ConstU32(0u));
    const Sirit::Id word_idx = module_.OpIMul(u32_type, safe_page, ConstU32(2u));
    const Sirit::Id ptr_ty = Ptr(spv::StorageClass::StorageBuffer, u32_type);
    const Sirit::Id tbl = BdaPageTableVar();
    const Sirit::Id lo_ptr = module_.OpAccessChain(ptr_ty, tbl, ConstU32(0u), word_idx);
    const Sirit::Id hi_ptr = module_.OpAccessChain(
        ptr_ty, tbl, ConstU32(0u), module_.OpIAdd(u32_type, word_idx, ConstU32(1u)));
    const Sirit::Id lo = NoteType(module_.OpLoad(u32_type, lo_ptr), u32_type);
    const Sirit::Id hi = NoteType(module_.OpLoad(u32_type, hi_ptr), u32_type);
    const Sirit::Id entry = module_.OpBitwiseOr(
        u64_type, module_.OpUConvert(u64_type, lo),
        module_.OpShiftLeftLogical(u64_type, module_.OpUConvert(u64_type, hi), ConstU32(32u)));
    Sirit::Id guard = module_.OpLogicalAnd(bool_type, in_range, in_window);
    guard = module_.OpLogicalAnd(bool_type, guard,
                                 module_.OpINotEqual(bool_type, entry, ConstU64(0u)));
    const Sirit::Id in_page =
        module_.OpBitwiseAnd(u64_type, address, ConstU64((u64{1} << shift) - 1u));
    const Sirit::Id from_bb = b_.CurrentLabel();
    const Sirit::Id load_bb = module_.OpLabel();
    const Sirit::Id merge_bb = module_.OpLabel();
    module_.OpSelectionMerge(merge_bb, spv::SelectionControlMask::MaskNone);
    module_.OpBranchConditional(guard, load_bb, merge_bb);
    b_.AddLabel(load_bb);
    const Sirit::Id target = module_.OpIAdd(u64_type, entry, in_page);
    const Sirit::Id phys_ptr = module_.OpConvertUToPtr(
        Ptr(spv::StorageClass::PhysicalStorageBuffer, u32_type), target);
    const Sirit::Id loaded_word = NoteType(
        module_.OpLoad(u32_type, phys_ptr, spv::MemoryAccessMask::Aligned, 4u), u32_type);
    module_.OpBranch(merge_bb);
    b_.AddLabel(merge_bb);
    if (b_.CurrentBlock() != Ir::NoBlock) {
        b_.SetBlockExitLabel(b_.CurrentBlock(), merge_bb);
    } else {
        b_.SetEntryLabel(merge_bb);
    }
    return NoteType(module_.OpPhi(u32_type, loaded_word, load_bb, ConstU32(0u), from_bb),
                    u32_type);
}

bool Ps4SpirvContext::EmitDynamicComputeStore(const Ir::Inst& inst, const Ir::MemInfo& mem) {
    const auto args = program_.Args(inst);
    if (mem.resource_arg == Ir::NoArg || mem.resource_arg + 4 > args.size() ||
        mem.data_arg == Ir::NoArg || mem.data_arg + mem.data_words > args.size()) {
        return Fail("memory_payload", "dynamic compute store");
    }
    if (mem.size == 1 || mem.size == 2) {
        return Fail("dynamic_subdword_store", std::to_string(mem.size));
    }
    const Sirit::Id u32_type = T(Basic::U32);
    const Sirit::Id u64_type = T(Basic::U64);
    const Sirit::Id bool_type = T(Basic::Bool);
    const u32 shift = compute_ != nullptr && compute_->sparse_page_shift != 0
                          ? compute_->sparse_page_shift
                          : 12u;
    const Sirit::Id w0 = AsU32(Value(args[mem.resource_arg + 0u]));
    const Sirit::Id w1 = AsU32(Value(args[mem.resource_arg + 1u]));
    const Sirit::Id w2 = AsU32(Value(args[mem.resource_arg + 2u]));
    const Sirit::Id w3 = AsU32(Value(args[mem.resource_arg + 3u]));
    const Sirit::Id hi16 = module_.OpBitwiseAnd(u32_type, w1, ConstU32(0xFFFFu));
    const Sirit::Id base = module_.OpBitwiseOr(
        u64_type, module_.OpUConvert(u64_type, w0),
        module_.OpShiftLeftLogical(u64_type, module_.OpUConvert(u64_type, hi16), ConstU32(32u)));
    const Sirit::Id stride =
        module_.OpBitFieldUExtract(u32_type, w1, ConstU32(16u), ConstU32(14u));
    const Sirit::Id nrec64 = module_.OpUConvert(u64_type, w2);
    const Sirit::Id stride64 = module_.OpUConvert(u64_type, stride);
    const Sirit::Id size =
        module_.OpSelect(u64_type, module_.OpIEqual(bool_type, stride, ConstU32(0u)),
                         nrec64, module_.OpIMul(u64_type, nrec64, stride64));
    const Sirit::Id valid = module_.OpLogicalAnd(
        bool_type,
        module_.OpINotEqual(bool_type, module_.OpShiftRightLogical(u32_type, w3, ConstU32(30u)),
                            ConstU32(0u)),
        module_.OpINotEqual(bool_type, base, ConstU64(0u)));
    const Sirit::Id base_off = BufferAddress(inst, mem);
    for (u32 word = 0; word < mem.data_words; ++word) {
        const Sirit::Id off_u32 = word == 0 ? base_off : AddU32(base_off, ConstU32(word * 4u));
        const Sirit::Id offset = module_.OpUConvert(u64_type, AsU32(off_u32));
        const Sirit::Id address = module_.OpIAdd(u64_type, base, offset);
        const Sirit::Id in_range = module_.OpLogicalAnd(
            bool_type, valid,
            module_.OpULessThanEqual(bool_type, module_.OpIAdd(u64_type, offset, ConstU64(4u)),
                                     size));
        const Sirit::Id window =
            module_.OpISub(u64_type, address, ConstU64(::Shader::PageTableBase));
        const Sirit::Id in_window =
            module_.OpULessThan(bool_type, window, ConstU64(::Shader::PageTableSpan));
        const Sirit::Id page = module_.OpUConvert(
            u32_type, module_.OpShiftRightLogical(u64_type, window, ConstU32(shift)));
        const Sirit::Id safe_page = module_.OpSelect(u32_type, in_window, page, ConstU32(0u));
        const Sirit::Id word_idx = module_.OpIMul(u32_type, safe_page, ConstU32(2u));
        const Sirit::Id ptr_ty = Ptr(spv::StorageClass::StorageBuffer, u32_type);
        const Sirit::Id tbl = BdaPageTableVar();
        const Sirit::Id lo_ptr = module_.OpAccessChain(ptr_ty, tbl, ConstU32(0u), word_idx);
        const Sirit::Id hi_ptr = module_.OpAccessChain(
            ptr_ty, tbl, ConstU32(0u), module_.OpIAdd(u32_type, word_idx, ConstU32(1u)));
        const Sirit::Id lo = NoteType(module_.OpLoad(u32_type, lo_ptr), u32_type);
        const Sirit::Id hi = NoteType(module_.OpLoad(u32_type, hi_ptr), u32_type);
        const Sirit::Id entry = module_.OpBitwiseOr(
            u64_type, module_.OpUConvert(u64_type, lo),
            module_.OpShiftLeftLogical(u64_type, module_.OpUConvert(u64_type, hi), ConstU32(32u)));
        Sirit::Id guard = module_.OpLogicalAnd(bool_type, in_range, in_window);
        guard = module_.OpLogicalAnd(bool_type, guard,
                                     module_.OpINotEqual(bool_type, entry, ConstU64(0u)));
        const Sirit::Id val_u32 = AsU32(Value(args[mem.data_arg + word]));
        const Sirit::Id in_page =
            module_.OpBitwiseAnd(u64_type, address, ConstU64((u64{1} << shift) - 1u));
        Sirit::Id merge{};
        if (!b_.BeginStoreGuard(inst, mem, guard, merge)) {
            return false;
        }
        const Sirit::Id target = module_.OpIAdd(u64_type, entry, in_page);
        const Sirit::Id phys_ptr = module_.OpConvertUToPtr(
            Ptr(spv::StorageClass::PhysicalStorageBuffer, u32_type), target);
        module_.OpStore(phys_ptr, val_u32, spv::MemoryAccessMask::Aligned, 4u);
        b_.EndExecGuard(merge);
    }
    return true;
}

bool Ps4SpirvContext::EmitDynamicComputeAtomic(const Ir::Inst& inst, const Ir::MemInfo& mem) {
    const Ir::AtomicOp op = mem.atomic_op;
    const bool implicit = op == Ir::AtomicOp::Inc || op == Ir::AtomicOp::Dec;
    const u32 data_words = op == Ir::AtomicOp::CmpSwap ? 2u : implicit ? 0u : 1u;
    const auto args = program_.Args(inst);
    if (mem.size != 4 || mem.resource_arg == Ir::NoArg || mem.resource_arg + 4 > args.size() ||
        (data_words != 0 && (mem.data_arg == Ir::NoArg || mem.data_arg + data_words > args.size()))) {
        return Fail("buffer_atomic", "dynamic compute atomic");
    }
    const Sirit::Id u32_type = T(Basic::U32);
    const Sirit::Id u64_type = T(Basic::U64);
    const Sirit::Id bool_type = T(Basic::Bool);
    const u32 shift = compute_ != nullptr && compute_->sparse_page_shift != 0
                          ? compute_->sparse_page_shift
                          : 12u;
    const Sirit::Id w0 = AsU32(Value(args[mem.resource_arg + 0u]));
    const Sirit::Id w1 = AsU32(Value(args[mem.resource_arg + 1u]));
    const Sirit::Id w2 = AsU32(Value(args[mem.resource_arg + 2u]));
    const Sirit::Id w3 = AsU32(Value(args[mem.resource_arg + 3u]));
    const Sirit::Id hi16 = module_.OpBitwiseAnd(u32_type, w1, ConstU32(0xFFFFu));
    const Sirit::Id base = module_.OpBitwiseOr(
        u64_type, module_.OpUConvert(u64_type, w0),
        module_.OpShiftLeftLogical(u64_type, module_.OpUConvert(u64_type, hi16), ConstU32(32u)));
    const Sirit::Id stride =
        module_.OpBitFieldUExtract(u32_type, w1, ConstU32(16u), ConstU32(14u));
    const Sirit::Id nrec64 = module_.OpUConvert(u64_type, w2);
    const Sirit::Id stride64 = module_.OpUConvert(u64_type, stride);
    const Sirit::Id size =
        module_.OpSelect(u64_type, module_.OpIEqual(bool_type, stride, ConstU32(0u)),
                         nrec64, module_.OpIMul(u64_type, nrec64, stride64));
    const Sirit::Id valid = module_.OpLogicalAnd(
        bool_type,
        module_.OpINotEqual(bool_type, module_.OpShiftRightLogical(u32_type, w3, ConstU32(30u)),
                            ConstU32(0u)),
        module_.OpINotEqual(bool_type, base, ConstU64(0u)));
    const Sirit::Id byte_off = BufferAddress(inst, mem);
    const Sirit::Id offset = module_.OpUConvert(u64_type, AsU32(byte_off));
    const Sirit::Id address = module_.OpIAdd(u64_type, base, offset);
    const Sirit::Id aligned4 = module_.OpIEqual(
        bool_type, module_.OpBitwiseAnd(u64_type, address, ConstU64(3u)), ConstU64(0u));
    const Sirit::Id in_range = module_.OpLogicalAnd(
        bool_type, module_.OpLogicalAnd(bool_type, valid, aligned4),
        module_.OpULessThanEqual(bool_type, module_.OpIAdd(u64_type, offset, ConstU64(4u)), size));
    const Sirit::Id window =
        module_.OpISub(u64_type, address, ConstU64(::Shader::PageTableBase));
    const Sirit::Id in_window =
        module_.OpULessThan(bool_type, window, ConstU64(::Shader::PageTableSpan));
    const Sirit::Id page = module_.OpUConvert(
        u32_type, module_.OpShiftRightLogical(u64_type, window, ConstU32(shift)));
    const Sirit::Id safe_page = module_.OpSelect(u32_type, in_window, page, ConstU32(0u));
    const Sirit::Id word_idx = module_.OpIMul(u32_type, safe_page, ConstU32(2u));
    const Sirit::Id ptr_ty = Ptr(spv::StorageClass::StorageBuffer, u32_type);
    const Sirit::Id tbl = BdaPageTableVar();
    const Sirit::Id lo_ptr = module_.OpAccessChain(ptr_ty, tbl, ConstU32(0u), word_idx);
    const Sirit::Id hi_ptr = module_.OpAccessChain(
        ptr_ty, tbl, ConstU32(0u), module_.OpIAdd(u32_type, word_idx, ConstU32(1u)));
    const Sirit::Id lo = NoteType(module_.OpLoad(u32_type, lo_ptr), u32_type);
    const Sirit::Id hi = NoteType(module_.OpLoad(u32_type, hi_ptr), u32_type);
    const Sirit::Id entry = module_.OpBitwiseOr(
        u64_type, module_.OpUConvert(u64_type, lo),
        module_.OpShiftLeftLogical(u64_type, module_.OpUConvert(u64_type, hi), ConstU32(32u)));
    Sirit::Id guard = module_.OpLogicalAnd(bool_type, in_range, in_window);
    guard = module_.OpLogicalAnd(bool_type, guard,
                                 module_.OpINotEqual(bool_type, entry, ConstU64(0u)));
    const Sirit::Id in_page =
        module_.OpBitwiseAnd(u64_type, address, ConstU64((u64{1} << shift) - 1u));
    const auto val = [&](u32 a) { return AsU32(Value(args[mem.data_arg + a])); };
    const Sirit::Id v0 = data_words >= 1 ? val(0) : Sirit::Id{};
    const Sirit::Id v1 = data_words >= 2 ? val(1) : Sirit::Id{};
    const std::vector<u32> results = MemResults(inst.imm);
    const bool has_result = !results.empty() && results[0] != Ir::NoValue;
    Sirit::Id merge{};
    Sirit::Id body{};
    Sirit::Id from{};
    if (!b_.BeginStoreGuard(inst, mem, guard, merge, &body, &from)) {
        return false;
    }
    const Sirit::Id target = module_.OpIAdd(u64_type, entry, in_page);
    const Sirit::Id pointer = module_.OpConvertUToPtr(
        Ptr(spv::StorageClass::PhysicalStorageBuffer, u32_type), target);
    const Sirit::Id scope = ConstU32(u32(spv::Scope::Device));
    const Sirit::Id semantics = ConstU32(0u);
    Sirit::Id old{};
    switch (op) {
    case Ir::AtomicOp::Swap:
        old = module_.OpAtomicExchange(u32_type, pointer, scope, semantics, v0);
        break;
    case Ir::AtomicOp::CmpSwap:
        old = module_.OpAtomicCompareExchange(u32_type, pointer, scope, semantics, semantics, v0, v1);
        break;
    case Ir::AtomicOp::Add:
        old = module_.OpAtomicIAdd(u32_type, pointer, scope, semantics, v0);
        break;
    case Ir::AtomicOp::Sub:
        old = module_.OpAtomicISub(u32_type, pointer, scope, semantics, v0);
        break;
    case Ir::AtomicOp::SMin:
        old = module_.OpAtomicSMin(u32_type, pointer, scope, semantics, v0);
        break;
    case Ir::AtomicOp::UMin:
        old = module_.OpAtomicUMin(u32_type, pointer, scope, semantics, v0);
        break;
    case Ir::AtomicOp::SMax:
        old = module_.OpAtomicSMax(u32_type, pointer, scope, semantics, v0);
        break;
    case Ir::AtomicOp::UMax:
        old = module_.OpAtomicUMax(u32_type, pointer, scope, semantics, v0);
        break;
    case Ir::AtomicOp::And:
        old = module_.OpAtomicAnd(u32_type, pointer, scope, semantics, v0);
        break;
    case Ir::AtomicOp::Or:
        old = module_.OpAtomicOr(u32_type, pointer, scope, semantics, v0);
        break;
    case Ir::AtomicOp::Xor:
        old = module_.OpAtomicXor(u32_type, pointer, scope, semantics, v0);
        break;
    case Ir::AtomicOp::Inc:
        old = module_.OpAtomicIIncrement(u32_type, pointer, scope, semantics);
        break;
    case Ir::AtomicOp::Dec:
        old = module_.OpAtomicIDecrement(u32_type, pointer, scope, semantics);
        break;
    default:
        return Fail("buffer_atomic", "unsupported atomic op");
    }
    if (has_result) {
        SetValue(results[0], b_.EndExecGuardValue(merge, body, from, old), u32_type);
    } else {
        b_.EndExecGuard(merge);
    }
    return true;
}

} // namespace GcnV2::Spirv
