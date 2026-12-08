// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MPL-2.0
#include "shader/v2/plan/ready_root_spans.h"

#include <algorithm>
#include <optional>

#include "shader/v2/decode/gcn_register_model.h"

namespace GcnV2::Plan {

bool AnalyzeReadyRootSpans(const Ps4Abi::IrProgram& program, uint16_t& mask,
                           std::array<uint32_t, 16>& bytes, std::string& reason,
                           std::vector<ReadyNestedSrtSpanRaw>* nested_spans, bool allow_nested,
                           bool allow_unbounded, bool* out_has_unbounded) {
    using namespace Ps4Abi;
    using Ir::GcnReg;
    if (out_has_unbounded != nullptr) {
        *out_has_unbounded = false;
    }
    const u32 value_count = program.ValueCount();
    const u32 mem_count = program.MemCount();
    const auto def = [&](u32 value) -> std::optional<InstInfo> {
        if (value == NoValue || value >= value_count) return std::nullopt;
        const ValueInfo info = program.Value(value);
        if (info.kind != ValueKind::Inst || info.block == NoBlock) return std::nullopt;
        return program.Inst(info.block, info.index);
    };
    const auto strip = [&](u32 value) {
        for (u32 depth = 0; depth < 32; ++depth) {
            const auto inst = def(value);
            if (!inst.has_value() || (inst->op != Op::Copy && inst->op != Op::Bitcast)) break;
            const auto args = program.Args(*inst);
            if (args.empty()) break;
            value = args[0];
        }
        return value;
    };
    const auto sgpr = [&](u32 value) -> u32 {
        value = strip(value);
        if (value == NoValue || value >= value_count) return ~0u;
        const ValueInfo info = program.Value(value);
        if (info.kind != ValueKind::Entry || info.var == NoVar) return ~0u;
        const u16 v = u16(info.var);
        return GcnReg::IsSgpr(v) ? GcnReg::SgprIndex(v) : ~0u;
    };
    const auto level1_load = [&](u32 value, u32& out_root, u32& out_offset) -> bool {
        const auto inst = def(strip(value));
        if (!inst.has_value() || inst->op != Op::ScalarLoad || inst->imm >= mem_count) {
            return false;
        }
        const auto args = program.Args(*inst);
        const MemInfo m = program.Mem(inst->imm);
        if (m.kind != MemKind::ScalarLoad || m.resource_arg != NoArg ||
            m.address_arg == NoArg || m.address_arg >= args.size()) {
            return false;
        }
        const auto ptr = def(strip(args[m.address_arg]));
        if (!ptr.has_value() || ptr->op != Op::Make64) return false;
        const auto ptr_args = program.Args(*ptr);
        if (ptr_args.size() != 2) return false;
        const u32 r = sgpr(ptr_args[0]);
        if (r >= 15 || sgpr(ptr_args[1]) != r + 1) return false;
        u64 off = u64(m.offset) + 4ull * u64(m.word);
        if ((m.flags & MemImmOffset) == 0) {
            if (m.offset_arg == NoArg || m.offset_arg >= args.size()) return false;
            const auto o = def(strip(args[m.offset_arg]));
            if (!o.has_value() || o->op != Op::Const) return false;
            off += o->imm;
        }
        if (off + 4ull > 4096ull) return false;
        out_root = r;
        out_offset = u32(off);
        return true;
    };
    mask = 0;
    bytes.fill(0);
    if (nested_spans != nullptr) {
        nested_spans->clear();
    }
    const u32 block_count = program.BlockCount();
    for (u32 bi = 0; bi < block_count; ++bi) {
        const u32 inst_count = program.Block(bi).inst_count;
        for (u32 ii = 0; ii < inst_count; ++ii) {
            const InstInfo inst = program.Inst(bi, ii);
            if (!IsMemoryOp(inst.op) || inst.imm >= mem_count) continue;
            const MemInfo mem = program.Mem(inst.imm);
            if (mem.kind != MemKind::ScalarLoad || mem.resource_arg != NoArg) continue;
            const auto handle_unbounded = [&]() -> bool {
                if (allow_unbounded) {
                    if (out_has_unbounded != nullptr) {
                        *out_has_unbounded = true;
                    }
                    return true;
                }
                reason = "ready_srt_unbounded";
                return false;
            };
            const auto args = program.Args(inst);
            if (mem.address_arg == NoArg || mem.address_arg >= args.size()) {
                if (!handle_unbounded()) return false;
                continue;
            }
            const auto pointer = def(strip(args[mem.address_arg]));
            if (!pointer.has_value() || pointer->op != Op::Make64) {
                if (!handle_unbounded()) return false;
                continue;
            }
            const auto ptr_args = program.Args(*pointer);
            if (ptr_args.size() != 2) {
                if (!handle_unbounded()) return false;
                continue;
            }
            u64 extent = u64(mem.offset) + u64(mem.words) * 4u;
            if (mem.offset_arg != NoArg) {
                if (mem.offset_arg >= args.size()) {
                    if (!handle_unbounded()) return false;
                    continue;
                }
                const auto offset = def(strip(args[mem.offset_arg]));
                if (!offset.has_value() || offset->op != Op::Const) {
                    if (!handle_unbounded()) return false;
                    continue;
                }
                extent += offset->imm;
            }
            if (extent > 4096u) {
                if (!handle_unbounded()) return false;
                continue;
            }
            const u32 root = sgpr(ptr_args[0]);
            if (root < 15 && sgpr(ptr_args[1]) == root + 1) {
                mask |= u16(1u << root);
                bytes[root] = std::max(bytes[root], u32(extent));
                continue;
            }
            u32 r0 = 0, off0 = 0, r1 = 0, off1 = 0;
            if (allow_nested && nested_spans != nullptr &&
                level1_load(ptr_args[0], r0, off0) && level1_load(ptr_args[1], r1, off1) &&
                r0 == r1 && off1 == off0 + 4u && off0 + 8u <= 4096u) {
                mask |= u16(1u << r0);
                bytes[r0] = std::max(bytes[r0], off0 + 8u);
                auto it = std::find_if(nested_spans->begin(), nested_spans->end(),
                                       [&](const ReadyNestedSrtSpanRaw& s) {
                                           return s.root == r0 && s.ptr_offset == off0;
                                       });
                if (it == nested_spans->end()) {
                    if (nested_spans->size() >= 8) {
                        if (!handle_unbounded()) return false;
                        continue;
                    }
                    nested_spans->push_back(ReadyNestedSrtSpanRaw{
                        .root = u8(r0),
                        .ptr_offset = off0,
                        .bytes = u32(extent),
                    });
                } else {
                    it->bytes = std::max(it->bytes, u32(extent));
                }
                continue;
            }
            if (!handle_unbounded()) return false;
            continue;
        }
    }
    return true;
}

} // namespace GcnV2::Plan
