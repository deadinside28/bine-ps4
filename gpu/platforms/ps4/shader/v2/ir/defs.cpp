// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "shader/v2/decode/gcn_register_model.h"
#include "shader/v2/ir/defs.h"
#include "shader/v2/mem/common.h"

#include <algorithm>
#include <bit>
#include <string_view>

namespace GcnV2::Ir {

namespace {

using GcnV2::Encoding;
using GcnV2::Inst;
using GcnV2::OperandField;
using GcnV2::ScalarType;

bool IsCompare(const Inst& inst) {
    if (inst.encoding == Encoding::VOPC) {
        return true;
    }
    return inst.encoding == Encoding::VOP3 && inst.opcode <= GcnV2::Vop3Form::VopcLast;
}

bool IsCmpx(const Inst& inst) {
    const std::string_view name{inst.name};
    return name.starts_with("V_CMPX") || name.starts_with("V_CMPSX");
}

bool IsSaveExec(const Inst& inst) {
    return std::string_view{inst.name}.find("SAVEEXEC") != std::string_view::npos;
}

bool Is64BitType(ScalarType type) {
    return type == ScalarType::Uint64 || type == ScalarType::Sint64 ||
           type == ScalarType::Float64;
}

void AddVar(std::vector<u32>& out, u16 var) {
    if (var == GcnReg::InvalidVar) {
        return;
    }
    if (std::find(out.begin(), out.end(), u32(var)) == out.end()) {
        out.push_back(var);
    }
}

void AddDestination(const GcnV2::InstOperand& dst, std::vector<u32>& out) {
    switch (dst.field) {
    case OperandField::ScalarGPR:
        AddVar(out, GcnReg::Sgpr(u16(dst.code)));
        if (Is64BitType(dst.type) && dst.code + 1 < GcnReg::SgprCount) {
            AddVar(out, GcnReg::Sgpr(u16(dst.code + 1)));
        }
        break;
    case OperandField::VectorGPR:
        AddVar(out, GcnReg::Vgpr(u16(dst.code)));
        if (Is64BitType(dst.type) && dst.code + 1 < GcnReg::VgprCount) {
            AddVar(out, GcnReg::Vgpr(u16(dst.code + 1)));
        }
        break;
    case OperandField::VccLo:
    case OperandField::VccHi:
        AddVar(out, GcnReg::Vcc());
        break;
    case OperandField::ExecLo:
    case OperandField::ExecHi:
        AddVar(out, GcnReg::Exec());
        break;
    case OperandField::Scc:
        AddVar(out, GcnReg::Scc());
        break;
    case OperandField::M0:
        AddVar(out, GcnReg::M0());
        break;
    default:
        break;
    }
}

void AddMemoryWrites(const Inst& inst, std::vector<u32>& out) {
    if (!MemoryHasDestination(inst)) {
        return;
    }
    const GcnV2::InstOperand* dst = &inst.dst[0];
    u32 words = MemoryWordCount(inst);
    if (inst.encoding == Encoding::MUBUF || inst.encoding == Encoding::MTBUF) {
        // Buffer loads return through vdata (src[1]), not dst[0].
        dst = &inst.src[1];
        words = MemoryWordCount(inst);
    }
    if (dst->field != OperandField::ScalarGPR && dst->field != OperandField::VectorGPR) {
        AddDestination(*dst, out);
        return;
    }
    const bool scalar = dst->field == OperandField::ScalarGPR;
    for (u32 i = 0; i < words; ++i) {
        AddVar(out, scalar ? GcnReg::Sgpr(u16(dst->code + i)) : GcnReg::Vgpr(u16(dst->code + i)));
    }
}

} // namespace

const GcnV2::InstOperand* CompareDestination(const GcnV2::Inst& inst) noexcept {
    if (inst.encoding == Encoding::VOP3) {
        return inst.dst[1].field == OperandField::Undefined ? nullptr : &inst.dst[1];
    }
    // Plain VOPC has no dst[0]; SDWA may name a scalar destination there.
    if (inst.dst[0].field != OperandField::Undefined) {
        return &inst.dst[0];
    }
    return inst.dst[1].field == OperandField::Undefined ? nullptr : &inst.dst[1];
}

bool MemoryHasDestination(const GcnV2::Inst& inst) noexcept {
    const std::string_view name{inst.name};
    switch (inst.encoding) {
    case Encoding::SMRD:
        return name != "S_DCACHE_INV";
    case Encoding::MUBUF:
    case Encoding::MTBUF: {
        if (name.find("_STORE") != std::string_view::npos ||
            name.find("WBINVL") != std::string_view::npos) {
            return false;
        }
        if (name.find("_ATOMIC") != std::string_view::npos) {
            // A buffer atomic returns the old value in VDATA only with GLC set.
            const u32 glc = inst.encoding == Encoding::MTBUF ? u32(inst.control.mtbuf.glc)
                                                              : u32(inst.control.mubuf.glc);
            return glc != 0;
        }
        const u32 lds = inst.encoding == Encoding::MTBUF ? 0 : u32(inst.control.mubuf.lds);
        return lds == 0 && name.find("_LOAD") != std::string_view::npos;
    }
    case Encoding::MIMG:
        if (name.find("_STORE") != std::string_view::npos) {
            return false;
        }
        if (name.find("_ATOMIC") != std::string_view::npos) {
            return inst.control.mimg.glc != 0; // the old value is returned only with GLC
        }
        return true;
    case Encoding::DS:
        if (name.find("_WRITE") != std::string_view::npos) {
            return false;
        }
        if (name.find("_READ") != std::string_view::npos ||
            name.find("SWIZZLE") != std::string_view::npos ||
            name.find("_RTN_") != std::string_view::npos ||
            name == "DS_APPEND" || name == "DS_CONSUME" || name == "DS_ORDERED_COUNT") {
            return true;
        }
        return false;
    case Encoding::VINTRP:
        return true;
    default:
        return false; // EXP
    }
}

u32 MemoryWordCount(const GcnV2::Inst& inst) noexcept {
    const std::string_view name{inst.name};
    switch (inst.encoding) {
    case Encoding::SMRD:
        // S_MEMTIME is 64-bit; the decoder leaves count at zero for it.
        if (name == "S_MEMTIME") {
            return 2;
        }
        if (name == "S_DCACHE_INV") {
            return 0;
        }
        return inst.control.smrd.count == 0 ? 1 : inst.control.smrd.count;
    case Encoding::MUBUF: {
        const u32 words = inst.control.mubuf.count == 0 ? 1 : inst.control.mubuf.count;
        return words + (inst.control.mubuf.tfe != 0 && name.find("_LOAD") != std::string_view::npos
                            ? 1u
                            : 0u);
    }
    case Encoding::MTBUF: {
        const u32 words = inst.control.mtbuf.count == 0 ? 1 : inst.control.mtbuf.count;
        return words + (inst.control.mtbuf.tfe != 0 &&
                                name.find("_LOAD") != std::string_view::npos
                            ? 1u
                            : 0u);
    }
    case Encoding::MIMG: {
        if (name.find("_STORE") != std::string_view::npos) {
            return 0;
        }
        if (name.find("_ATOMIC") != std::string_view::npos) {
            return inst.control.mimg.glc != 0 ? 1 : 0;
        }
        const u32 dmask = u32(inst.control.mimg.dmask);
        u32 words = u32(std::popcount(dmask));
        if (name.starts_with("IMAGE_GATHER")) {
            words = 4;
        } else if (name.starts_with("IMAGE_GET_LOD")) {
            words = u32(std::popcount(dmask & 3));
        } else if (name.starts_with("IMAGE_GET_RESINFO")) {
            words = u32(std::popcount(dmask & 0xf));
        }
        const bool data_fetch = name.starts_with("IMAGE_SAMPLE") ||
                                name.starts_with("IMAGE_GATHER") ||
                                name.starts_with("IMAGE_LOAD");
        if (inst.control.mimg.tfe != 0 && data_fetch) {
            ++words; // the TFE status dword follows the data
        }
        return words;
    }
    case Encoding::DS: {
        u32 words = WordsOfBytes(DsElementBytes(name, u8(inst.control.ds.size)));
        if (inst.control.ds.dual) {
            words *= 2;
        }
        return words;
    }
    default:
        return Is64BitType(inst.dst[0].type) ? 2 : 1;
    }
}

void CollectWrites(const GcnV2::Inst& inst, std::vector<u32>& out) {
    const auto category = inst.format.inst_category;
    if (category == GcnV2::InstCategory::FlowControl ||
        category == GcnV2::InstCategory::DebugProfile) {
        return;
    }
    if (IsCompare(inst)) {
        if (const auto* dst = CompareDestination(inst); dst != nullptr) {
            AddDestination(*dst, out);
        }
        if (IsCmpx(inst)) {
            AddVar(out, GcnReg::Exec());
        }
        return;
    }
    if (category == GcnV2::InstCategory::VectorMemory ||
        category == GcnV2::InstCategory::ScalarMemory ||
        category == GcnV2::InstCategory::DataShare ||
        category == GcnV2::InstCategory::VectorInterpolation ||
        category == GcnV2::InstCategory::Export) {
        AddMemoryWrites(inst, out);
        return;
    }
    if (category != GcnV2::InstCategory::ScalarALU &&
        category != GcnV2::InstCategory::VectorALU) {
        return;
    }
    for (u32 i = 0; i < GcnV2::MaxDstCount; ++i) {
        if (inst.dst[i].field != OperandField::Undefined &&
            inst.dst[i].type != ScalarType::Undefined) {
            AddDestination(inst.dst[i], out);
        }
    }
    if (WritesScc(inst)) {
        AddVar(out, GcnReg::Scc());
    }
    if (IsSaveExec(inst)) {
        AddVar(out, GcnReg::Exec());
    }
    if (IsCmpx(inst)) {
        AddVar(out, GcnReg::Exec());
    }
}

bool WritesScc(const GcnV2::Inst& inst) {
    const std::string_view name{inst.name};
    if (inst.encoding == Encoding::SOPC) {
        return true;
    }
    if (inst.encoding == Encoding::SOPK) {
        return name.starts_with("S_CMPK_") || name == "S_ADDK_I32";
    }
    if (inst.encoding == Encoding::SOP2) {
        static constexpr std::string_view NoScc[] = {
            "S_MUL_I32", "S_CSELECT_B32", "S_CSELECT_B64", "S_BFM_B32", "S_BFM_B64",
        };
        for (const std::string_view skip : NoScc) {
            if (name == skip) {
                return false;
            }
        }
        return true;
    }
    if (inst.encoding == Encoding::SOP1) {
        static constexpr std::string_view Yes[] = {
            "S_NOT_B32",       "S_NOT_B64",       "S_BCNT1_I32_B32", "S_BCNT1_I32_B64",
            "S_ABS_I32",       "S_AND_SAVEEXEC_B64", "S_OR_SAVEEXEC_B64",
            "S_XOR_SAVEEXEC_B64", "S_ANDN2_SAVEEXEC_B64", "S_ORN2_SAVEEXEC_B64",
            "S_NAND_SAVEEXEC_B64", "S_NOR_SAVEEXEC_B64", "S_XNOR_SAVEEXEC_B64",
        };
        for (const std::string_view yes : Yes) {
            if (name == yes) {
                return true;
            }
        }
        return false;
    }
    return false;
}

void CollectDefinitionBlocks(std::span<const GcnV2::Inst> insts, const Ps4Abi::CfgState& cfg,
                             std::vector<std::vector<u32>>& def_blocks, bool has_exec_lifts) {
    def_blocks.assign(GcnReg::TotalVars, {});
    std::vector<u32> writes;
    const u32 block_count = cfg.BlockCount();
    for (u32 b = 0; b < block_count; ++b) {
        if (!cfg.IsReachable(b)) {
            continue;
        }
        const Ps4Abi::CfgBlockInfo block = cfg.BlockInfo(b);
        for (u32 i = block.begin_index; i <= block.end_index && i < insts.size(); ++i) {
            if (has_exec_lifts) {
                bool is_br = false, skip = false, demote = false, lh = false;
                cfg.QueryExecLift(b, i, is_br, skip, demote, lh);
                if (skip || demote) {
                    continue;
                }
            }
            writes.clear();
            CollectWrites(insts[i], writes);
            for (const u32 var : writes) {
                auto& list = def_blocks[var];
                if (list.empty() || list.back() != b) {
                    list.push_back(b);
                }
            }
        }
    }
}

} // namespace GcnV2::Ir
