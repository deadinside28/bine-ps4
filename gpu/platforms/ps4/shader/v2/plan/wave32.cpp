// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "shader/v2/plan/wave32.h"

#include <array>
#include <optional>

#include "shader/v2/decode/gcn_register_model.h"
#include "platform/ps4_core_api.h"

namespace GcnV2::Plan {

bool RequiresWave64(const Ps4Abi::IrProgram& program, const Plan& plan,
                    Spirv::Stage stage) noexcept {
    const BineShaderIrStats stats = program.Stats();
    if (stats.order_fallback != 0 || stats.memory_unsupported != 0 ||
        stats.alu_unsupported != 0) {
        return true;
    }
    if (plan.swizzle_nodes != 0 || plan.gds_uses != 0) {
        return true;
    }
    // Tessellation stages use LDS as the hardware patch/factor ring lowered per-invocation or
    // per-patch by the backend; compute and other non-tessellation stages using shared memory
    // may rely on implicit 64-lane lockstep or wave-sized workgroup reductions.
    const bool tess_lds = stage == Spirv::Stage::Local || stage == Spirv::Stage::Hull ||
                          stage == Spirv::Stage::Domain;
    if (!tess_lds && plan.shared_uses != 0) {
        return true;
    }

    // BB_V2_AUTO_WAVE32_LOCAL: a vertex/fragment program's EXEC and VCC masks are per-lane
    // predicates. Every mask the IR builds from a compare is an OpGroupNonUniformBallot of that
    // subgroup's lanes, and each consumer tests the lane's own bit, so a 32-lane subgroup sees
    // exactly its 32 lanes' predicates. Splitting a guest wave into two subgroups changes no
    // per-lane result of a read-only program whose only wave-wide effect is its exports. A
    // cross-lane value exchange, a shared-memory lockstep or a lane count still needs the guest
    // 64-lane wave, as do tessellation/geometry (their patches and rings are wave-sized) and
    // compute.
    const bool local = (stage == Spirv::Stage::Fragment || stage == Spirv::Stage::Vertex) &&
                       bb_env_on("BB_V2_AUTO_WAVE32_LOCAL") != 0;
    // A compare builds a mask through LaneMask+And+Ballot (vopc.cpp). Splitting the guest wave
    // in two makes each 32-lane subgroup its own wave with its own SGPRs, so a mask is only
    // per-lane when every reader tests this lane's bit. A scalar consumer — a mask count
    // (S_BCNT1/S_FF1), a save/restore of the mask (S_AND/OR with EXEC), a phi carrying a mask —
    // would see a different set of lanes per subgroup; those keep Wave64.
    const u32 value_count = program.ValueCount();
    const u32 block_count = program.BlockCount();
    const u32 mem_count = program.MemCount();
    Ps4Abi::IrUses mask_uses;
    bool mask_uses_built = false;
    const auto mask_is_local = [&](u32 id) {
        if (id == Ps4Abi::NoValue || id >= value_count) {
            return false;
        }
        if (!mask_uses_built) {
            mask_uses.Rebuild(program);
            mask_uses_built = true;
        }
        std::vector<u8> visited(value_count, 0);
        std::vector<u32> worklist;
        visited[id] = 1;
        worklist.push_back(id);
        while (!worklist.empty()) {
            const u32 cur = worklist.back();
            worklist.pop_back();
            for (const Ps4Abi::IrUse& use : mask_uses.UsesOf(cur)) {
                if (use.kind != Ps4Abi::UseKind::Inst || use.block >= block_count) {
                    return false;
                }
                const Ps4Abi::IrBlockInfo blk = program.Block(use.block);
                if (use.index >= blk.inst_count) {
                    return false;
                }
                const Ps4Abi::InstInfo user = program.Inst(use.block, use.index);
                switch (user.op) {
                case Ps4Abi::Op::LaneSelect:
                case Ps4Abi::Op::LaneMask:
                case Ps4Abi::Op::LaneRegionBegin:
                case Ps4Abi::Op::LaneRegionEnd:
                    break;
                case Ps4Abi::Op::And:
                case Ps4Abi::Op::Or:
                case Ps4Abi::Op::Xor:
                case Ps4Abi::Op::Not:
                case Ps4Abi::Op::Copy:
                case Ps4Abi::Op::QuadMask:
                case Ps4Abi::Op::Select: {
                    if (user.op == Ps4Abi::Op::Select && use.arg == 0) {
                        return false;
                    }
                    if (user.result == Ps4Abi::NoValue || user.result >= value_count) {
                        return false;
                    }
                    if (!visited[user.result]) {
                        visited[user.result] = 1;
                        worklist.push_back(user.result);
                    }
                    break;
                }
                case Ps4Abi::Op::Lo32:
                case Ps4Abi::Op::Hi32: {
                    if (user.result == Ps4Abi::NoValue || user.result >= value_count) {
                        return false;
                    }
                    const bool want_lo = user.op == Ps4Abi::Op::Lo32;
                    for (const Ps4Abi::IrUse& hu : mask_uses.UsesOf(user.result)) {
                        if (hu.kind != Ps4Abi::UseKind::Inst || hu.block >= block_count) {
                            return false;
                        }
                        const Ps4Abi::IrBlockInfo hblk = program.Block(hu.block);
                        if (hu.index >= hblk.inst_count) {
                            return false;
                        }
                        const Ps4Abi::InstInfo m = program.Inst(hu.block, hu.index);
                        const auto m_args = program.Args(m);
                        if (m.op != Ps4Abi::Op::Make64 || m_args.size() != 2 ||
                            hu.arg != (want_lo ? 0u : 1u) || m.result == Ps4Abi::NoValue ||
                            m.result >= value_count) {
                            return false;
                        }
                        const u32 other_id = m_args[want_lo ? 1u : 0u];
                        if (other_id >= value_count) {
                            return false;
                        }
                        const Ps4Abi::ValueInfo ov = program.Value(other_id);
                        if (ov.kind != Ps4Abi::ValueKind::Inst || ov.block >= block_count) {
                            return false;
                        }
                        const Ps4Abi::IrBlockInfo oblk = program.Block(ov.block);
                        if (ov.index >= oblk.inst_count) {
                            return false;
                        }
                        const Ps4Abi::InstInfo other = program.Inst(ov.block, ov.index);
                        const auto o_args = program.Args(other);
                        if (other.op != (want_lo ? Ps4Abi::Op::Hi32 : Ps4Abi::Op::Lo32) ||
                            o_args.size() != 1 || o_args[0] != cur) {
                            return false;
                        }
                        if (!visited[m.result]) {
                            visited[m.result] = 1;
                            worklist.push_back(m.result);
                        }
                    }
                    break;
                }
                case Ps4Abi::Op::ICmp:
                    // Dead SCC nonzero check emitted by S_AND/OR/NOR/XOR/NOT_B64 when SCC is unused.
                    if (user.result == Ps4Abi::NoValue || mask_uses.HasUses(user.result)) {
                        return false;
                    }
                    break;
                default:
                    if (!Ps4Abi::IsMemoryOp(user.op) || user.imm >= mem_count) {
                        return false;
                    }
                    {
                        const Ps4Abi::MemInfo umem = program.Mem(user.imm);
                        if (umem.exec_arg == Ps4Abi::NoArg || use.arg != umem.exec_arg) {
                            return false;
                        }
                    }
                    break;
                }
            }
        }
        return true;
    };

    if (!local) {
        for (u32 id = 0; id < value_count; ++id) {
            const Ps4Abi::ValueInfo value = program.Value(id);
            if (value.var == Ps4Abi::NoVar) {
                continue;
            }
            if (Ir::GcnReg::IsExec(u16(value.var)) && value.kind != Ps4Abi::ValueKind::Entry) {
                return true;
            }
        }
    } else {
        for (u32 id = 0; id < value_count; ++id) {
            const Ps4Abi::ValueInfo value = program.Value(id);
            if (value.var == Ps4Abi::NoVar) {
                continue;
            }
            if (Ir::GcnReg::IsExec(u16(value.var)) && value.kind != Ps4Abi::ValueKind::Entry &&
                !mask_is_local(id)) {
                return true;
            }
        }
    }

    for (u32 b = 0; b < block_count; ++b) {
        const Ps4Abi::IrBlockInfo block = program.Block(b);
        if (block.divergent && !local) {
            return true;
        }
        for (u32 phi_idx = 0; phi_idx < block.phi_count; ++phi_idx) {
            const Ps4Abi::PhiInfo phi = program.Phi(b, phi_idx);
            if (phi.var != Ps4Abi::NoVar && Ir::GcnReg::IsExec(u16(phi.var))) {
                return true;
            }
        }
        switch (block.cond) {
        case Ps4Abi::BranchCond::Vccz:
        case Ps4Abi::BranchCond::Vccnz:
        case Ps4Abi::BranchCond::Execz:
        case Ps4Abi::BranchCond::Execnz:
        case Ps4Abi::BranchCond::Indirect:
            return true;
        default:
            break;
        }
        for (u32 inst_idx = 0; inst_idx < block.inst_count; ++inst_idx) {
            const Ps4Abi::InstInfo inst = program.Inst(b, inst_idx);
            switch (inst.op) {
            case Ps4Abi::Op::Ballot:
                if (!local || !mask_is_local(inst.result)) {
                    return true;
                }
                break;
            case Ps4Abi::Op::LaneSelect:
            case Ps4Abi::Op::LaneMask:
            case Ps4Abi::Op::LaneRegionBegin:
            case Ps4Abi::Op::LaneRegionEnd:
                if (!local) {
                    return true;
                }
                break;
            case Ps4Abi::Op::QuadMask:
                if (!local || !mask_is_local(inst.result)) {
                    return true;
                }
                break;
            case Ps4Abi::Op::ReadLane:
            case Ps4Abi::Op::ReadFirstLane:
            case Ps4Abi::Op::WriteLane:
            case Ps4Abi::Op::Mbcnt:
            case Ps4Abi::Op::DataAppend:
            case Ps4Abi::Op::DataConsume:
            case Ps4Abi::Op::Opaque:
                return true;
            case Ps4Abi::Op::Barrier:
                if (stage == Spirv::Stage::Compute) {
                    return true;
                }
                break;
            default:
                break;
            }
            const bool is_mem = Ps4Abi::IsMemoryOp(inst.op);
            if (is_mem && inst.imm >= mem_count) {
                return true;
            }
            std::optional<Ps4Abi::MemInfo> mem_storage;
            if (is_mem) {
                mem_storage = program.Mem(inst.imm);
            }
            const Ps4Abi::MemInfo* mem = mem_storage ? &*mem_storage : nullptr;
            const auto args = program.Args(inst);
            for (u32 arg_idx = 0; arg_idx < args.size(); ++arg_idx) {
                const u32 arg_id = args[arg_idx];
                if (arg_id >= value_count) {
                    continue;
                }
                const Ps4Abi::ValueInfo arg_val = program.Value(arg_id);
                if (arg_val.var == Ps4Abi::NoVar) {
                    continue;
                }
                if (Ir::GcnReg::IsExec(u16(arg_val.var))) {
                    const bool uniform_export_vm =
                        mem != nullptr && mem->kind == Ps4Abi::MemKind::Export &&
                        !block.divergent && arg_idx == mem->exec_arg &&
                        arg_val.kind == Ps4Abi::ValueKind::Entry;
                    const bool is_mem_exec = mem != nullptr && arg_idx == mem->exec_arg;
                    const bool lane_mask_op =
                        inst.op == Ps4Abi::Op::Ballot || inst.op == Ps4Abi::Op::LaneSelect ||
                        inst.op == Ps4Abi::Op::LaneMask ||
                        inst.op == Ps4Abi::Op::LaneRegionBegin ||
                        inst.op == Ps4Abi::Op::LaneRegionEnd ||
                        ((inst.op == Ps4Abi::Op::QuadMask || inst.op == Ps4Abi::Op::And ||
                          inst.op == Ps4Abi::Op::Or || inst.op == Ps4Abi::Op::Xor ||
                          inst.op == Ps4Abi::Op::Not || inst.op == Ps4Abi::Op::Copy ||
                          (inst.op == Ps4Abi::Op::Select && arg_idx != 0)) &&
                         mask_is_local(inst.result));
                    if (!uniform_export_vm && !(local && (is_mem_exec || lane_mask_op))) {
                        return true;
                    }
                }
            }
            if (mem != nullptr) {
                if (mem->exec_arg != Ps4Abi::NoArg &&
                    (mem->kind != Ps4Abi::MemKind::Export || block.divergent) && !local) {
                    return true;
                }
                switch (mem->kind) {
                case Ps4Abi::MemKind::Swizzle:
                case Ps4Abi::MemKind::DataAppend:
                case Ps4Abi::MemKind::DataConsume:
                case Ps4Abi::MemKind::Clock:
                    return true;
                case Ps4Abi::MemKind::SharedLoad:
                case Ps4Abi::MemKind::SharedStore:
                case Ps4Abi::MemKind::SharedAtomic:
                    if (!tess_lds) {
                        return true;
                    }
                    break;
                default:
                    break;
                }
            }
        }
    }

    if (stage == Spirv::Stage::Fragment && bb_env_on("BB_V2_AUTO_WAVE32_SELECTIVE") != 0) {
        bool has_lifted_branch = false;
        for (u32 b = 0; b < block_count; ++b) {
            const Ps4Abi::IrBlockInfo block = program.Block(b);
            if (block.cond == Ps4Abi::BranchCond::LaneTrue ||
                block.cond == Ps4Abi::BranchCond::LaneFalse) {
                has_lifted_branch = true;
                break;
            }
        }
        if (!has_lifted_branch && plan.export_nodes < 4 && stats.machine_instructions < 256) {
            std::array<u64, 4> vgpr_mask{};
            u32 distinct_vgprs = 0;
            for (u32 id = 0; id < value_count; ++id) {
                const Ps4Abi::ValueInfo val = program.Value(id);
                if (val.var == Ps4Abi::NoVar) {
                    continue;
                }
                if (Ir::GcnReg::IsVgpr(u16(val.var))) {
                    const u16 vindex = Ir::GcnReg::VgprIndex(u16(val.var));
                    if (vindex < 256) {
                        const u64 bit = u64{1} << (vindex & 63u);
                        u64& word = vgpr_mask[vindex >> 6];
                        if ((word & bit) == 0) {
                            word |= bit;
                            ++distinct_vgprs;
                        }
                    }
                }
            }
            if (distinct_vgprs < 24) {
                return true;
            }
        }
    }

    return false;
}

u32 ComputeWaveScratchBytes(const Ps4Abi::IrProgram& program, const Plan& plan,
                            u32 subgroup_size, u32 threads) noexcept {
    if (subgroup_size != 32u || threads == 0u) {
        return 0u;
    }
    const bool cond_sync = !bb_env_off("BB_V2_COND_WAVE_SYNC");
    const bool fast_ballot = !bb_env_off("BB_V2_FAST_SPLIT_BALLOT");
    bool needs_shuffle = plan.swizzle_nodes != 0 || plan.gds_uses != 0;
    bool needs_ballot = plan.gds_uses != 0;
    const u32 value_count = program.ValueCount();
    const u32 block_count = program.BlockCount();
    const u32 mem_count = program.MemCount();
    for (u32 b = 0; b < block_count; ++b) {
        const Ps4Abi::IrBlockInfo block = program.Block(b);
        for (u32 inst_idx = 0; inst_idx < block.inst_count; ++inst_idx) {
            const Ps4Abi::InstInfo inst = program.Inst(b, inst_idx);
            switch (inst.op) {
            case Ps4Abi::Op::ReadLane:
            case Ps4Abi::Op::ReadFirstLane:
                needs_shuffle = true;
                break;
            case Ps4Abi::Op::DataAppend:
            case Ps4Abi::Op::DataConsume:
                needs_shuffle = true;
                needs_ballot = true;
                break;
            case Ps4Abi::Op::Ballot: {
                const auto args = program.Args(inst);
                bool is_const = false;
                if (!args.empty() && args[0] < value_count) {
                    const Ps4Abi::ValueInfo val = program.Value(args[0]);
                    if (val.kind == Ps4Abi::ValueKind::Inst && val.block < block_count) {
                        const Ps4Abi::IrBlockInfo dblk = program.Block(val.block);
                        if (val.index < dblk.inst_count &&
                            program.Inst(val.block, val.index).op == Ps4Abi::Op::Const) {
                            is_const = true;
                        }
                    }
                }
                if (!is_const) {
                    needs_ballot = true;
                }
                break;
            }
            default:
                if (Ps4Abi::IsMemoryOp(inst.op) && inst.imm < mem_count) {
                    const Ps4Abi::MemInfo mem = program.Mem(inst.imm);
                    if (mem.kind == Ps4Abi::MemKind::Swizzle) {
                        needs_shuffle = true;
                    } else if (mem.kind == Ps4Abi::MemKind::DataAppend ||
                               mem.kind == Ps4Abi::MemKind::DataConsume) {
                        needs_shuffle = true;
                        needs_ballot = true;
                    }
                }
                break;
            }
        }
    }
    if (cond_sync && !needs_shuffle && !needs_ballot) {
        return 0u;
    }
    const u32 waves = (threads + 63u) / 64u;
    const u32 phase_dwords = threads > 32u ? waves : 0u;
    const u32 ballot_dwords = (needs_ballot && fast_ballot) ? (waves * 6u) : 0u;
    const bool scratch_needed = cond_sync ? (needs_shuffle || (needs_ballot && !fast_ballot))
                                          : true;
    const u32 scratch_dwords = scratch_needed ? ((threads + 63u) & ~63u) : 0u;
    return (phase_dwords + ballot_dwords + scratch_dwords) * 4u;
}

} // namespace GcnV2::Plan
