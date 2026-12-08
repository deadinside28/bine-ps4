// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2, step 4: symbolic provenance of a descriptor dword. The planner walks
// the SSA def-use chain from a V#/T#/S# dword back to user data: an entry SGPR is a user-data
// root, an S_LOAD* (or S_BUFFER_LOAD*) adds the table offset, and copy/bitcast/lo/hi/phi pass
// the origin through. Anything the chain cannot resolve (a VGPR, a register-relative offset, a
// computed descriptor) is reported as dynamic with a reason, never as a fake zero.
#pragma once

#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "shader/v2/ps4_core_proxy.h"

namespace GcnV2::Plan {

enum class RefKind : u8 {
    None,
    UserData,
    Immediate,
    Dynamic,
};

enum class DynamicReason : u8 {
    None,
    Vgpr,      ///< descriptor dword lives in a vector register (bindless table lane)
    Offset,    ///< traced root, but the offset comes from a runtime value
    Phi,       ///< the phi inputs disagree
    Partial,   ///< some dwords of one descriptor are not traceable
    Missing,   ///< an undefined operand or an unsupported producer
    NonLinear, ///< arithmetic on the descriptor dword that is not a known post operation
    Chain,     ///< a descriptor loaded from a buffer: the reference needs the parent V#
};

/// Recognized rewrites of S# dword 0 (the sampler word the game edits before sampling). They
/// come from the same descriptor location and change only sampler state, so the planner may
/// merge both arms of the select into one resource.
enum SamplerEdit : u32 {
    SamplerEditNone = 0,
    SamplerEditAnisoOffAtLod0 = 1u << 0, ///< s_and 0xfffff1ff (max anisotropy cleared)
    SamplerEditClampWrap = 1u << 1,      ///< s_and 0xfffffe00 (clamp xyz forced to wrap)
    SamplerEditClampLastTexel = 1u << 2, ///< ... then s_or 0x12 (clamp xy to the last texel)
    SamplerEditClearAniso = 1u << 3,     ///< s_and 0xfff8f1ff (ratio and threshold cleared)
};

const char* DynamicReasonName(DynamicReason reason) noexcept;

struct Origin {
    RefKind kind = RefKind::None;
    u32 root = 0;   ///< user-data scalar register index of dword 0
    u32 offset = 0; ///< byte offset from that root
    u64 value = 0;  ///< the bits of an immediate dword (zero for a user-data reference)
    u32 modified = 0; ///< number of and/or post operations applied to the descriptor
    u64 patch = 0;    ///< hash of those operations, so different masks do not compare equal
    u32 sampler_edits = 0; ///< SamplerEdit bits seen in the chain (S# dword 0 rewrites)
    u32 benign_ops = 0;    ///< of `modified`, how many are recognized sampler edits
    bool table = false; ///< root is a constant-table pointer, not a direct user-data SGPR
    bool nested_table = false; ///< 2nd-level SRT: *(*(ud[root] + ptr_offset) + offset)
    u32 ptr_offset = 0;        ///< byte offset in SRT1 of the 64-bit SRT2 pointer
    DynamicReason reason = DynamicReason::None;

    [[nodiscard]] bool operator==(const Origin& other) const noexcept {
        return kind == other.kind && root == other.root && offset == other.offset &&
               value == other.value && modified == other.modified && patch == other.patch &&
               sampler_edits == other.sampler_edits && benign_ops == other.benign_ops &&
               table == other.table && nested_table == other.nested_table &&
               ptr_offset == other.ptr_offset && reason == other.reason;
    }
};

/// Resolves descriptor dwords for one program. The tracer memoizes per value and breaks phi
/// cycles by treating a value already on the current path as non-linear.
class Tracer {
public:
    explicit Tracer(const Ps4Abi::IrProgram& program)
        : program{program}, memo(program.ValueCount()), state(program.ValueCount(), 0),
          predecessors(program.BlockCount()) {
        // Phi incoming slots exist for every CFG block; only real predecessors carry a value.
        // FinishPhis fills the other slots with a shared Undef, which must not be traced.
        const u32 block_count = program.BlockCount();
        for (u32 b = 0; b < block_count; ++b) {
            const Ps4Abi::IrBlockInfo block = program.Block(b);
            for (const u32 cfg_target : program.BlockSuccs(b)) {
                const u32 target = program.BlockOfCfg(cfg_target);
                if (target == Ps4Abi::NoBlock || target >= predecessors.size()) {
                    continue;
                }
                std::vector<u32>& list = predecessors[target];
                if (std::find(list.begin(), list.end(), block.cfg_block) == list.end()) {
                    list.push_back(block.cfg_block);
                }
            }
        }
    }

    [[nodiscard]] Origin Trace(u32 value);

    /// Traces `count` consecutive arguments making one descriptor. `ok` is false when any dword
    /// is dynamic or missing; `details` (optional) receives the origin of every dword, because a
    /// descriptor assembled from separate S_LOADs has no single contiguous range.
    [[nodiscard]] Origin TraceDwords(std::span<const u32> args, u32 first, u32 count, bool& ok,
                                     std::vector<Origin>* details = nullptr);

private:
    [[nodiscard]] Origin TraceImpl(u32 value);
    /// Resolves ReadLane(vector, constant) by walking a WriteLane chain back to the written
    /// operand. A vector that was not built this way has no known lane contents.
    [[nodiscard]] Origin TraceLane(u32 value, u32 lane, u32 depth);
    [[nodiscard]] Origin TraceLaneImpl(u32 value, u32 lane, u32 depth);
    [[nodiscard]] Origin Combine(const Origin& first, const Origin& next, bool& ok) const;
    [[nodiscard]] static Origin Dynamic(DynamicReason reason);

    const Ps4Abi::IrProgram& program;
    std::vector<Origin> memo;
    std::vector<u8> state; ///< 0 unseen, 1 on the current path, 2 done
    std::vector<std::vector<u32>> predecessors; ///< per IR block, CFG block ids
    std::unordered_map<u64, Origin> lane_memo;
    std::unordered_set<u64> lane_visiting;
};

} // namespace GcnV2::Plan
