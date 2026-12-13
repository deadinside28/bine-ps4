// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "platform/ps4_core_api.h"

#include "shader/v2/spirv/ps4_spirv_emitter.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "shader/abi_v2/bindings.h"
#include "shader/abi_v2/bindless.h"
#include "shader/abi_v2/mod_params.h"
#include "shader/abi_v2/ready_gpu_prep.h"
#include "shader/abi_v2/spec_constants.h"
#include "shader/runtime_info.h"
#include "shader/v2/decode/gcn_register_model.h"
#include "shader/v2/plan/plan.h"
#include "shader/v2/ps4_core_proxy.h"
#include "shader/v2/spirv/spirv.h"

namespace GcnV2::Spirv {

namespace {

struct DynamicFsSpecMrtHelperIds {
    u32 fallback_fn_id = 0u;
    u32 word_fn_id = 0u;
    u32 entry_label_id = 0u;
    u32 sentinel_select_res_id = 0u;
    u32 cond_id = 0u;
    u32 fast_word_id = 0u;
};

struct DynamicFsSpecContextState {
    bool enabled = false;
    bool gpu_flat_prep = false;
    bool is_fragment = false;
    u32 active_mrt_mask = 0u;
    u32 push_var_id = 0u;
    u32 draw_member_const_id = 0u;
    u32 masked_row_fn_id = 0u;
    u32 masked_row_raw_load_id = 0u;
    u32 raw_push_fn_id = 0u;
    u32 raw_push_load_id = 0u;
    std::array<DynamicFsSpecMrtHelperIds, ::Shader::MaxColorBuffers> mrts{};
    std::array<u32, ::Shader::AbiV2::SpecConstantCount> main_u32_ids{};
    std::array<u32, ::Shader::AbiV2::SpecConstantCount> main_bool_ids{};
    std::array<u32, ::Shader::AbiV2::SpecConstantCount> main_s32_ids{};
};

std::mutex g_dyn_fs_ctx_mutex;
std::vector<std::pair<const Ps4SpirvContext*, DynamicFsSpecContextState>> g_dyn_fs_ctxs;

void RegisterDynamicFsSpecContext(const Ps4SpirvContext* ctx,
                                  const DynamicFsSpecContextState& state) {
    std::lock_guard lock{g_dyn_fs_ctx_mutex};
    for (auto& [k, v] : g_dyn_fs_ctxs) {
        if (k == ctx) {
            v = state;
            return;
        }
    }
    g_dyn_fs_ctxs.emplace_back(ctx, state);
}

void UnregisterDynamicFsSpecContext(const Ps4SpirvContext* ctx) noexcept {
    std::lock_guard lock{g_dyn_fs_ctx_mutex};
    for (std::size_t i = 0; i < g_dyn_fs_ctxs.size(); ++i) {
        if (g_dyn_fs_ctxs[i].first == ctx) {
            g_dyn_fs_ctxs[i] = g_dyn_fs_ctxs.back();
            g_dyn_fs_ctxs.pop_back();
            return;
        }
    }
}

[[nodiscard]] bool GetDynamicFsSpecContext(const Ps4SpirvContext* ctx,
                                           DynamicFsSpecContextState& out) noexcept {
    std::lock_guard lock{g_dyn_fs_ctx_mutex};
    for (const auto& [k, v] : g_dyn_fs_ctxs) {
        if (k == ctx) {
            out = v;
            return true;
        }
    }
    return false;
}

template <typename Fn>
void UpdateDynamicFsSpecContext(const Ps4SpirvContext* ctx, Fn&& fn) {
    std::lock_guard lock{g_dyn_fs_ctx_mutex};
    for (auto& [k, v] : g_dyn_fs_ctxs) {
        if (k == ctx) {
            fn(v);
            return;
        }
    }
}

struct DynamicFsSpecContextGuard {
    const Ps4SpirvContext* ctx = nullptr;
    ~DynamicFsSpecContextGuard() {
        if (ctx != nullptr) {
            UnregisterDynamicFsSpecContext(ctx);
        }
    }
};

[[nodiscard]] u32 ComputeFragmentColorExportMask(const Ir::Program& program) noexcept {
    u32 mask = 0u;
    const u32 mem_count = program.MemCount();
    for (u32 i = 0; i < mem_count; ++i) {
        const Ir::MemInfo mem = program.Mem(i);
        if (mem.kind == Ir::MemKind::Export && mem.exp_target < ::Shader::MaxColorBuffers) {
            mask |= (1u << u32(mem.exp_target));
        }
    }
    return mask;
}

[[nodiscard]] constexpr u32 MrtIndexOfColorSpecId(u32 spec_id) noexcept {
    if (spec_id < ::Shader::AbiV2::ColorExportFormatBase) {
        return (spec_id - ::Shader::AbiV2::ColorSwizzleBase) / 4u;
    }
    if (spec_id < ::Shader::AbiV2::ColorConversionBase) {
        return spec_id - ::Shader::AbiV2::ColorExportFormatBase;
    }
    if (spec_id < ::Shader::AbiV2::ColorSelfScaleBase) {
        return spec_id - ::Shader::AbiV2::ColorConversionBase;
    }
    return spec_id - ::Shader::AbiV2::ColorSelfScaleBase;
}

[[nodiscard]] constexpr std::pair<u32, u32> BitSliceOfColorSpecId(u32 spec_id) noexcept {
    if (spec_id < ::Shader::AbiV2::ColorExportFormatBase) {
        const u32 comp = (spec_id - ::Shader::AbiV2::ColorSwizzleBase) % 4u;
        return {comp * 4u, 4u};
    }
    if (spec_id < ::Shader::AbiV2::ColorConversionBase) {
        return {16u, 5u};
    }
    if (spec_id < ::Shader::AbiV2::ColorSelfScaleBase) {
        return {21u, 4u};
    }
    return {25u, 1u};
}

// Visits only true input <id> operands of an instruction inside an OpFunction body,
// never ResultType, ResultId, or literal immediate operands.
template <typename Callback>
void ForEachFunctionInstIdOperand(std::vector<u32>& words, std::size_t i, u32 wc, u32 op_raw,
                                  Callback&& cb) {
    const auto op = static_cast<spv::Op>(op_raw);
    switch (op) {
    case spv::Op::OpFunction:
    case spv::Op::OpFunctionParameter:
    case spv::Op::OpFunctionEnd:
    case spv::Op::OpLabel:
    case spv::Op::OpKill:
    case spv::Op::OpReturn:
    case spv::Op::OpUnreachable:
    case spv::Op::OpNoLine:
    case spv::Op::OpDemoteToHelperInvocation:
    case spv::Op::OpTerminateInvocation:
        return;
    case spv::Op::OpLine:
        if (wc >= 2u) {
            cb(words[i + 1u]);
        }
        return;
    case spv::Op::OpVariable:
        if (wc >= 5u) {
            cb(words[i + 4u]);
        }
        return;
    case spv::Op::OpLoad:
        if (wc >= 4u) {
            cb(words[i + 3u]);
        }
        return;
    case spv::Op::OpStore:
        if (wc >= 3u) {
            cb(words[i + 1u]);
            cb(words[i + 2u]);
        }
        return;
    case spv::Op::OpCopyMemory:
        if (wc >= 3u) {
            cb(words[i + 1u]);
            cb(words[i + 2u]);
        }
        return;
    case spv::Op::OpCopyMemorySized:
        if (wc >= 4u) {
            cb(words[i + 1u]);
            cb(words[i + 2u]);
            cb(words[i + 3u]);
        }
        return;
    case spv::Op::OpExtInst:
        for (u32 k = 5u; k < wc; ++k) {
            cb(words[i + k]);
        }
        return;
    case spv::Op::OpVectorShuffle:
    case spv::Op::OpCompositeInsert:
        if (wc >= 5u) {
            cb(words[i + 3u]);
            cb(words[i + 4u]);
        }
        return;
    case spv::Op::OpCompositeExtract:
        if (wc >= 4u) {
            cb(words[i + 3u]);
        }
        return;
    case spv::Op::OpSelectionMerge:
        if (wc >= 2u) {
            cb(words[i + 1u]);
        }
        return;
    case spv::Op::OpLoopMerge:
        if (wc >= 3u) {
            cb(words[i + 1u]);
            cb(words[i + 2u]);
        }
        return;
    case spv::Op::OpBranch:
    case spv::Op::OpReturnValue:
        if (wc >= 2u) {
            cb(words[i + 1u]);
        }
        return;
    case spv::Op::OpBranchConditional:
        if (wc >= 4u) {
            cb(words[i + 1u]);
            cb(words[i + 2u]);
            cb(words[i + 3u]);
        }
        return;
    case spv::Op::OpPhi:
        for (u32 k = 3u; k < wc; k += 2u) {
            cb(words[i + k]);
        }
        return;
    case spv::Op::OpSwitch:
        if (wc >= 3u) {
            cb(words[i + 1u]);
            cb(words[i + 2u]);
            for (u32 k = 4u; k < wc; k += 2u) {
                cb(words[i + k]);
            }
        }
        return;
    case spv::Op::OpImageWrite:
        if (wc >= 4u) {
            cb(words[i + 1u]);
            cb(words[i + 2u]);
            cb(words[i + 3u]);
            for (u32 k = 5u; k < wc; ++k) {
                cb(words[i + k]);
            }
        }
        return;
    case spv::Op::OpImageSampleImplicitLod:
    case spv::Op::OpImageSampleExplicitLod:
    case spv::Op::OpImageFetch:
    case spv::Op::OpImageRead:
        if (wc >= 5u) {
            cb(words[i + 3u]);
            cb(words[i + 4u]);
            for (u32 k = 6u; k < wc; ++k) {
                cb(words[i + k]);
            }
        }
        return;
    case spv::Op::OpImageSampleDrefImplicitLod:
    case spv::Op::OpImageSampleDrefExplicitLod:
    case spv::Op::OpImageGather:
    case spv::Op::OpImageDrefGather:
        if (wc >= 6u) {
            cb(words[i + 3u]);
            cb(words[i + 4u]);
            cb(words[i + 5u]);
            for (u32 k = 7u; k < wc; ++k) {
                cb(words[i + k]);
            }
        }
        return;
    case spv::Op::OpMemoryBarrier:
        if (wc >= 3u) {
            cb(words[i + 1u]);
            cb(words[i + 2u]);
        }
        return;
    case spv::Op::OpControlBarrier:
        if (wc >= 4u) {
            cb(words[i + 1u]);
            cb(words[i + 2u]);
            cb(words[i + 3u]);
        }
        return;
    case spv::Op::OpAtomicStore:
        for (u32 k = 1u; k < wc; ++k) {
            cb(words[i + k]);
        }
        return;
    case spv::Op::OpGroupNonUniformIAdd:
    case spv::Op::OpGroupNonUniformFAdd:
    case spv::Op::OpGroupNonUniformIMul:
    case spv::Op::OpGroupNonUniformFMul:
    case spv::Op::OpGroupNonUniformSMin:
    case spv::Op::OpGroupNonUniformUMin:
    case spv::Op::OpGroupNonUniformFMin:
    case spv::Op::OpGroupNonUniformSMax:
    case spv::Op::OpGroupNonUniformUMax:
    case spv::Op::OpGroupNonUniformFMax:
    case spv::Op::OpGroupNonUniformBitwiseAnd:
    case spv::Op::OpGroupNonUniformBitwiseOr:
    case spv::Op::OpGroupNonUniformBitwiseXor:
    case spv::Op::OpGroupNonUniformLogicalAnd:
    case spv::Op::OpGroupNonUniformLogicalOr:
    case spv::Op::OpGroupNonUniformLogicalXor:
        if (wc >= 6u) {
            cb(words[i + 3u]);
            for (u32 k = 5u; k < wc; ++k) {
                cb(words[i + k]);
            }
        }
        return;
    default:
        // Standard value-producing SPIR-V instructions: [op|wc, ResultType, ResultId, Operands...]
        for (u32 k = 3u; k < wc; ++k) {
            cb(words[i + k]);
        }
        return;
    }
}

void PostProcessDynamicColorSpecSpirv(std::vector<u32>& words,
                                      const DynamicFsSpecContextState& state) {
    if (!state.enabled || words.size() <= 5u) {
        return;
    }
    const auto spv_op = [](spv::Op op, u32 wc) noexcept {
        return (wc << 16) | static_cast<u32>(op);
    };

    // 1. Non-multidraw single-stage Ready draws: mask bits [18..31] off draw_id loads.
    if (state.gpu_flat_prep && state.masked_row_fn_id != 0u && state.push_var_id != 0u &&
        state.draw_member_const_id != 0u) {
        std::vector<u32> draw_id_acs;
        std::size_t i = 5u;
        while (i < words.size()) {
            const u32 wc = words[i] >> 16;
            const u32 op = words[i] & 0xFFFFu;
            if (wc == 0u || i + wc > words.size()) {
                break;
            }
            if (op == static_cast<u32>(spv::Op::OpAccessChain) && wc == 5u &&
                words[i + 3u] == state.push_var_id &&
                words[i + 4u] == state.draw_member_const_id) {
                draw_id_acs.push_back(words[i + 2u]);
            }
            i += wc;
        }
        if (!draw_id_acs.empty()) {
            const auto is_ac = [&](u32 id) noexcept {
                for (const u32 ac : draw_id_acs) {
                    if (ac == id) {
                        return true;
                    }
                }
                return false;
            };
            i = 5u;
            while (i < words.size()) {
                const u32 wc = words[i] >> 16;
                const u32 op = words[i] & 0xFFFFu;
                if (wc == 0u || i + wc > words.size()) {
                    break;
                }
                if (op == static_cast<u32>(spv::Op::OpLoad) && wc == 4u) {
                    const u32 res_id = words[i + 2u];
                    const u32 ptr_id = words[i + 3u];
                    if (is_ac(ptr_id) && res_id != state.masked_row_raw_load_id &&
                        res_id != state.raw_push_load_id) {
                        words[i] = spv_op(spv::Op::OpFunctionCall, 4u);
                        words[i + 3u] = state.masked_row_fn_id;
                    }
                }
                i += wc;
            }
        }
    }

    if (!state.is_fragment) {
        return;
    }

    u32 bound = words[3];
    u32 t_bool = 0u;
    u32 t_u32 = 0u;
    u32 t_i32 = 0u;
    u32 entry_fn_id = 0u;
    std::vector<std::pair<u32, u32>> spec_id_map; // (result_id, spec_id 0..55)
    std::vector<std::pair<u32, u32>> spec_type_map;

    // 2. Strip OpDecorate SpecId 0..55 and convert OpSpecConstant* -> OpConstant*.
    {
        std::vector<u32> stripped;
        stripped.reserve(words.size() + 128u);
        for (std::size_t h = 0; h < 5u; ++h) {
            stripped.push_back(words[h]);
        }
        std::size_t i = 5u;
        while (i < words.size()) {
            const u32 wc = words[i] >> 16;
            const u32 op = words[i] & 0xFFFFu;
            if (wc == 0u || i + wc > words.size()) {
                return;
            }
            if (op == static_cast<u32>(spv::Op::OpEntryPoint) && wc >= 3u &&
                words[i + 1u] == static_cast<u32>(spv::ExecutionModel::Fragment) &&
                entry_fn_id == 0u) {
                entry_fn_id = words[i + 2u];
            } else if (op == static_cast<u32>(spv::Op::OpDecorate) && wc == 4u &&
                       words[i + 2u] == static_cast<u32>(spv::Decoration::SpecId) &&
                       words[i + 3u] < ::Shader::AbiV2::SpecConstantCount) {
                spec_id_map.emplace_back(words[i + 1u], words[i + 3u]);
                i += wc;
                continue;
            } else if (op == static_cast<u32>(spv::Op::OpTypeBool) && wc == 2u && t_bool == 0u) {
                t_bool = words[i + 1u];
            } else if (op == static_cast<u32>(spv::Op::OpTypeInt) && wc == 4u &&
                       words[i + 2u] == 32u) {
                if (words[i + 3u] == 0u && t_u32 == 0u) {
                    t_u32 = words[i + 1u];
                } else if (words[i + 3u] == 1u && t_i32 == 0u) {
                    t_i32 = words[i + 1u];
                }
            }
            const auto find_spec = [&](u32 id) noexcept -> int {
                for (const auto& [tid, sid] : spec_id_map) {
                    if (tid == id) {
                        return static_cast<int>(sid);
                    }
                }
                return -1;
            };
            if (op == static_cast<u32>(spv::Op::OpSpecConstant) && wc == 4u &&
                find_spec(words[i + 2u]) >= 0) {
                spec_type_map.emplace_back(words[i + 2u], words[i + 1u]);
                stripped.push_back(spv_op(spv::Op::OpConstant, 4u));
                for (u32 k = 1u; k < wc; ++k) {
                    stripped.push_back(words[i + k]);
                }
                i += wc;
                continue;
            }
            if ((op == static_cast<u32>(spv::Op::OpSpecConstantTrue) ||
                 op == static_cast<u32>(spv::Op::OpSpecConstantFalse)) &&
                wc == 3u && find_spec(words[i + 2u]) >= 0) {
                spec_type_map.emplace_back(words[i + 2u], words[i + 1u]);
                const spv::Op new_op = (op == static_cast<u32>(spv::Op::OpSpecConstantTrue))
                                           ? spv::Op::OpConstantTrue
                                           : spv::Op::OpConstantFalse;
                stripped.push_back(spv_op(new_op, 3u));
                stripped.push_back(words[i + 1u]);
                stripped.push_back(words[i + 2u]);
                i += wc;
                continue;
            }
            for (u32 k = 0u; k < wc; ++k) {
                stripped.push_back(words[i + k]);
            }
            i += wc;
        }
        words.swap(stripped);
    }

    if (!state.gpu_flat_prep) {
        return;
    }

    // 3. Rewrite sentinel OpSelect + OpReturnValue in each mrt_word_fn[cb] into structured
    //    OpSelectionMerge + OpBranchConditional so Tier-1 draws execute zero BDA row loads.
    if (t_u32 != 0u) {
        for (u32 cb = 0u; cb < ::Shader::MaxColorBuffers; ++cb) {
            const auto& m = state.mrts[cb];
            if (m.sentinel_select_res_id == 0u || m.fallback_fn_id == 0u ||
                m.entry_label_id == 0u) {
                continue;
            }
            std::size_t i = 5u;
            while (i < words.size()) {
                const u32 wc = words[i] >> 16;
                const u32 op = words[i] & 0xFFFFu;
                if (wc == 0u || i + wc > words.size()) {
                    break;
                }
                if (op == static_cast<u32>(spv::Op::OpSelect) && wc == 6u &&
                    words[i + 2u] == m.sentinel_select_res_id && i + 8u <= words.size()) {
                    const u32 next_wc = words[i + 6u] >> 16;
                    const u32 next_op = words[i + 6u] & 0xFFFFu;
                    if (next_op == static_cast<u32>(spv::Op::OpReturnValue) && next_wc == 2u &&
                        words[i + 7u] == m.sentinel_select_res_id) {
                        const u32 fb_lbl_id = bound++;
                        const u32 merge_lbl_id = bound++;
                        const u32 fb_val_id = bound++;
                        const std::array<u32, 26> cfg_words{
                            spv_op(spv::Op::OpSelectionMerge, 3u), merge_lbl_id, 0u,
                            spv_op(spv::Op::OpBranchConditional, 4u),
                            m.cond_id, fb_lbl_id, merge_lbl_id,
                            spv_op(spv::Op::OpLabel, 2u), fb_lbl_id,
                            spv_op(spv::Op::OpFunctionCall, 4u), t_u32, fb_val_id, m.fallback_fn_id,
                            spv_op(spv::Op::OpBranch, 2u), merge_lbl_id,
                            spv_op(spv::Op::OpLabel, 2u), merge_lbl_id,
                            spv_op(spv::Op::OpPhi, 7u), t_u32, m.sentinel_select_res_id,
                            fb_val_id, fb_lbl_id, m.fast_word_id, m.entry_label_id,
                            spv_op(spv::Op::OpReturnValue, 2u), m.sentinel_select_res_id,
                        };
                        words.erase(words.begin() + static_cast<std::ptrdiff_t>(i),
                                    words.begin() + static_cast<std::ptrdiff_t>(i + 8u));
                        words.insert(words.begin() + static_cast<std::ptrdiff_t>(i),
                                     cfg_words.begin(), cfg_words.end());
                        break;
                    }
                }
                i += wc;
            }
        }
    }

    if (spec_id_map.empty() || state.active_mrt_mask == 0u) {
        words[3] = bound;
        return;
    }

    const auto lookup_spec_id = [&](u32 id) noexcept -> int {
        for (const auto& [tid, sid] : spec_id_map) {
            if (tid == id) {
                const u32 cb = MrtIndexOfColorSpecId(sid);
                if (cb < ::Shader::MaxColorBuffers &&
                    (state.active_mrt_mask & (1u << cb)) != 0u) {
                    return static_cast<int>(sid);
                }
                return -1;
            }
        }
        return -1;
    };
    const auto lookup_spec_type = [&](u32 id) noexcept -> u32 {
        for (const auto& [tid, ty] : spec_type_map) {
            if (tid == id) {
                return ty;
            }
        }
        return t_u32;
    };
    const auto is_internal_helper = [&](u32 fn_id) noexcept -> bool {
        if (fn_id == 0u) {
            return false;
        }
        if (fn_id == state.raw_push_fn_id || fn_id == state.masked_row_fn_id) {
            return true;
        }
        for (const auto& m : state.mrts) {
            if (fn_id == m.fallback_fn_id || fn_id == m.word_fn_id) {
                return true;
            }
        }
        return false;
    };

    // Locate first OpFunction and collect existing OpConstant %u32 literals for helper injection.
    std::size_t first_fn_idx = 0u;
    std::vector<std::pair<u32, u32>> u32_consts; // (literal_val, const_id)
    {
        std::size_t i = 5u;
        while (i < words.size()) {
            const u32 wc = words[i] >> 16;
            const u32 op = words[i] & 0xFFFFu;
            if (wc == 0u || i + wc > words.size()) {
                break;
            }
            if (op == static_cast<u32>(spv::Op::OpFunction)) {
                first_fn_idx = i;
                break;
            }
            if (op == static_cast<u32>(spv::Op::OpConstant) && wc == 4u &&
                words[i + 1u] == t_u32) {
                u32_consts.emplace_back(words[i + 3u], words[i + 2u]);
            }
            i += wc;
        }
    }

    std::vector<u32> extra_global_consts;
    const auto ensure_u32_const = [&](u32 lit) -> u32 {
        for (const auto& [v, cid] : u32_consts) {
            if (v == lit) {
                return cid;
            }
        }
        const u32 cid = bound++;
        u32_consts.emplace_back(lit, cid);
        extra_global_consts.insert(extra_global_consts.end(),
                                   {spv_op(spv::Op::OpConstant, 4u), t_u32, cid, lit});
        return cid;
    };

    // 4. Walk functions: rewrite main() uses to prologue SSA IDs, and inject local unpacks into
    //    any non-main helper OpFunction that directly references SpecId 0..55.
    std::size_t i = (first_fn_idx != 0u) ? first_fn_idx : 5u;
    while (i < words.size()) {
        const u32 wc = words[i] >> 16;
        const u32 op = words[i] & 0xFFFFu;
        if (wc == 0u || i + wc > words.size()) {
            break;
        }
        if (op != static_cast<u32>(spv::Op::OpFunction) || wc < 5u) {
            i += wc;
            continue;
        }
        const u32 fn_id = words[i + 2u];
        std::size_t fn_end = i + wc;
        while (fn_end < words.size()) {
            const u32 fwc = words[fn_end] >> 16;
            const u32 fop = words[fn_end] & 0xFFFFu;
            if (fwc == 0u || fn_end + fwc > words.size()) {
                break;
            }
            fn_end += fwc;
            if (fop == static_cast<u32>(spv::Op::OpFunctionEnd)) {
                break;
            }
        }

        if (is_internal_helper(fn_id)) {
            i = fn_end;
            continue;
        }

        if (fn_id == entry_fn_id) {
            std::size_t cur = i + wc;
            while (cur < fn_end) {
                const u32 iwc = words[cur] >> 16;
                const u32 iop = words[cur] & 0xFFFFu;
                if (iwc == 0u || cur + iwc > fn_end) {
                    break;
                }
                ForEachFunctionInstIdOperand(words, cur, iwc, iop, [&](u32& operand) {
                    const int sid = lookup_spec_id(operand);
                    if (sid < 0) {
                        return;
                    }
                    const u32 ty = lookup_spec_type(operand);
                    u32 repl = state.main_u32_ids[static_cast<std::size_t>(sid)];
                    if (ty != 0u && ty == t_bool) {
                        repl = state.main_bool_ids[static_cast<std::size_t>(sid)];
                    } else if (ty != 0u && ty == t_i32) {
                        repl = state.main_s32_ids[static_cast<std::size_t>(sid)];
                    }
                    if (repl != 0u) {
                        operand = repl;
                    }
                });
                cur += iwc;
            }
            i = fn_end;
            continue;
        }

        // Non-main helper function: check if any SpecId 0..55 is referenced.
        std::array<bool, ::Shader::AbiV2::SpecConstantCount> used_sids{};
        u32 used_mrts = 0u;
        bool any_used = false;
        std::size_t entry_insert_pos = 0u;
        bool in_entry_block = false;
        bool past_vars = false;
        {
            std::size_t cur = i + wc;
            while (cur < fn_end) {
                const u32 iwc = words[cur] >> 16;
                const u32 iop = words[cur] & 0xFFFFu;
                if (iwc == 0u || cur + iwc > fn_end) {
                    break;
                }
                if (iop == static_cast<u32>(spv::Op::OpLabel) && entry_insert_pos == 0u) {
                    in_entry_block = true;
                    entry_insert_pos = cur + iwc;
                } else if (in_entry_block && !past_vars) {
                    if (iop == static_cast<u32>(spv::Op::OpVariable) ||
                        iop == static_cast<u32>(spv::Op::OpLine) ||
                        iop == static_cast<u32>(spv::Op::OpNoLine)) {
                        entry_insert_pos = cur + iwc;
                    } else {
                        past_vars = true;
                    }
                }
                ForEachFunctionInstIdOperand(words, cur, iwc, iop, [&](u32& operand) {
                    const int sid = lookup_spec_id(operand);
                    if (sid >= 0) {
                        used_sids[static_cast<std::size_t>(sid)] = true;
                        used_mrts |= (1u << MrtIndexOfColorSpecId(static_cast<u32>(sid)));
                        any_used = true;
                    }
                });
                cur += iwc;
            }
        }
        if (any_used && entry_insert_pos != 0u && t_u32 != 0u) {
            std::vector<u32> inject;
            std::array<u32, ::Shader::MaxColorBuffers> local_word_ids{};
            for (u32 cb = 0u; cb < ::Shader::MaxColorBuffers; ++cb) {
                if ((used_mrts & (1u << cb)) != 0u && state.mrts[cb].word_fn_id != 0u) {
                    const u32 wid = bound++;
                    local_word_ids[cb] = wid;
                    inject.insert(inject.end(),
                                  {spv_op(spv::Op::OpFunctionCall, 4u), t_u32, wid,
                                   state.mrts[cb].word_fn_id});
                }
            }
            std::array<u32, ::Shader::AbiV2::SpecConstantCount> local_u32{};
            std::array<u32, ::Shader::AbiV2::SpecConstantCount> local_bool{};
            std::array<u32, ::Shader::AbiV2::SpecConstantCount> local_i32{};
            for (u32 sid = 0u; sid < ::Shader::AbiV2::SpecConstantCount; ++sid) {
                if (!used_sids[sid]) {
                    continue;
                }
                const u32 cb = MrtIndexOfColorSpecId(sid);
                const u32 wid = local_word_ids[cb];
                if (wid == 0u) {
                    continue;
                }
                const auto [bit_off, bit_cnt] = BitSliceOfColorSpecId(sid);
                const u32 c_off = ensure_u32_const(bit_off);
                const u32 c_cnt = ensure_u32_const(bit_cnt);
                const u32 uid = bound++;
                local_u32[sid] = uid;
                inject.insert(inject.end(),
                              {spv_op(spv::Op::OpBitFieldUExtract, 6u), t_u32, uid, wid, c_off,
                               c_cnt});
                if (t_bool != 0u) {
                    const u32 c_zero = ensure_u32_const(0u);
                    const u32 bid = bound++;
                    local_bool[sid] = bid;
                    inject.insert(inject.end(),
                                  {spv_op(spv::Op::OpINotEqual, 5u), t_bool, bid, uid, c_zero});
                }
                if (t_i32 != 0u) {
                    const u32 iid = bound++;
                    local_i32[sid] = iid;
                    inject.insert(inject.end(),
                                  {spv_op(spv::Op::OpBitcast, 4u), t_i32, iid, uid});
                }
            }
            words.insert(words.begin() + static_cast<std::ptrdiff_t>(entry_insert_pos),
                         inject.begin(), inject.end());
            fn_end += inject.size();
            std::size_t cur = entry_insert_pos + inject.size();
            while (cur < fn_end) {
                const u32 iwc = words[cur] >> 16;
                const u32 iop = words[cur] & 0xFFFFu;
                if (iwc == 0u || cur + iwc > fn_end) {
                    break;
                }
                ForEachFunctionInstIdOperand(words, cur, iwc, iop, [&](u32& operand) {
                    const int sid = lookup_spec_id(operand);
                    if (sid < 0) {
                        return;
                    }
                    const u32 ty = lookup_spec_type(operand);
                    u32 repl = local_u32[static_cast<std::size_t>(sid)];
                    if (ty != 0u && ty == t_bool) {
                        repl = local_bool[static_cast<std::size_t>(sid)];
                    } else if (ty != 0u && ty == t_i32) {
                        repl = local_i32[static_cast<std::size_t>(sid)];
                    }
                    if (repl != 0u) {
                        operand = repl;
                    }
                });
                cur += iwc;
            }
        }
        i = fn_end;
    }

    if (!extra_global_consts.empty() && first_fn_idx != 0u) {
        words.insert(words.begin() + static_cast<std::ptrdiff_t>(first_fn_idx),
                     extra_global_consts.begin(), extra_global_consts.end());
    }
    words[3] = bound;
}

[[nodiscard]] u8 ToCoreStageByte(Stage stage) noexcept {
    switch (stage) {
    case Stage::Vertex:
    case Stage::Export:
    case Stage::Local:
        return u8(Ps4Abi::CoreShaderStage::Vertex);
    case Stage::Fragment:
        return u8(Ps4Abi::CoreShaderStage::Fragment);
    case Stage::Compute:
        return u8(Ps4Abi::CoreShaderStage::Compute);
    case Stage::Geometry:
        return u8(Ps4Abi::CoreShaderStage::Geometry);
    case Stage::Hull:
        return u8(Ps4Abi::CoreShaderStage::TessControl);
    case Stage::Domain:
        return u8(Ps4Abi::CoreShaderStage::TessEval);
    }
    return u8(Ps4Abi::CoreShaderStage::Fragment);
}

[[nodiscard]] const char* StageTagPs4(Stage stage) noexcept {
    switch (stage) {
    case Stage::Vertex: return "VS";
    case Stage::Fragment: return "PS";
    case Stage::Compute: return "CS";
    case Stage::Export: return "ES";
    case Stage::Local: return "LS";
    case Stage::Geometry: return "GS";
    case Stage::Hull: return "HS";
    case Stage::Domain: return "DS";
    }
    return "??";
}

[[nodiscard]] u8 ToAbiResourceKind(Plan::ResourceKind kind) noexcept {
    switch (kind) {
    case Plan::ResourceKind::Buffer: return BINE_SHADER_RESOURCE_STORAGE_BUF;
    case Plan::ResourceKind::Image: return BINE_SHADER_RESOURCE_SAMPLED_IMAGE;
    case Plan::ResourceKind::Sampler: return BINE_SHADER_RESOURCE_SAMPLER;
    case Plan::ResourceKind::Constant: return BINE_SHADER_RESOURCE_CONSTANT_BUF;
    case Plan::ResourceKind::Shared: return BINE_SHADER_RESOURCE_SHARED;
    case Plan::ResourceKind::Gds: return BINE_SHADER_RESOURCE_GDS;
    }
    return BINE_SHADER_RESOURCE_STORAGE_BUF;
}

[[nodiscard]] u8 ToCoreSwizzleByte(Gcn::CompSwizzle swizzle) noexcept {
    switch (swizzle) {
    case Gcn::CompSwizzle::Zero: return u8(Ps4Abi::CoreComponentSwizzle::Zero);
    case Gcn::CompSwizzle::One: return u8(Ps4Abi::CoreComponentSwizzle::One);
    case Gcn::CompSwizzle::Red: return u8(Ps4Abi::CoreComponentSwizzle::Red);
    case Gcn::CompSwizzle::Green: return u8(Ps4Abi::CoreComponentSwizzle::Green);
    case Gcn::CompSwizzle::Blue: return u8(Ps4Abi::CoreComponentSwizzle::Blue);
    case Gcn::CompSwizzle::Alpha: return u8(Ps4Abi::CoreComponentSwizzle::Alpha);
    default: return u8(Ps4Abi::CoreComponentSwizzle::Zero);
    }
}

[[nodiscard]] u8 ToCoreNumericClassByte(Gcn::NumberFormat fmt) noexcept {
    switch (fmt) {
    case Gcn::NumberFormat::Uint:
        return u8(Ps4Abi::CoreNumericClass::Uint);
    case Gcn::NumberFormat::Sint:
        return u8(Ps4Abi::CoreNumericClass::Sint);
    default:
        return u8(Ps4Abi::CoreNumericClass::Float);
    }
}

[[nodiscard]] u8 ToCoreImageDimByte(ImageDim dim) noexcept {
    switch (dim) {
    case ImageDim::Dim1D: return u8(Ps4Abi::CoreImageDim::Dim1D);
    case ImageDim::Dim2D: return u8(Ps4Abi::CoreImageDim::Dim2D);
    case ImageDim::Dim3D: return u8(Ps4Abi::CoreImageDim::Dim3D);
    }
    return u8(Ps4Abi::CoreImageDim::Dim2D);
}

[[nodiscard]] u8 ToCoreSampleClassByte(ImageSampleClass cls) noexcept {
    switch (cls) {
    case ImageSampleClass::Float: return u8(Ps4Abi::CoreSampleClass::Float);
    case ImageSampleClass::UInt: return u8(Ps4Abi::CoreSampleClass::UInt);
    case ImageSampleClass::SInt: return u8(Ps4Abi::CoreSampleClass::SInt);
    }
    return u8(Ps4Abi::CoreSampleClass::Float);
}

[[nodiscard]] u8 ToCoreImageFormatClassByte(ImageFormatClass fmt) noexcept {
    switch (fmt) {
    case ImageFormatClass::Unknown: return u8(Ps4Abi::CoreImageFormatClass::Unknown);
    case ImageFormatClass::R32Uint: return u8(Ps4Abi::CoreImageFormatClass::R32Uint);
    case ImageFormatClass::R32Sint: return u8(Ps4Abi::CoreImageFormatClass::R32Sint);
    case ImageFormatClass::R32Float: return u8(Ps4Abi::CoreImageFormatClass::R32Float);
    }
    return u8(Ps4Abi::CoreImageFormatClass::Unknown);
}

[[nodiscard]] u8 ToCoreExportOutputByte(ExportOutput kind) noexcept {
    switch (kind) {
    case ExportOutput::None: return u8(Ps4Abi::CoreExportOutputKind::None);
    case ExportOutput::PointSize: return u8(Ps4Abi::CoreExportOutputKind::PointSize);
    case ExportOutput::Layer: return u8(Ps4Abi::CoreExportOutputKind::Layer);
    case ExportOutput::ViewportIndex: return u8(Ps4Abi::CoreExportOutputKind::ViewportIndex);
    case ExportOutput::ClipDistance: return u8(Ps4Abi::CoreExportOutputKind::ClipDistance);
    case ExportOutput::CullDistance: return u8(Ps4Abi::CoreExportOutputKind::CullDistance);
    }
    return u8(Ps4Abi::CoreExportOutputKind::None);
}

[[nodiscard]] BineShaderUpscaleHints ToAbiHints(
    Ps4Abi::VsRole vs_role, const Ps4Abi::UpscaleHints* upscale) noexcept {
    BineShaderUpscaleHints out{};
    out.vs_role = u8(vs_role);
    if (upscale != nullptr) {
        if (vs_role == Ps4Abi::VsRole::Unknown) {
            out.vs_role = u8(upscale->vs_role);
        }
        out.ps_class = u8(upscale->ps_class);
        out.screen_sampling = upscale->screen_sampling;
        out.surface_uv_mask[0] = upscale->surface_uv_mask[0];
        out.surface_uv_mask[1] = upscale->surface_uv_mask[1];
        out.sampler_surface_mask[0] = upscale->sampler_surface_mask[0];
        out.sampler_surface_mask[1] = upscale->sampler_surface_mask[1];
    }
    return out;
}

void FillFloatControls(const FloatModes* modes, BineShaderFloatControls& out) noexcept {
    if (modes == nullptr) {
        return;
    }
    out.denorm_flush32 = modes->denorm_flush32 ? 1u : 0u;
    out.denorm_flush16 = modes->denorm_flush16 ? 1u : 0u;
    out.denorm_flush64 = modes->denorm_flush64 ? 1u : 0u;
    out.denorm_preserve16 = modes->denorm_preserve16 ? 1u : 0u;
    out.denorm_preserve64 = modes->denorm_preserve64 ? 1u : 0u;
    out.round_to_zero32 = modes->round_to_zero32 ? 1u : 0u;
    out.round_to_zero16 = modes->round_to_zero16 ? 1u : 0u;
    out.round_to_zero64 = modes->round_to_zero64 ? 1u : 0u;
    out.signed_zero_inf_nan16 = modes->signed_zero_inf_nan16 ? 1u : 0u;
    out.signed_zero_inf_nan32 = modes->signed_zero_inf_nan32 ? 1u : 0u;
    out.signed_zero_inf_nan64 = modes->signed_zero_inf_nan64 ? 1u : 0u;
}

[[nodiscard]] bool BarycentricAt(const FragmentStageInfo& fs, u32 vgpr, BaryKind& kind,
                                 u32& component, u32& first) noexcept {
    u32 at = 0;
    const auto pair = [&](bool allocated, BaryKind name) {
        if (!allocated) {
            return false;
        }
        if (vgpr == at || vgpr == at + 1) {
            kind = name;
            component = vgpr - at;
            first = at;
            return true;
        }
        at += 2;
        return false;
    };
    if (pair(fs.persp_sample, BaryKind::SmoothSample) ||
        pair(fs.persp_center, BaryKind::Smooth) ||
        pair(fs.persp_centroid, BaryKind::SmoothCentroid)) {
        return true;
    }
    if (fs.persp_pull_model) {
        if (vgpr >= at && vgpr < at + 3) {
            kind = BaryKind::PullModel;
            component = vgpr - at;
            first = at;
            return true;
        }
        at += 3;
    }
    if (pair(fs.linear_sample, BaryKind::NoPerspSample) ||
        pair(fs.linear_center, BaryKind::NoPersp) ||
        pair(fs.linear_centroid, BaryKind::NoPerspCentroid)) {
        return true;
    }
    if (fs.line_stipple && vgpr == at) {
        kind = BaryKind::LineStipple;
        component = 0;
        first = at;
        return true;
    }
    return false;
}

[[nodiscard]] u32 BarycentricVgprCount(const FragmentStageInfo& fs) noexcept {
    u32 count = 0;
    count += fs.persp_sample ? 2u : 0u;
    count += fs.persp_center ? 2u : 0u;
    count += fs.persp_centroid ? 2u : 0u;
    count += fs.persp_pull_model ? 3u : 0u;
    count += fs.linear_sample ? 2u : 0u;
    count += fs.linear_center ? 2u : 0u;
    count += fs.linear_centroid ? 2u : 0u;
    count += fs.line_stipple ? 1u : 0u;
    return count;
}

[[nodiscard]] spv::BuiltIn AmdBuiltin(BaryKind kind) noexcept {
    switch (kind) {
    case BaryKind::Smooth: return spv::BuiltIn::BaryCoordSmoothAMD;
    case BaryKind::SmoothCentroid: return spv::BuiltIn::BaryCoordSmoothCentroidAMD;
    case BaryKind::SmoothSample: return spv::BuiltIn::BaryCoordSmoothSampleAMD;
    case BaryKind::NoPersp: return spv::BuiltIn::BaryCoordNoPerspAMD;
    case BaryKind::NoPerspCentroid: return spv::BuiltIn::BaryCoordNoPerspCentroidAMD;
    case BaryKind::NoPerspSample: return spv::BuiltIn::BaryCoordNoPerspSampleAMD;
    case BaryKind::PullModel: return spv::BuiltIn::BaryCoordPullModelAMD;
    case BaryKind::LineStipple: break;
    }
    return spv::BuiltIn::BaryCoordSmoothAMD;
}

void QualifierOf(BaryKind kind, Ps4Abi::CoreInterpMode& mode,
                 Ps4Abi::CoreInterpLocation& loc) noexcept {
    switch (kind) {
    case BaryKind::Smooth:
    case BaryKind::PullModel:
        mode = Ps4Abi::CoreInterpMode::Smooth;
        loc = Ps4Abi::CoreInterpLocation::None;
        break;
    case BaryKind::SmoothCentroid:
        mode = Ps4Abi::CoreInterpMode::Smooth;
        loc = Ps4Abi::CoreInterpLocation::Centroid;
        break;
    case BaryKind::SmoothSample:
        mode = Ps4Abi::CoreInterpMode::Smooth;
        loc = Ps4Abi::CoreInterpLocation::Sample;
        break;
    case BaryKind::NoPersp:
        mode = Ps4Abi::CoreInterpMode::NoPerspective;
        loc = Ps4Abi::CoreInterpLocation::None;
        break;
    case BaryKind::NoPerspCentroid:
        mode = Ps4Abi::CoreInterpMode::NoPerspective;
        loc = Ps4Abi::CoreInterpLocation::Centroid;
        break;
    case BaryKind::NoPerspSample:
        mode = Ps4Abi::CoreInterpMode::NoPerspective;
        loc = Ps4Abi::CoreInterpLocation::Sample;
        break;
    case BaryKind::LineStipple:
        mode = Ps4Abi::CoreInterpMode::Smooth;
        loc = Ps4Abi::CoreInterpLocation::None;
        break;
    }
}

bool LocalConstantBits(const Ir::Program& program, u32 value, u32& bits, u32 depth = 0,
                       bool zero_v1 = false) {
    if (depth > 16 || value == Ir::NoValue || value >= program.ValueCount()) {
        return false;
    }
    const Ir::ValueInfo info = program.Value(value);
    if (info.kind == Ir::ValueKind::Entry && zero_v1 && info.type == Ir::Type::B32 &&
        info.var != Ir::NoVar) {
        const u16 var_id = u16(info.var);
        if (Ir::GcnReg::IsVgpr(var_id) && Ir::GcnReg::VgprIndex(var_id) == 1) {
            bits = 0;
            return true;
        }
    }
    if (info.kind != Ir::ValueKind::Inst || info.block == Ir::NoBlock) {
        return false;
    }
    const Ir::Inst inst = program.Inst(info.block, info.index);
    if (inst.op == Ir::Op::Const) {
        bits = inst.imm;
        return true;
    }
    const auto args = program.Args(inst);
    if (inst.op == Ir::Op::IAdd || inst.op == Ir::Op::ISub || inst.op == Ir::Op::IMul ||
        inst.op == Ir::Op::And || inst.op == Ir::Op::Or || inst.op == Ir::Op::Shl) {
        if (args.size() < 2) {
            return false;
        }
        u32 left = 0;
        u32 right = 0;
        if (!LocalConstantBits(program, args[0], left, depth + 1, zero_v1) ||
            !LocalConstantBits(program, args[1], right, depth + 1, zero_v1)) {
            return false;
        }
        if (inst.op == Ir::Op::And) {
            bits = left & right;
        } else if (inst.op == Ir::Op::Or) {
            bits = left | right;
        } else if (inst.op == Ir::Op::IAdd) {
            bits = left + right;
        } else if (inst.op == Ir::Op::ISub) {
            bits = left - right;
        } else if (inst.op == Ir::Op::IMul) {
            bits = left * right;
        } else {
            bits = right >= 32 ? 0 : left << right;
        }
        return true;
    }
    if ((inst.op != Ir::Op::Copy && inst.op != Ir::Op::Bitcast) || args.empty()) {
        return false;
    }
    return LocalConstantBits(program, args[0], bits, depth + 1, zero_v1);
}

[[nodiscard]] std::string MemName(const Ir::Program& program, const Ir::MemInfo& mem) {
    return program.MemName(mem.name);
}

[[nodiscard]] bool IsBindableComputeSources(const Plan::Resource& resource, u32 count) noexcept {
    u32 table_root = ~0u;
    for (u32 i = 0; i < count; ++i) {
        const auto& source = resource.sources[i];
        if (source.modified != 0) {
            return false;
        }
        if (source.table) {
            if (source.kind != Plan::RefKind::UserData) {
                return false;
            }
            if (table_root != ~0u && table_root != source.root) {
                return false;
            }
            table_root = source.root;
            continue;
        }
        if (source.kind != Plan::RefKind::UserData &&
            source.kind != Plan::RefKind::Immediate) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] bool IsDynamicComputePlanResource(const Plan::Resource& res) noexcept {
    if (!bb_env_on("BB_V2_COMPUTE_DYNAMIC_BDA")) {
        return false;
    }
    if (res.kind == Plan::ResourceKind::Constant) {
        return res.ref != Plan::RefKind::UserData || res.source_count != 1 ||
               res.sources[0].kind != Plan::RefKind::UserData ||
               res.sources[0].modified != 0 || res.sources[0].table;
    }
    if (res.kind == Plan::ResourceKind::Buffer) {
        if ((res.usage & Plan::UsageFormatted) != 0) {
            return false;
        }
        return res.ref != Plan::RefKind::UserData || res.dwords != 4 ||
               res.source_count != 4 || !IsBindableComputeSources(res, 4);
    }
    return false;
}

[[nodiscard]] bool AccessWordsEnabled() noexcept {
    static const bool enabled = bb_env_on("BB_V2_ACCESS_WORDS") != 0;
    return enabled;
}

std::vector<BineShaderResourceBinding> ConvertResources(
    const Ir::Program& program, const Plan::Plan& plan, Stage stage, const ComputeInfo* compute,
    const std::vector<ImageSpecialization>* images_specs,
    const std::vector<SamplerSpecialization>* sampler_specs, bool bindless_all,
    const ReadyInfo* ready, const Ps4Abi::UpscaleHints* upscale, const BindlessInfo* bindless) {
    const u32 binding_slot = BindingSlot(stage);
    const bool vertex_table = stage == Stage::Vertex || stage == Stage::Export ||
                              stage == Stage::Local;
    const bool fragment_class = stage == Stage::Fragment;
    const u32 stage_table_base = ::Shader::AbiV2::TableStageBase(vertex_table);

    std::vector<u8> paged_slots(plan.resources.size(), 0);
    if (compute != nullptr && compute->paged_buffer_mask != 0) {
        u32 ordinal = 0;
        for (const auto& r : plan.resources) {
            if (r.kind == Plan::ResourceKind::Buffer) {
                if (ordinal < 64 && ((compute->paged_buffer_mask >> ordinal) & 1ull) != 0) {
                    paged_slots[r.slot] = 1;
                }
                ++ordinal;
            }
        }
    }

    std::vector<BineShaderResourceBinding> out;
    out.reserve(plan.resources.size());
    u32 buffer_ordinal = 0;
    u32 image_ordinal = 0;
    u32 sampler_ordinal = 0;

    for (const Plan::Resource& res : plan.resources) {
        BineShaderResourceBinding desc{};
        desc.slot = res.slot;
        desc.kind = ToAbiResourceKind(res.kind);
        desc.usage_mask = res.usage;
        desc.binding = ::Shader::AbiV2::ResourceBindingForSlot(binding_slot, res.slot);
        desc.descriptor_set = 0;
        desc.comp_swizzle[0] = u8(Ps4Abi::CoreComponentSwizzle::Red);
        desc.comp_swizzle[1] = u8(Ps4Abi::CoreComponentSwizzle::Green);
        desc.comp_swizzle[2] = u8(Ps4Abi::CoreComponentSwizzle::Blue);
        desc.comp_swizzle[3] = u8(Ps4Abi::CoreComponentSwizzle::Alpha);
        desc.bindless_class = u32(::Shader::AbiV2::BindlessImageKind::Count);

        const bool dyn_graphics_bda =
            stage != Stage::Compute && ready == nullptr &&
            bb_env_on("BB_V2_GRAPHICS_DYNAMIC_BDA") != 0;
        if (res.kind == Plan::ResourceKind::Constant && ready == nullptr &&
            ((stage == Stage::Compute && IsDynamicComputePlanResource(res)) ||
             (dyn_graphics_bda && IsDynamicReadOnlyGraphicsPlanResource(res)))) {
            desc.is_paged = 1u;
        }
        if (res.kind == Plan::ResourceKind::Buffer) {
            const bool lowered_io =
                IsLoweredStageBufferResource(program, plan, stage, res.slot);
            const bool dyn_bda =
                (stage == Stage::Compute && ready == nullptr &&
                 IsDynamicComputePlanResource(res)) ||
                (!lowered_io &&
                 ((dyn_graphics_bda && IsDynamicReadOnlyGraphicsPlanResource(res)) ||
                  (ready != nullptr && ready->dynamic_bda &&
                   IsDynamicReadOnlyGraphicsPlanResource(res))));
            if (dyn_bda && ready == nullptr) {
                desc.kind = BINE_SHADER_RESOURCE_CONSTANT_BUF;
            }
            desc.buffer_ordinal = dyn_bda ? 0u : buffer_ordinal;
            desc.table_buffer_index = stage_table_base + desc.buffer_ordinal;
            if (res.source_count >= 2 && res.sources[1].kind == Plan::RefKind::Immediate) {
                desc.buffer_stride = (u32(res.sources[1].value) >> 16) & 0x3FFFu;
            }
            desc.is_paged =
                ((dyn_bda && ready == nullptr) ||
                 (res.slot < paged_slots.size() && paged_slots[res.slot] != 0))
                    ? 1u
                    : 0u;
            if (!dyn_bda) {
                ++buffer_ordinal;
            }
        } else if (res.kind == Plan::ResourceKind::Image) {
            const ImageSpecialization* spec = FindImageSpecialization(images_specs, res.slot);
            if (spec != nullptr) {
                desc.dim = ToCoreImageDimByte(spec->dim);
                desc.arrayed = spec->arrayed ? 1u : 0u;
                if (!spec->arrayed) {
                    desc.usage_mask &= ~u32(Plan::UsageArray);
                }
                desc.cube_coords = spec->cube ? 1u : 0u;
                desc.sample_class = ToCoreSampleClassByte(spec->sample);
                desc.storage_format = ToCoreImageFormatClassByte(spec->format);
                desc.is_srgb = spec->is_srgb ? 1u : 0u;
                if (spec->single_mip && !bb_env_off("BB_V2_GATHER_OPT")) {
                    desc.opaque_frontend_key |= 1ull;
                }
                desc.num_conversion = u32(ToCoreNumberConversion(spec->num_conversion));
                desc.storage_swizzle = spec->storage_swizzle;
            } else {
                desc.dim = u8(Ps4Abi::CoreImageDim::Dim2D);
                desc.arrayed = (res.usage & Plan::UsageArray) != 0 ? 1u : 0u;
                desc.sample_class = u8(Ps4Abi::CoreSampleClass::Float);
                desc.storage_format = u8(Ps4Abi::CoreImageFormatClass::Unknown);
            }
            desc.bindless_class = u32(BindlessImageKindOf(res, spec));
            desc.bindless_eligible =
                ((bindless != nullptr && ImageBindlessEligible(res, spec, bindless_all)) ||
                 (ready != nullptr && ready->allow_images &&
                  ImageBindlessEligible(res, spec, true)))
                    ? 1u
                    : 0u;
            ++image_ordinal;
        } else if (res.kind == Plan::ResourceKind::Sampler) {
            const SamplerSpecialization* sspec =
                FindSamplerSpecialization(sampler_specs, res.slot);
            if (sspec != nullptr) {
                desc.force_unnormalized = sspec->force_unnormalized ? 1u : 0u;
                desc.force_degamma = sspec->force_degamma ? 1u : 0u;
            }
            if (ready != nullptr && ready->scene_mip_bias) {
                desc.apply_scene_mip_bias = ResourceAppliesSceneMipBias(
                                                res, true, fragment_class, upscale,
                                                ready->smart_mip_bias)
                                                ? 1u
                                                : 0u;
            }
            ++sampler_ordinal;
        }
        out.push_back(desc);
    }
    return out;
}

struct StageInterfaceStorage {
    BineShaderStageInterface desc{};
    std::vector<BineShaderStageInputAttr> inputs;
    std::vector<BineShaderStageOutputAttr> outputs;
    std::vector<BineShaderSystemValueBinding> sys_inputs;
};

StageInterfaceStorage BuildStageInterface(
    const Ir::Program& program, Stage stage, u64 program_hash, const VertexExportMap* exports,
    u32 subgroup_size, const ComputeInfo* compute, const GeometryInfo* geometry,
    const TessellationInfo* tess, u32 user_data_binding, u32 user_data_mask,
    bool user_data_vertex, bool buffer_offsets, const VertexStageInfo* vertex,
    const FragmentStageInfo* fragment, const FloatModes* float_modes,
    const BindlessInfo* bindless, bool table, bool table_draw_id, const ReadyInfo* ready,
    Ps4Abi::VsRole vs_role, const Ps4Abi::UpscaleHints* upscale, std::string& interp_error_reason,
    std::string& interp_error_detail) {
    StageInterfaceStorage storage{};
    BineShaderStageInterface& desc = storage.desc;
    desc.struct_size = static_cast<uint32_t>(sizeof(BineShaderStageInterface));
    desc.abi_version = BINE_SHADER_FRONTEND_ABI_VERSION;
    desc.stage = ToCoreStageByte(stage);
    desc.subgroup_size = subgroup_size;
    desc.program_hash = program_hash;
    desc.program_label_prefix = "GCN";
    desc.stage_tag = StageTagPs4(stage);
    desc.base_vertex_entry_var = Ps4Abi::NoVar;
    desc.base_instance_entry_var = Ps4Abi::NoVar;
    desc.tess_constants_slot = Plan::NoSlot;

    const u32 binding_slot = BindingSlot(stage);
    desc.stage_binding_slot = binding_slot;
    desc.resource_binding_base = ::Shader::AbiV2::ResourceBindingBase(binding_slot);
    desc.constant_table_binding_base = ::Shader::AbiV2::ConstantTableBindingForSlot(binding_slot, 0);
    desc.buffer_offset_descending = (binding_slot == ::Shader::AbiV2::StageSlotVertex) ? 1u : 0u;
    switch (binding_slot) {
    case ::Shader::AbiV2::StageSlotVertex:
        desc.buffer_offset_base = ::Shader::NUM_BUFFERS - 1;
        break;
    case ::Shader::AbiV2::StageSlotTessellationControl:
        desc.buffer_offset_base = 1 * ::Shader::AbiV2::MultistageBufferOffsetSlice;
        break;
    case ::Shader::AbiV2::StageSlotTessellationEval:
        desc.buffer_offset_base = 2 * ::Shader::AbiV2::MultistageBufferOffsetSlice;
        break;
    case ::Shader::AbiV2::StageSlotGeometry:
        desc.buffer_offset_base = 3 * ::Shader::AbiV2::MultistageBufferOffsetSlice;
        break;
    default:
        desc.buffer_offset_base = 0;
        break;
    }

    desc.user_data_binding = user_data_binding;
    desc.user_data_mask = user_data_mask;
    desc.user_data_reg_count = ::Shader::NUM_USER_DATA_REGS;
    desc.user_data_vertex = user_data_vertex ? 1u : 0u;
    desc.buffer_offsets = (buffer_offsets && (ready == nullptr)) ? 1u : 0u;
    const u32 mem_count = program.MemCount();
    for (u32 i = 0; i < mem_count; ++i) {
        if (program.Mem(i).kind == Ir::MemKind::Swizzle) {
            ++desc.swizzle_nodes;
        }
    }
    desc.export_null_target = 9;
    desc.export_pos0_target = 12;
    desc.export_first_param_target = 32;
    desc.num_color_exports = 8;
    desc.mod_push_offset = ::Shader::AbiV2::ModPushOffset;
    desc.mod_param_vectors = ::Shader::AbiV2::ModParamVectors;
    desc.native_width = 1920;
    desc.native_height = 1080;

    if (exports != nullptr) {
        desc.has_position_export_map = 1u;
        for (u32 p = 0; p < 3; ++p) {
            for (u32 c = 0; c < 4; ++c) {
                desc.position_exports[p][c].output =
                    ToCoreExportOutputByte(exports->position[p][c].output);
                desc.position_exports[p][c].index = exports->position[p][c].index;
            }
        }
    }

    if (stage == Stage::Fragment) {
        desc.color_export_spec_count = ::Shader::AbiV2::SpecConstantCount;
        desc.color_swizzle_spec_base = ::Shader::AbiV2::ColorSwizzleBase;
        desc.color_format_spec_base = ::Shader::AbiV2::ColorExportFormatBase;
        desc.color_conv_spec_base = ::Shader::AbiV2::ColorConversionBase;
        desc.color_self_scale_spec_base = ::Shader::AbiV2::ColorSelfScaleBase;
    }

    // Bindless descriptor layout
    const bool bindless_all = fragment != nullptr && fragment->bindless_all;
    if (bindless != nullptr || (ready != nullptr && ready->allow_images)) {
        desc.bindless.enabled = bindless != nullptr ? 1u : 0u;
        desc.bindless.all_kinds = (bindless_all || (ready != nullptr && ready->allow_images)) ? 1u : 0u;
        desc.bindless.set = ::Shader::AbiV2::BindlessSet;
        desc.bindless.sampler_binding = ::Shader::AbiV2::BindlessSamplerBinding;
        desc.bindless.sampler_capacity = ::Shader::AbiV2::BindlessSamplerCapacity;
        desc.bindless.push_offset = ::Shader::AbiV2::BindlessPushOffset;
        desc.bindless.sampler_push_offset = ::Shader::AbiV2::BindlessSamplerOffset;
        desc.bindless.max_stage_images = ::Shader::AbiV2::BindlessMaxStageImages;
        desc.bindless.max_stage_samplers = ::Shader::AbiV2::BindlessMaxStageSamplers;
        if (bindless != nullptr) {
            desc.bindless.image_count = bindless->image_count;
            desc.bindless.sampler_count = bindless->sampler_count;
        }
        for (u32 k = 0; k < ::Shader::AbiV2::BindlessImageKindCount; ++k) {
            desc.bindless.image_bindings[k] = ::Shader::AbiV2::BindlessImageBinding(
                ::Shader::AbiV2::BindlessImageKind(k));
            desc.bindless.image_capacities[k] = ::Shader::AbiV2::BindlessImageCapacity[k];
        }
    } else {
        desc.bindless.set = ::Shader::AbiV2::BindlessSet;
        desc.bindless.sampler_binding = ::Shader::AbiV2::BindlessSamplerBinding;
        desc.bindless.sampler_capacity = ::Shader::AbiV2::BindlessSamplerCapacity;
        desc.bindless.push_offset = ::Shader::AbiV2::BindlessPushOffset;
        desc.bindless.sampler_push_offset = ::Shader::AbiV2::BindlessSamplerOffset;
        desc.bindless.max_stage_images = ::Shader::AbiV2::BindlessMaxStageImages;
        desc.bindless.max_stage_samplers = ::Shader::AbiV2::BindlessMaxStageSamplers;
    }

    // Table descriptor layout
    const bool vertex_table = stage == Stage::Vertex || stage == Stage::Export ||
                              stage == Stage::Local;
    desc.table.enabled = table ? 1u : 0u;
    desc.table.draw_id = (table && table_draw_id) ? 1u : 0u;
    desc.table.set = ::Shader::AbiV2::TableSet;
    desc.table.binding = ::Shader::AbiV2::TableBinding;
    desc.table.row_location = ::Shader::AbiV2::TableRowLocation;
    desc.table.row_dwords = ::Shader::AbiV2::TableRowDwords;
    desc.table.push_dwords = ::Shader::AbiV2::TablePushDwords;
    desc.table.entry_dwords = ::Shader::AbiV2::TableEntryDwords;
    desc.table.stage_base_entry = ::Shader::AbiV2::TableStageBase(vertex_table);
    desc.table.flat_entry_index = ::Shader::AbiV2::TableFlatEntry(vertex_table);
    desc.table.stage_buffer_cap = ::Shader::AbiV2::TableStageBuffers;
    desc.table.total_buffers = ::Shader::AbiV2::TableBuffers;

    // Float controls
    FillFloatControls(float_modes, desc.float_controls);
    if (float_modes == nullptr && compute != nullptr) {
        FillFloatControls(&compute->float_modes, desc.float_controls);
    }

    if (compute != nullptr) {
        desc.local_size[0] = compute->num_thread[0];
        desc.local_size[1] = compute->num_thread[1];
        desc.local_size[2] = compute->num_thread[2];
        desc.shared_memory_bytes = compute->lds_size;
    } else {
        desc.local_size[0] = 1u;
        desc.local_size[1] = 1u;
        desc.local_size[2] = 1u;
    }

    if (tess != nullptr) {
        desc.tess_input_control_points = tess->input_control_points;
        desc.tess_output_control_points = tess->output_control_points;
        const bool passthrough =
            tess->output_control_points == 1 && tess->constants.hs_output_base == 0 &&
            tess->constants.ls_stride == tess->constants.hs_cp_stride;
        desc.tess_patch_size =
            passthrough ? tess->input_control_points : tess->output_control_points;
        const u32 in_stride =
            stage == Stage::Hull ? tess->constants.ls_stride : tess->constants.hs_cp_stride;
        desc.tess_input_attributes = (in_stride + 15u) / 16u;
        desc.tess_output_attributes = (tess->constants.hs_cp_stride + 15u) / 16u;
        switch (tess->primitive) {
        case ::Gcn::TessellationType::Isoline:
            desc.tess_primitive = u8(Ps4Abi::CoreTessPrimitive::Isoline);
            break;
        case ::Gcn::TessellationType::Quad:
            desc.tess_primitive = u8(Ps4Abi::CoreTessPrimitive::Quad);
            break;
        case ::Gcn::TessellationType::Triangle:
        default:
            desc.tess_primitive = u8(Ps4Abi::CoreTessPrimitive::Triangle);
            break;
        }
        switch (tess->partitioning) {
        case ::Gcn::TessellationPartitioning::FracOdd:
            desc.tess_spacing = u8(Ps4Abi::CoreTessSpacing::FractionalOdd);
            break;
        case ::Gcn::TessellationPartitioning::FracEven:
            desc.tess_spacing = u8(Ps4Abi::CoreTessSpacing::FractionalEven);
            break;
        case ::Gcn::TessellationPartitioning::Integer:
        case ::Gcn::TessellationPartitioning::Pow2:
        default:
            desc.tess_spacing = u8(Ps4Abi::CoreTessSpacing::Equal);
            break;
        }
        desc.tess_winding = tess->topology == ::Gcn::TessellationTopology::TriangleCw
                                ? u8(Ps4Abi::CoreTessWinding::Cw)
                                : u8(Ps4Abi::CoreTessWinding::Ccw);
    }

    if (geometry != nullptr) {
        switch (geometry->in_primitive) {
        case GeometryInputPrimitive::Points:
            desc.geom_in_primitive = u8(Ps4Abi::CoreGeomInputPrim::Points);
            break;
        case GeometryInputPrimitive::Lines:
            desc.geom_in_primitive = u8(Ps4Abi::CoreGeomInputPrim::Lines);
            break;
        case GeometryInputPrimitive::LinesAdjacency:
            desc.geom_in_primitive = u8(Ps4Abi::CoreGeomInputPrim::LinesAdjacency);
            break;
        case GeometryInputPrimitive::Triangles:
            desc.geom_in_primitive = u8(Ps4Abi::CoreGeomInputPrim::Triangles);
            break;
        case GeometryInputPrimitive::TrianglesAdjacency:
            desc.geom_in_primitive = u8(Ps4Abi::CoreGeomInputPrim::TrianglesAdjacency);
            break;
        }
        switch (geometry->out_primitive) {
        case GeometryOutputPrimitive::Points:
            desc.geom_out_primitive = u8(Ps4Abi::CoreGeomOutputPrim::Points);
            break;
        case GeometryOutputPrimitive::LineStrip:
            desc.geom_out_primitive = u8(Ps4Abi::CoreGeomOutputPrim::LineStrip);
            break;
        case GeometryOutputPrimitive::TriangleStrip:
            desc.geom_out_primitive = u8(Ps4Abi::CoreGeomOutputPrim::TriangleStrip);
            break;
        }
        desc.geom_output_vertices = geometry->output_vertices;
        desc.geom_invocations = geometry->invocations;
    }

    if (vertex != nullptr) {
        desc.clip_distance_emulation = vertex->clip_distance_emulation ? 1u : 0u;
        desc.depth_negative_one_to_one = vertex->depth_negative_one_to_one ? 1u : 0u;
        desc.clip_disabled = vertex->clip_disabled ? 1u : 0u;
        desc.subtract_base_vertex = vertex->subtract_base_vertex ? 1u : 0u;
        desc.subtract_base_instance = vertex->subtract_base_instance ? 1u : 0u;
        desc.max_viewport_width = vertex->max_viewport_width;
        desc.max_viewport_height = vertex->max_viewport_height;
        desc.user_clip_plane_mask = vertex->user_clip_plane_mask;
        desc.dynamic_user_clip_planes = vertex->dynamic_user_clip_planes;
        std::memcpy(desc.user_clip_planes, vertex->user_clip_planes.data(),
                    sizeof(desc.user_clip_planes));
        desc.motion_vectors = vertex->motion_vectors ? 1u : 0u;
        desc.motion_params_address =
            vertex->motion_params_address != 0 ? vertex->motion_params_address
                                               : ::Shader::MotionVectors::params_address;
        desc.motion_positions_address =
            vertex->motion_positions_address != 0 ? vertex->motion_positions_address
                                                  : ::Shader::MotionVectors::positions_address;
        desc.motion_current_location = ::Shader::MotionVectors::CurrentLocation;
        desc.motion_previous_location = ::Shader::MotionVectors::PreviousLocation;
        desc.motion_output_location = ::Shader::MotionVectors::Output;
        desc.motion_flag_store = ::Shader::MotionVectors::FlagStore;
        desc.motion_flag_load = ::Shader::MotionVectors::FlagLoad;
        desc.motion_flag_instance_table = ::Shader::MotionVectors::FlagInstanceTable;
        desc.motion_table_offset = u32(::Shader::MotionVectors::TableOffset);
        const auto hints = ToAbiHints(vs_role, upscale);
        const bool is_scene_vs = stage == Stage::Vertex && vertex->scene_jitter &&
                                 !vertex->clip_disabled &&
                                 (hints.vs_role == u8(Ps4Abi::VsRole::Scene3D) ||
                                  hints.vs_role == u8(Ps4Abi::VsRole::Skybox));
        desc.scene_jitter = !is_scene_vs ? 0u : (vertex->scene_jitter_address == 0 ? 2u : 1u);
        desc.scene_jitter_address = vertex->scene_jitter_address;
        desc.ui_edge_stretch = (stage == Stage::Vertex && !vertex->motion_vectors) ? 1u : 0u;

        if (vertex->pulled.empty()) {
            storage.inputs.reserve(vertex->attributes.size());
            for (const VertexInputAttribute& attr : vertex->attributes) {
                BineShaderStageInputAttr sa{};
                sa.location = attr.location;
                sa.component_mask = 0xFu;
                sa.numeric_class = ToCoreNumericClassByte(attr.number_format);
                sa.num_conversion = u32(ToCoreNumberConversion(attr.number_conversion));
                sa.entry_var = Ir::GcnReg::Vgpr(attr.dest_vgpr);
                for (u32 c = 0; c < 4; ++c) {
                    sa.swizzle[c] = ToCoreSwizzleByte(attr.swizzle.array[c]);
                    sa.component_entry_vars[c] = Ir::GcnReg::Vgpr(attr.dest_vgpr + c);
                }
                storage.inputs.push_back(sa);
            }
        }
    }

    if (fragment != nullptr) {
        desc.dual_source_blending = fragment->dual_source_blending ? 1u : 0u;
        desc.clip_distance_emulation = fragment->clip_distance_emulation ? 1u : 0u;
        desc.front_face_all_bits = fragment->front_face_all_bits ? 1u : 0u;
        desc.num_samples = fragment->num_samples;
        desc.manual_interpolation = fragment->manual_interpolation ? 1u : 0u;
        desc.motion_vectors = fragment->motion_vectors ? 1u : 0u;
        desc.motion_current_location = ::Shader::MotionVectors::CurrentLocation;
        desc.motion_previous_location = ::Shader::MotionVectors::PreviousLocation;
        desc.motion_output_location = ::Shader::MotionVectors::Output;
        switch (fragment->barycentrics) {
        case BarycentricMode::Amd:
            desc.barycentrics = u8(Ps4Abi::CoreBarycentricExt::Amd);
            break;
        case BarycentricMode::Khr:
            desc.barycentrics = u8(Ps4Abi::CoreBarycentricExt::Khr);
            break;
        case BarycentricMode::None:
        default:
            desc.barycentrics = u8(Ps4Abi::CoreBarycentricExt::None);
            break;
        }
        const u32 count = std::min<u32>(fragment->num_inputs, 32u);
        storage.inputs.resize(count);
        for (u32 i = 0; i < count; ++i) {
            const FragmentInput& fi = fragment->inputs[i];
            BineShaderStageInputAttr& sa = storage.inputs[i];
            sa.location = fi.location;
            sa.component_mask = 0xFu;
            sa.default_value_kind = fi.default_value;
            sa.is_default = fi.is_default ? 1u : 0u;
            sa.is_flat = fi.is_flat ? 1u : 0u;
            sa.is_passthrough = fi.is_passthrough ? 1u : 0u;
            sa.entry_var = Ps4Abi::NoVar;
            for (u32 c = 0; c < 4; ++c) {
                sa.component_entry_vars[c] = Ps4Abi::NoVar;
            }
            sa.swizzle[0] = u8(Ps4Abi::CoreComponentSwizzle::Red);
            sa.swizzle[1] = u8(Ps4Abi::CoreComponentSwizzle::Green);
            sa.swizzle[2] = u8(Ps4Abi::CoreComponentSwizzle::Blue);
            sa.swizzle[3] = u8(Ps4Abi::CoreComponentSwizzle::Alpha);
        }
        // Derive interp_mode / interp_loc from VINTRP instructions and barycentric prologue slots
        if (stage == Stage::Fragment) {
            for (u32 i = 0; i < mem_count; ++i) {
                const Ir::MemInfo mem = program.Mem(i);
                if (mem.kind != Ir::MemKind::Interp) {
                    continue;
                }
                if (mem.attr >= 32) {
                    interp_error_reason = "interp_attr";
                    interp_error_detail = std::to_string(mem.attr);
                    break;
                }
                if (mem.attr >= fragment->num_inputs) {
                    interp_error_reason = "interp_slot";
                    interp_error_detail = std::to_string(mem.attr);
                    break;
                }
                const FragmentInput& fi = fragment->inputs[mem.attr];
                if (mem.interp_mode == 2) {
                    if (fi.is_default) {
                        interp_error_reason = "interp_default_mov";
                        interp_error_detail = std::to_string(mem.attr);
                        break;
                    }
                    if (!fi.is_flat && !fragment->manual_interpolation) {
                        interp_error_reason = "interp_pervertex";
                        interp_error_detail = std::to_string(mem.attr);
                        break;
                    }
                    if (fi.is_flat) {
                        storage.inputs[mem.attr].interp_mode = u8(Ps4Abi::CoreInterpMode::Flat);
                        storage.inputs[mem.attr].interp_loc = u8(Ps4Abi::CoreInterpLocation::None);
                    }
                    continue;
                }
                if (mem.interp_mode != 1 || (!fi.is_default && fi.is_flat)) {
                    continue;
                }
                BaryKind kind{};
                u32 comp = 0;
                u32 first = 0;
                if (!BarycentricAt(*fragment, mem.interp_source, kind, comp, first)) {
                    interp_error_reason = "interp_source";
                    interp_error_detail = std::to_string(mem.interp_source);
                    break;
                }
                Ps4Abi::CoreInterpMode im{};
                Ps4Abi::CoreInterpLocation il{};
                QualifierOf(kind, im, il);
                storage.inputs[mem.attr].interp_mode = u8(im);
                storage.inputs[mem.attr].interp_loc = u8(il);
            }

            if (interp_error_reason.empty() && fragment->manual_interpolation &&
                !bb_env_off("BB_V2_SMART_INTERP") && count > 0) {
                const Ps4Abi::IrUses uses = Ps4Abi::BuildUses(program);
                const u32 val_count = program.ValueCount();
                const auto unwrap_entry_vgpr = [&](u32 vid, u32& out_vgpr) -> bool {
                    u32 cur = vid;
                    for (u32 d = 0; d < 8u && cur < val_count; ++d) {
                        const Ir::ValueInfo vi = program.Value(cur);
                        if (vi.kind == Ir::ValueKind::Entry && vi.var != Ir::NoVar &&
                            Ir::GcnReg::IsVgpr(u16(vi.var))) {
                            out_vgpr = Ir::GcnReg::VgprIndex(u16(vi.var));
                            return true;
                        }
                        if (vi.kind != Ir::ValueKind::Inst || vi.block == Ir::NoBlock) {
                            return false;
                        }
                        const Ir::Inst ins = program.Inst(vi.block, vi.index);
                        const auto a = program.Args(ins);
                        if ((ins.op == Ir::Op::Copy || ins.op == Ir::Op::Bitcast) &&
                            a.size() == 1) {
                            cur = a[0];
                            continue;
                        }
                        return false;
                    }
                    return false;
                };

                std::array<bool, 32> has_p2{};
                std::array<bool, 32> bad{};
                std::array<bool, 32> qual_set{};
                std::array<u8, 32> qual_im{};
                std::array<u8, 32> qual_il{};

                const u32 bcount = program.BlockCount();
                for (u32 bi = 0; bi < bcount; ++bi) {
                    const u32 icount = program.Block(bi).inst_count;
                    for (u32 ii = 0; ii < icount; ++ii) {
                        const Ir::Inst ins = program.Inst(bi, ii);
                        if (ins.op != Ir::Op::Interp || ins.imm >= mem_count) {
                            continue;
                        }
                        const Ir::MemInfo mem = program.Mem(ins.imm);
                        if (mem.kind != Ir::MemKind::Interp || mem.attr >= count) {
                            continue;
                        }
                        const u32 a = mem.attr;
                        if (storage.inputs[a].is_default || storage.inputs[a].is_flat) {
                            bad[a] = true;
                            continue;
                        }
                        if (mem.interp_mode == 2) {
                            bad[a] = true;
                            continue;
                        }
                        const auto iargs = program.Args(ins);
                        if (mem.interp_mode == 0) {
                            BaryKind pk{};
                            u32 pcomp = 0, pfirst = 0;
                            u32 ivgpr = ~0u;
                            if (iargs.size() < 2 ||
                                !BarycentricAt(*fragment, mem.interp_source, pk, pcomp, pfirst) ||
                                pk == BaryKind::PullModel || pk == BaryKind::LineStipple ||
                                pcomp != 0 || !unwrap_entry_vgpr(iargs[0], ivgpr) ||
                                ivgpr != pfirst) {
                                bad[a] = true;
                                continue;
                            }
                            for (const Ps4Abi::IrUse& u : uses.UsesOf(ins.result)) {
                                if (u.kind != Ps4Abi::UseKind::Inst || u.arg != 1 ||
                                    u.block >= bcount || u.index >= program.Block(u.block).inst_count) {
                                    bad[a] = true;
                                    break;
                                }
                                const Ir::Inst uins = program.Inst(u.block, u.index);
                                if (uins.op != Ir::Op::Interp || uins.imm >= mem_count) {
                                    bad[a] = true;
                                    break;
                                }
                                const Ir::MemInfo umem = program.Mem(uins.imm);
                                if (umem.interp_mode != 1 || umem.attr != a ||
                                    umem.chan != mem.chan) {
                                    bad[a] = true;
                                    break;
                                }
                            }
                        } else if (mem.interp_mode == 1) {
                            has_p2[a] = true;
                            BaryKind pk{};
                            u32 pcomp = 0, pfirst = 0;
                            u32 jvgpr = ~0u;
                            if (iargs.size() < 2 ||
                                !BarycentricAt(*fragment, mem.interp_source, pk, pcomp, pfirst) ||
                                pk == BaryKind::PullModel || pk == BaryKind::LineStipple ||
                                pcomp != 1 || !unwrap_entry_vgpr(iargs[0], jvgpr) ||
                                jvgpr != pfirst + 1u) {
                                bad[a] = true;
                                continue;
                            }
                            if (iargs[1] >= val_count) {
                                bad[a] = true;
                                continue;
                            }
                            const Ir::ValueInfo p1v = program.Value(iargs[1]);
                            if (p1v.kind != Ir::ValueKind::Inst || p1v.block >= bcount) {
                                bad[a] = true;
                                continue;
                            }
                            const Ir::Inst p1i = program.Inst(p1v.block, p1v.index);
                            if (p1i.op != Ir::Op::Interp || p1i.imm >= mem_count) {
                                bad[a] = true;
                                continue;
                            }
                            const Ir::MemInfo p1m = program.Mem(p1i.imm);
                            BaryKind p1k{};
                            u32 p1c = 0, p1f = 0;
                            if (p1m.interp_mode != 0 || p1m.attr != a || p1m.chan != mem.chan ||
                                !BarycentricAt(*fragment, p1m.interp_source, p1k, p1c, p1f) ||
                                p1k != pk) {
                                bad[a] = true;
                                continue;
                            }
                            Ps4Abi::CoreInterpMode im{};
                            Ps4Abi::CoreInterpLocation il{};
                            QualifierOf(pk, im, il);
                            if (!qual_set[a]) {
                                qual_set[a] = true;
                                qual_im[a] = u8(im);
                                qual_il[a] = u8(il);
                            } else if (qual_im[a] != u8(im) || qual_il[a] != u8(il)) {
                                bad[a] = true;
                                continue;
                            }
                            std::vector<u32> q{ins.result};
                            for (size_t qi = 0; qi < q.size() && qi < 32u && !bad[a]; ++qi) {
                                for (const Ps4Abi::IrUse& u : uses.UsesOf(q[qi])) {
                                    if (u.kind != Ps4Abi::UseKind::Inst || u.block >= bcount ||
                                        u.index >= program.Block(u.block).inst_count) {
                                        continue;
                                    }
                                    const Ir::Inst ci = program.Inst(u.block, u.index);
                                    switch (ci.op) {
                                    case Ir::Op::CvtFToI:
                                    case Ir::Op::CvtFToU:
                                    case Ir::Op::ICmp:
                                    case Ir::Op::And:
                                    case Ir::Op::Or:
                                    case Ir::Op::Xor:
                                    case Ir::Op::Shl:
                                    case Ir::Op::ShrL:
                                    case Ir::Op::ShrA:
                                    case Ir::Op::Bfe:
                                        bad[a] = true;
                                        break;
                                    case Ir::Op::Copy:
                                    case Ir::Op::Bitcast:
                                    case Ir::Op::FFloor:
                                    case Ir::Op::FRndNe:
                                    case Ir::Op::FTrunc:
                                        if (ci.result != Ir::NoValue) {
                                            q.push_back(ci.result);
                                        }
                                        break;
                                    default:
                                        break;
                                    }
                                    if (bad[a]) {
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
                for (u32 a = 0; a < count; ++a) {
                    if (has_p2[a] && !bad[a]) {
                        storage.inputs[a].reserved |= 1u;
                    }
                }
            }
        }
    }

    desc.inputs = storage.inputs.empty() ? nullptr : storage.inputs.data();
    desc.input_count = static_cast<uint32_t>(storage.inputs.size());
    desc.outputs = storage.outputs.empty() ? nullptr : storage.outputs.data();
    desc.output_count = static_cast<uint32_t>(storage.outputs.size());
    desc.system_inputs = storage.sys_inputs.empty() ? nullptr : storage.sys_inputs.data();
    desc.system_input_count = static_cast<uint32_t>(storage.sys_inputs.size());
    return storage;
}

} // namespace

const char* StageName(Stage stage) noexcept {
    switch (stage) {
    case Stage::Vertex: return "vs";
    case Stage::Fragment: return "ps";
    case Stage::Compute: return "cs";
    case Stage::Export: return "es";
    case Stage::Local: return "ls";
    case Stage::Geometry: return "gs";
    case Stage::Hull: return "hs";
    case Stage::Domain: return "ds";
    }
    return "?";
}

Core::NumberConversion ToCoreNumberConversion(Gcn::NumberConversion conv) noexcept {
    switch (conv) {
    case Gcn::NumberConversion::None: return Core::NumberConversion::None;
    case Gcn::NumberConversion::UintToUscaled: return Core::NumberConversion::UintToUscaled;
    case Gcn::NumberConversion::SintToSscaled: return Core::NumberConversion::SintToSscaled;
    case Gcn::NumberConversion::UnormToUbnorm: return Core::NumberConversion::UnormToUbnorm;
    case Gcn::NumberConversion::Sint8ToSnormNz: return Core::NumberConversion::Sint8ToSnormNz;
    case Gcn::NumberConversion::Sint16ToSnormNz: return Core::NumberConversion::Sint16ToSnormNz;
    case Gcn::NumberConversion::Uint32ToUnorm: return Core::NumberConversion::Uint32ToUnorm;
    case Gcn::NumberConversion::SrgbToNorm: return Core::NumberConversion::SrgbToNorm;
    }
    return Core::NumberConversion::None;
}

Ps4SpirvContext::Ps4SpirvContext(
    const Ir::Program& program, const Ps4Abi::CfgState& cfg, const Plan::Plan& plan, Stage stage,
    const VertexExportMap* exports, u32 subgroup_size, const ComputeInfo* compute,
    const GeometryInfo* geometry, const TessellationInfo* tess, const VertexStageInfo* vertex,
    const FragmentStageInfo* fragment, const Inject::Program* injection,
    const BindlessInfo* bindless, bool bindless_all, bool table, bool table_draw_id,
    const ReadyInfo* ready, const Ps4Abi::UpscaleHints* upscale, u32 sparse_page_shift)
    : program_{program}, cfg_{cfg}, plan_{plan}, stage_{stage}, exports_{exports},
      subgroup_size_{subgroup_size}, compute_{compute}, geometry_{geometry}, tess_{tess},
      vertex_{vertex}, fragment_{fragment}, injection_{injection}, bindless_{bindless},
      bindless_all_{bindless_all}, table_{table}, table_draw_id_{table_draw_id && table},
      ready_{ready}, upscale_{upscale}, sparse_page_shift_{sparse_page_shift} {
    if (ready != nullptr && ready->gpu_flat_prep && ready->MultiDrawActive() &&
        !ready->multistage && (stage == Stage::Vertex || stage == Stage::Fragment)) {
        // Under VK_EXT_multi_draw, hardware waves (e.g. NGG vertex subgroups and small-triangle
        // fragment subgroups) may pack invocations from adjacent sub-draws with distinct row IDs.
        // Disable subgroup lane-0 broadcasts on per-draw row data and force NonUniform indexing
        // on bindless descriptors so mixed-draw subgroups remain bit-accurate.
        effective_ready_ = *ready;
        effective_ready_.uniform_flat = false;
        effective_ready_.uniform_reads = false;
        effective_ready_.uniform_index = false;
        ready_ = &effective_ready_;
        ready_multi_draw_ = true;
    }
    image_specs_.assign(plan.resources.size(), nullptr);
    const std::vector<ImageSpecialization>* images =
        vertex_ != nullptr     ? &vertex_->images
        : fragment_ != nullptr ? &fragment_->images
        : compute_ != nullptr  ? &compute_->images
                               : nullptr;
    if (images != nullptr) {
        for (const auto& spec : *images) {
            if (spec.slot < image_specs_.size()) {
                image_specs_[spec.slot] = &spec;
            }
        }
    }
    paged_slots_.assign(plan.resources.size(), 0);
    if (compute_ != nullptr && compute_->paged_buffer_mask != 0) {
        u32 ordinal = 0;
        for (const Plan::Resource& resource : plan.resources) {
            if (resource.kind == Plan::ResourceKind::Buffer) {
                if (ordinal < 64 && ((compute_->paged_buffer_mask >> ordinal) & 1ull) != 0) {
                    paged_slots_[resource.slot] = 1;
                }
                ++ordinal;
            }
        }
    }
    dynamic_slots_.assign(plan.resources.size(), 0);
    if (stage_ == Stage::Compute && ready_ == nullptr && bb_env_on("BB_V2_COMPUTE_DYNAMIC_BDA")) {
        for (const auto& dyn : plan.dynamic) {
            if (dyn.kind == Plan::ResourceKind::Constant ||
                dyn.kind == Plan::ResourceKind::Buffer) {
                has_dynamic_bda_ = true;
            }
        }
        for (const Plan::Resource& resource : plan.resources) {
            if (IsDynamicComputePlanResource(resource)) {
                if (resource.slot < dynamic_slots_.size()) {
                    dynamic_slots_[resource.slot] = 1;
                }
                has_dynamic_bda_ = true;
            }
        }
    } else if (stage_ != Stage::Compute && ready_ == nullptr &&
               bb_env_on("BB_V2_GRAPHICS_DYNAMIC_BDA") != 0) {
        for (const auto& dyn : plan.dynamic) {
            if (dyn.kind == Plan::ResourceKind::Constant ||
                dyn.kind == Plan::ResourceKind::Buffer) {
                has_dynamic_bda_ = true;
            }
        }
        for (const Plan::Resource& resource : plan.resources) {
            const bool lowered_io =
                resource.kind == Plan::ResourceKind::Buffer &&
                IsLoweredStageBufferResource(program_, plan_, stage_, resource.slot);
            if (!lowered_io && IsDynamicReadOnlyGraphicsPlanResource(resource)) {
                if (resource.slot < dynamic_slots_.size()) {
                    dynamic_slots_[resource.slot] = 1;
                }
                has_dynamic_bda_ = true;
            }
        }
    }
}

bool Ps4SpirvContext::CheckPreconditions() {
    if (ready_multi_draw_) {
        if (stage_ == Stage::Vertex) {
            const u32 shift =
                (vertex_ != nullptr && vertex_->clip_distance_emulation) ? 1u : 0u;
            const u32 mem_count = program_.MemCount();
            for (u32 i = 0; i < mem_count; ++i) {
                const Ir::MemInfo mem = program_.Mem(i);
                if (mem.kind == Ir::MemKind::Export && mem.exp_target >= 32u && mem.exp_target < 64u) {
                    const u32 declared = (u32(mem.exp_target) - 32u) + shift;
                    if (declared == ReadyMultiDrawRowLocation) {
                        return Fail("ready_row_location",
                                    std::to_string(ReadyMultiDrawRowLocation));
                    }
                }
            }
        } else if (stage_ == Stage::Fragment) {
            const u32 shift =
                (fragment_ != nullptr && fragment_->clip_distance_emulation) ? 1u : 0u;
            if (fragment_ != nullptr) {
                const u32 count =
                    std::min<u32>(fragment_->num_inputs, u32(fragment_->inputs.size()));
                for (u32 i = 0; i < count; ++i) {
                    if (!fragment_->inputs[i].is_default &&
                        fragment_->inputs[i].location + shift == ReadyMultiDrawRowLocation) {
                        return Fail("ready_row_location",
                                    std::to_string(ReadyMultiDrawRowLocation));
                    }
                }
            }
            const u32 mem_count = program_.MemCount();
            for (u32 i = 0; i < mem_count; ++i) {
                const Ir::MemInfo mem = program_.Mem(i);
                if (mem.kind == Ir::MemKind::Interp) {
                    const u32 loc = (fragment_ != nullptr && mem.attr < fragment_->inputs.size() &&
                                     !fragment_->inputs[mem.attr].is_default)
                                        ? fragment_->inputs[mem.attr].location
                                        : u32(mem.attr);
                    if (loc + shift == ReadyMultiDrawRowLocation)
                    return Fail("ready_row_location",
                                std::to_string(ReadyMultiDrawRowLocation));
                }
            }
        }
    }
    if (ready_ != nullptr && !CheckReady()) {
        return false;
    }
    return true;
}

void Ps4SpirvContext::DeclareReadyMultiDraw() {
    if (!ready_multi_draw_ || ready_ == nullptr) {
        return;
    }
    const Sirit::Id u32_type = T(Basic::U32);
    const Sirit::Id push_var = ReadyPush();
    ready_md_push_var_id_ = push_var.value;
    const u32 draw_member = ready_->PassParamsBdaActive() ? 1u : 12u;
    ready_md_draw_member_const_id_ = ConstU32(draw_member).value;
    if (stage_ == Stage::Vertex) {
        ready_md_row_io_var_ = module_.AddGlobalVariable(
            Ptr(spv::StorageClass::Output, u32_type), spv::StorageClass::Output);
        module_.Name(ready_md_row_io_var_, "ready_row_out");
        module_.Decorate(ready_md_row_io_var_, spv::Decoration::Location,
                         ReadyMultiDrawRowLocation);
        module_.Decorate(ready_md_row_io_var_, spv::Decoration::Flat);
        AddInterface(ready_md_row_io_var_);

        const Sirit::Id fn_type = module_.TypeFunction(u32_type);
        ready_md_row_fn_ =
            module_.OpFunction(u32_type, spv::FunctionControlMask::Inline, fn_type);
        module_.Name(ready_md_row_fn_, "ready_effective_draw_row");
        module_.AddLabel(module_.OpLabel());
        const Sirit::Id b1 = T(Basic::Bool);
        const Sirit::Id pushed = ReadyCompactWord(12u);
        ready_md_raw_load_id_ = pushed.value;
        const Sirit::Id draw_idx = VertexBuiltin(spv::BuiltIn::DrawIndex);
        const Sirit::Id is_no_row =
            module_.OpIEqual(b1, pushed, ConstU32(::Shader::AbiV2::ReadyCompactNoRow));
        const Sirit::Id pinned_bits =
            module_.OpBitwiseAnd(u32_type, pushed, ConstU32(ReadyMultiDrawPinnedRowBit));
        const Sirit::Id is_pinned = module_.OpINotEqual(b1, pinned_bits, ConstU32(0u));
        const bool dyn_fs_spec = !bb_env_off("BB_GPL_FS_DYNAMIC_SPEC") && !ready_->multistage;
        const u32 row_mask = dyn_fs_spec ? ::Shader::AbiV2::DynamicColorSpecRowMask
                                         : ~ReadyMultiDrawPinnedRowBit;
        const Sirit::Id unpinned =
            module_.OpBitwiseAnd(u32_type, pushed, ConstU32(row_mask));
        const Sirit::Id sum =
            module_.OpIAdd(u32_type, dyn_fs_spec ? unpinned : pushed, draw_idx);
        const Sirit::Id resolved = module_.OpSelect(
            u32_type, is_no_row, ConstU32(::Shader::AbiV2::ReadyCompactNoRow),
            module_.OpSelect(u32_type, is_pinned, unpinned, sum));
        module_.OpReturnValue(resolved);
        module_.OpFunctionEnd();
    } else if (stage_ == Stage::Fragment) {
        ready_md_row_io_var_ = module_.AddGlobalVariable(
            Ptr(spv::StorageClass::Input, u32_type), spv::StorageClass::Input);
        module_.Name(ready_md_row_io_var_, "ready_row_in");
        module_.Decorate(ready_md_row_io_var_, spv::Decoration::Location,
                         ReadyMultiDrawRowLocation);
        module_.Decorate(ready_md_row_io_var_, spv::Decoration::Flat);
        AddInterface(ready_md_row_io_var_);
    }
}

void Ps4SpirvContext::PostProcessMultiDrawSpirv(std::vector<u32>& words) const {
    if (!ready_multi_draw_ || words.size() <= 5u || ready_md_push_var_id_ == 0u ||
        ready_md_draw_member_const_id_ == 0u) {
        return;
    }
    std::vector<u32> draw_id_access_chains;
    std::size_t i = 5u;
    while (i < words.size()) {
        const u32 wc = words[i] >> 16;
        const u32 op = words[i] & 0xFFFFu;
        if (wc == 0u || i + wc > words.size()) {
            break;
        }
        if (op == static_cast<u32>(spv::Op::OpAccessChain) && wc == 5u &&
            words[i + 3u] == ready_md_push_var_id_ &&
            words[i + 4u] == ready_md_draw_member_const_id_) {
            draw_id_access_chains.push_back(words[i + 2u]);
        }
        i += wc;
    }
    if (draw_id_access_chains.empty()) {
        return;
    }
    const auto is_draw_ac = [&](u32 id) noexcept {
        for (const u32 ac : draw_id_access_chains) {
            if (ac == id) {
                return true;
            }
        }
        return false;
    };
    u32 dyn_raw_push_load_id = 0u;
    {
        DynamicFsSpecContextState dyn_state{};
        if (GetDynamicFsSpecContext(this, dyn_state)) {
            dyn_raw_push_load_id = dyn_state.raw_push_load_id;
        }
    }
    i = 5u;
    while (i < words.size()) {
        const u32 wc = words[i] >> 16;
        const u32 op = words[i] & 0xFFFFu;
        if (wc == 0u || i + wc > words.size()) {
            break;
        }
        if (op == static_cast<u32>(spv::Op::OpLoad) && wc == 4u) {
            const u32 res_id = words[i + 2u];
            const u32 ptr_id = words[i + 3u];
            if (is_draw_ac(ptr_id) && res_id != ready_md_raw_load_id_ &&
                res_id != dyn_raw_push_load_id) {
                if (stage_ == Stage::Vertex && ready_md_row_fn_.value != 0u) {
                    words[i] = (4u << 16) | static_cast<u32>(spv::Op::OpFunctionCall);
                    words[i + 3u] = ready_md_row_fn_.value;
                } else if (stage_ == Stage::Fragment && ready_md_row_io_var_.value != 0u) {
                    words[i + 3u] = ready_md_row_io_var_.value;
                }
            }
        }
        i += wc;
    }
}

bool Ps4SpirvContext::RequiresPhysicalStorageBuffer() const noexcept {
    return ready_ != nullptr || has_dynamic_bda_;
}

bool Ps4SpirvContext::RequiresInlineLoopControl() const noexcept {
    return has_dynamic_bda_ ||
           (ready_ != nullptr &&
            (!ready_->flat_only || ready_->verify ||
             (ready_->allow_images && !ready_->index_only)));
}

bool Ps4SpirvContext::CheckProgramSupported() {
    if ((stage_ == Stage::Hull || stage_ == Stage::Domain) && tess_ == nullptr) {
        return Fail("tess_state", "missing tessellation state");
    }
    if (stage_ == Stage::Geometry && geometry_ == nullptr) {
        return Fail("geometry_state", "missing geometry state");
    }
    if (stage_ == Stage::Compute && compute_ == nullptr) {
        return Fail("compute_info", "missing COMPUTE_* register state");
    }
    if (bindless_ != nullptr) {
        u32 images = 0;
        u32 samplers = 0;
        std::array<Sirit::Id, ::Shader::AbiV2::BindlessImageKindCount> first_image_type{};
        for (const auto& resource : plan_.resources) {
            if (resource.kind == Plan::ResourceKind::Image) {
                ++images;
                if (!ImageBindlessEligible(resource, ImageSpec(resource.slot), bindless_all_)) {
                    continue;
                }
                const auto kind = BindlessImageKindOf(resource, ImageSpec(resource.slot));
                const Sirit::Id type = ImageType(resource);
                Sirit::Id& first = first_image_type[u32(kind)];
                if (first.value == 0) {
                    first = type;
                } else if (type.value != first.value) {
                    return Fail("bindless_type", "image types differ within one array");
                }
            } else if (resource.kind == Plan::ResourceKind::Sampler) {
                ++samplers;
            }
        }
        if (images != bindless_->image_count || samplers != bindless_->sampler_count) {
            return Fail("bindless_count", "plan counts differ");
        }
    } else if (ready_ != nullptr && ready_->allow_images) {
        std::array<Sirit::Id, ::Shader::AbiV2::BindlessImageKindCount> first_image_type{};
        for (const auto& resource : plan_.resources) {
            if (resource.kind != Plan::ResourceKind::Image) {
                continue;
            }
            if (IsStorageImageUsage(resource) ||
                !ImageBindlessEligible(resource, ImageSpec(resource.slot), true)) {
                return Fail("ready_resource", "t#-bindless");
            }
            const auto kind = BindlessImageKindOf(resource, ImageSpec(resource.slot));
            const Sirit::Id type = ImageType(resource);
            Sirit::Id& first = first_image_type[u32(kind)];
            if (first.value == 0) {
                first = type;
            } else if (type.value != first.value) {
                return Fail("ready_image_type", "image types differ within one array");
            }
        }
    }
    return true;
}

void Ps4SpirvContext::PrepareModule() {
    if (ready_ != nullptr) {
        PrepareLazySharpLoads();
    }
}

void Ps4SpirvContext::DeclareFunctions() {
    if (ready_multi_draw_) {
        DeclareReadyMultiDraw();
    }
    if (ready_ != nullptr) {
        DynamicFsSpecContextState dyn_state{};
        if (GetDynamicFsSpecContext(this, dyn_state) && dyn_state.enabled &&
            dyn_state.gpu_flat_prep) {
            const Sirit::Id u32_type = T(Basic::U32);
            const Sirit::Id b1 = T(Basic::Bool);
            const Sirit::Id fn_type = module_.TypeFunction(u32_type);
            const Sirit::Id push_var = ReadyPush();
            const u32 draw_member = ready_->PassParamsBdaActive() ? 1u : 12u;
            dyn_state.push_var_id = push_var.value;
            dyn_state.draw_member_const_id = ConstU32(draw_member).value;

            if (!ready_multi_draw_) {
                const Sirit::Id mask_fn =
                    module_.OpFunction(u32_type, spv::FunctionControlMask::Inline, fn_type);
                module_.Name(mask_fn, "ready_masked_draw_row");
                module_.AddLabel(module_.OpLabel());
                const Sirit::Id pushed = ReadyCompactWord(12u);
                dyn_state.masked_row_raw_load_id = pushed.value;
                const Sirit::Id is_no_row =
                    module_.OpIEqual(b1, pushed, ConstU32(::Shader::AbiV2::ReadyCompactNoRow));
                const Sirit::Id masked = module_.OpBitwiseAnd(
                    u32_type, pushed, ConstU32(::Shader::AbiV2::DynamicColorSpecRowMask));
                const Sirit::Id resolved = module_.OpSelect(
                    u32_type, is_no_row, ConstU32(::Shader::AbiV2::ReadyCompactNoRow), masked);
                module_.OpReturnValue(resolved);
                module_.OpFunctionEnd();
                dyn_state.masked_row_fn_id = mask_fn.value;
            }

            if (dyn_state.is_fragment && dyn_state.active_mrt_mask != 0u) {
                const Sirit::Id raw_fn =
                    module_.OpFunction(u32_type, spv::FunctionControlMask::Inline, fn_type);
                module_.Name(raw_fn, "ready_dyn_color_raw_push");
                module_.AddLabel(module_.OpLabel());
                const Sirit::Id raw_pushed = ReadyCompactWord(12u);
                dyn_state.raw_push_load_id = raw_pushed.value;
                module_.OpReturnValue(raw_pushed);
                module_.OpFunctionEnd();
                dyn_state.raw_push_fn_id = raw_fn.value;

                const auto& presets = ::Shader::AbiV2::DynamicColorSpecPresetWords();
                std::array<Sirit::Id, ::Shader::AbiV2::DynamicColorSpecPresetCount> preset_ids{};
                for (u32 p = 0u; p < ::Shader::AbiV2::DynamicColorSpecPresetCount; ++p) {
                    preset_ids[p] = ConstU32(presets[p]);
                }

                for (u32 cb = 0u; cb < ::Shader::MaxColorBuffers; ++cb) {
                    if ((dyn_state.active_mrt_mask & (1u << cb)) == 0u) {
                        continue;
                    }
                    const Sirit::Id fb_fn =
                        module_.OpFunction(u32_type, spv::FunctionControlMask::Inline, fn_type);
                    module_.Name(fb_fn, "ready_dyn_color_fb_mrt" + std::to_string(cb));
                    module_.AddLabel(module_.OpLabel());
                    // The fallback function cannot load main's Function-local row variable.
                    const auto row = ReadyRowBdaInline();
                    const auto offset = ::Shader::AbiV2::ReadyGpuRowClipPlanesOffset(false) +
                        (::Shader::AbiV2::DynamicColorSpecRowClipDwordBase + cb) * sizeof(u32);
                    const auto address = module_.OpSelect(
                        T(Basic::U64), module_.OpINotEqual(b1, row, ConstU64(0)),
                        module_.OpIAdd(T(Basic::U64), row, ConstU64(offset)), ReadyZeroBda());
                    const auto row_word = ReadyBdaLoad(u32_type, address, 4u);
                    module_.OpReturnValue(row_word);
                    module_.OpFunctionEnd();

                    const Sirit::Id word_fn =
                        module_.OpFunction(u32_type, spv::FunctionControlMask::Inline, fn_type);
                    module_.Name(word_fn, "ready_dyn_color_word_mrt" + std::to_string(cb));
                    const Sirit::Id entry_lbl = module_.OpLabel();
                    module_.AddLabel(entry_lbl);
                    const Sirit::Id raw = module_.OpFunctionCall(u32_type, raw_fn);
                    const Sirit::Id is_no_row = module_.OpIEqual(
                        b1, raw, ConstU32(::Shader::AbiV2::DynamicColorSpecNoRow));
                    const Sirit::Id fb_bits = module_.OpBitwiseAnd(
                        u32_type, raw, ConstU32(::Shader::AbiV2::DynamicColorSpecRowFallbackBit));
                    const Sirit::Id safe_fb_bits =
                        module_.OpSelect(u32_type, is_no_row, ConstU32(0u), fb_bits);
                    const Sirit::Id use_fb =
                        module_.OpINotEqual(b1, safe_fb_bits, ConstU32(0u));

                    Sirit::Id fast_word = preset_ids[0];
                    if (cb < 4u) {
                        const u32 shift = ::Shader::AbiV2::DynamicColorSpecInlineShift + cb * 3u;
                        const Sirit::Id idx = module_.OpBitFieldUExtract(
                            u32_type, raw, ConstU32(shift), ConstU32(3u));
                        const Sirit::Id bit0 = module_.OpINotEqual(
                            b1, module_.OpBitwiseAnd(u32_type, idx, ConstU32(1u)), ConstU32(0u));
                        const Sirit::Id bit1 = module_.OpINotEqual(
                            b1, module_.OpBitwiseAnd(u32_type, idx, ConstU32(2u)), ConstU32(0u));
                        const Sirit::Id bit2 = module_.OpINotEqual(
                            b1, module_.OpBitwiseAnd(u32_type, idx, ConstU32(4u)), ConstU32(0u));
                        const Sirit::Id p01 =
                            module_.OpSelect(u32_type, bit0, preset_ids[1], preset_ids[0]);
                        const Sirit::Id p23 =
                            module_.OpSelect(u32_type, bit0, preset_ids[3], preset_ids[2]);
                        const Sirit::Id p45 =
                            module_.OpSelect(u32_type, bit0, preset_ids[5], preset_ids[4]);
                        const Sirit::Id p67 =
                            module_.OpSelect(u32_type, bit0, preset_ids[7], preset_ids[6]);
                        const Sirit::Id p0123 = module_.OpSelect(u32_type, bit1, p23, p01);
                        const Sirit::Id p4567 = module_.OpSelect(u32_type, bit1, p67, p45);
                        const Sirit::Id tier1 = module_.OpSelect(u32_type, bit2, p4567, p0123);
                        fast_word = module_.OpSelect(u32_type, is_no_row, preset_ids[0], tier1);
                    }

                    const Sirit::Id sentinel = module_.OpSelect(
                        u32_type, use_fb, ConstU32(0x7EADBEE0u + cb), fast_word);
                    module_.OpReturnValue(sentinel);
                    module_.OpFunctionEnd();

                    dyn_state.mrts[cb] = DynamicFsSpecMrtHelperIds{
                        .fallback_fn_id = fb_fn.value,
                        .word_fn_id = word_fn.value,
                        .entry_label_id = entry_lbl.value,
                        .sentinel_select_res_id = sentinel.value,
                        .cond_id = use_fb.value,
                        .fast_word_id = fast_word.value,
                    };
                }
            }
            UpdateDynamicFsSpecContext(this, [&](DynamicFsSpecContextState& dst) { dst = dyn_state; });
        }
        DeclareReadyReader();
        DeclareReadyIndexPick();
        if (NeedsReadyTyped()) {
            DeclareReadyTyped();
        }
        if (IsVertexClass(stage_) && vertex_ != nullptr && !vertex_->pulled.empty()) {
            DeclareVertexPull();
        }
    } else if (vertex_ != nullptr && !vertex_->pulled.empty()) {
        // Pulled attributes read through the Ready page table; no other module has one.
        Fail("vertex_pull_mode", "pulled vertex attributes need a Ready module");
    }
}

void Ps4SpirvContext::DeclareEntryLocals() {
    if (ready_ != nullptr) {
        DeclareReadyIndexScratch();
        DeclareReadyWide();
        DeclareReadyFlat();
        if (ready_->ReadsRealData() && ready_->cost == 0 && ready_read_result_var_.value == 0) {
            const auto fn = spv::StorageClass::Function;
            ready_read_result_var_ = module_.AddLocalVariable(Ptr(fn, T(Basic::U32)), fn);
            module_.Name(ready_read_result_var_, "ready_read_result");
        }
        // DeclareReadyCache also initializes its variables; keep it after every OpVariable.
        DeclareReadyCache();
    }
}

void Ps4SpirvContext::EmitEntryPrologue() {
    if (ready_multi_draw_ && stage_ == Stage::Vertex &&
        ready_md_row_fn_.value != 0u && ready_md_row_io_var_.value != 0u) {
        const Sirit::Id row_val = module_.OpFunctionCall(T(Basic::U32), ready_md_row_fn_);
        module_.OpStore(ready_md_row_io_var_, row_val);
    }
    if (ready_ != nullptr) {
        EmitReadyFlatPrologue();
        DynamicFsSpecContextState dyn_state{};
        if (GetDynamicFsSpecContext(this, dyn_state) && dyn_state.enabled &&
            dyn_state.gpu_flat_prep && dyn_state.is_fragment && dyn_state.active_mrt_mask != 0u) {
            const Sirit::Id u32_type = T(Basic::U32);
            const Sirit::Id i32_type = T(Basic::I32);
            const Sirit::Id b1 = T(Basic::Bool);
            const Sirit::Id zero_u32 = ConstU32(0u);
            const auto record_sid = [&](u32 sid, Sirit::Id val_u32) {
                dyn_state.main_u32_ids[sid] = val_u32.value;
                dyn_state.main_bool_ids[sid] =
                    module_.OpINotEqual(b1, val_u32, zero_u32).value;
                dyn_state.main_s32_ids[sid] =
                    module_.OpBitcast(i32_type, val_u32).value;
            };
            for (u32 cb = 0u; cb < ::Shader::MaxColorBuffers; ++cb) {
                if ((dyn_state.active_mrt_mask & (1u << cb)) == 0u ||
                    dyn_state.mrts[cb].word_fn_id == 0u) {
                    continue;
                }
                const Sirit::Id w =
                    module_.OpFunctionCall(u32_type, Sirit::Id{dyn_state.mrts[cb].word_fn_id});
                for (u32 comp = 0u; comp < 4u; ++comp) {
                    const Sirit::Id sw = module_.OpBitFieldUExtract(
                        u32_type, w, ConstU32(comp * 4u), ConstU32(4u));
                    record_sid(::Shader::AbiV2::ColorSwizzleSpecId(cb, comp), sw);
                }
                record_sid(::Shader::AbiV2::ColorExportFormatSpecId(cb),
                           module_.OpBitFieldUExtract(u32_type, w, ConstU32(16u), ConstU32(5u)));
                record_sid(::Shader::AbiV2::ColorConversionSpecId(cb),
                           module_.OpBitFieldUExtract(u32_type, w, ConstU32(21u), ConstU32(4u)));
                record_sid(::Shader::AbiV2::ColorSelfScaleSpecId(cb),
                           module_.OpBitFieldUExtract(u32_type, w, ConstU32(25u), ConstU32(1u)));
            }
            UpdateDynamicFsSpecContext(this, [&](DynamicFsSpecContextState& dst) { dst = dyn_state; });
        }
    }
}

bool Ps4SpirvContext::EmitStagePrologue() {
    if (stage_ == Stage::Hull && TessPassthrough()) {
        return EmitHullCopy();
    }
    return true;
}

bool Ps4SpirvContext::IsLoweredStageInst(const Ir::Inst& inst, const Ir::MemInfo& mem) const {
    return IsLoweredStageInstImpl(inst, mem);
}

bool Ps4SpirvContext::CheckMemorySupported(const Ir::Inst& inst, const Ir::MemInfo& mem,
                                           bool& handled) {
    handled = false;
    const u32 slot = MemSlot(inst);
    switch (mem.kind) {
    case Ir::MemKind::BufferLoad:
    case Ir::MemKind::BufferStore: {
        if ((mem.flags & (Ir::MemLds | Ir::MemTfe)) != 0) {
            return true; // Core will report the detailed lds/tfe refusal.
        }
        if (mem.kind == Ir::MemKind::BufferStore && stage_ != Stage::Compute &&
            ready_ == nullptr && !IsLoweredStageInstImpl(inst, mem) &&
            !(stage_ == Stage::Hull && (mem.flags & (Ir::MemTyped | Ir::MemFormatted)) == 0 &&
              mem.soffset_arg != Ir::NoArg &&
              TessFactorBuffer(program_.Args(inst)[mem.soffset_arg]))) {
            if (slot == Plan::NoSlot ||
                (slot < dynamic_slots_.size() && dynamic_slots_[slot] != 0)) {
                handled = true;
                return Fail("dynamic_resource", "graphics buffer write without static V#");
            }
        }
        if ((mem.flags & (Ir::MemTyped | Ir::MemFormatted)) != 0) {
            handled = true;
            if (ready_ != nullptr && ready_->allow_formatted &&
                (mem.flags & Ir::MemTyped) == 0 && mem.kind == Ir::MemKind::BufferLoad) {
                if (mem.words < 1 || mem.words > 4) {
                    return Fail("buffer_form",
                                "formatted load with " + std::to_string(mem.words) + " words");
                }
                return true;
            }
            Plan::BufferFormat format;
            std::string detail;
            if (!FormatOfMem(inst, mem, format, detail)) {
                return Fail("buffer_form", detail);
            }
            if (!Plan::FormatSupported(format)) {
                detail = "dfmt=" + std::to_string(format.raw_dfmt) + " nfmt=" +
                         std::to_string(format.raw_nfmt) + " is not lowered";
                return Fail("buffer_form", detail);
            }
            return true;
        }
        if (stage_ == Stage::Compute && slot != Plan::NoSlot &&
            slot < paged_slots_.size() && paged_slots_[slot] != 0) {
            if (mem.size == 1 || mem.size == 2) {
                handled = true;
                return Fail("paged_subdword", std::to_string(mem.size));
            }
        }
        return true;
    }
    case Ir::MemKind::SharedLoad:
    case Ir::MemKind::SharedStore: {
        if (mem.space != Ir::MemSpace::Shared || (mem.flags & Ir::MemGds) != 0) {
            handled = true;
            return Fail("shared_or_atomic", MemName(program_, mem));
        }
        if (stage_ == Stage::Local && mem.kind == Ir::MemKind::SharedStore) {
            handled = true;
            if (mem.size != 4 && mem.size != 8) {
                return Fail("shared_or_atomic", MemName(program_, mem) + " local store size");
            }
            return true;
        }
        if (stage_ == Stage::Hull || stage_ == Stage::Domain) {
            handled = true;
            if (mem.size != 4 && mem.size != 8) {
                return Fail("tess_size", MemName(program_, mem));
            }
            return true;
        }
        return true;
    }
    case Ir::MemKind::BufferAtomic: {
        if (stage_ != Stage::Compute && ready_ == nullptr && !IsLoweredStageInstImpl(inst, mem) &&
            !(stage_ == Stage::Hull && (mem.flags & (Ir::MemTyped | Ir::MemFormatted)) == 0 &&
              mem.soffset_arg != Ir::NoArg &&
              TessFactorBuffer(program_.Args(inst)[mem.soffset_arg]))) {
            const u32 slot = MemSlot(inst);
            if (slot == Plan::NoSlot ||
                (slot < dynamic_slots_.size() && dynamic_slots_[slot] != 0)) {
                handled = true;
                return Fail("dynamic_resource", "graphics buffer write without static V#");
            }
        }
        return true;
    }
    case Ir::MemKind::ImageSample:
    case Ir::MemKind::ImageGather: {
        if (inst.imm < plan_.node_sampler_slots.size() &&
            plan_.node_sampler_slots[inst.imm] == Plan::NoSlot) {
            if (!bb_env_off("BB_V2_DYNAMIC_SAMPLER") &&
                (ready_ == nullptr || ready_->allow_images) &&
                mem.sampler_arg != Ir::NoArg) {
                return true;
            }
            handled = true;
            const Plan::DynamicReason reason =
                inst.imm < plan_.node_sampler_reasons.size()
                    ? plan_.node_sampler_reasons[inst.imm]
                    : Plan::DynamicReason::Missing;
            return Fail("dynamic_resource",
                        std::string("sampler:") + Plan::DynamicReasonName(reason));
        }
        return true;
    }
    default:
        return true;
    }
}

bool Ps4SpirvContext::TryMaterializeEntryVar(u32 entry_id, u32 var,
                                             Ir::Type type, Sirit::Id& out_id) {
    if (var == Ir::NoVar) {
        return false;
    }
    const u16 var_id = u16(var);
    const Sirit::Id spv_type = TypeOf(type);
    if (Ir::GcnReg::IsSgpr(var_id)) {
        const u16 sgpr_idx = Ir::GcnReg::SgprIndex(var_id);
        if (type != Ir::Type::B32) {
            out_id = Undef(spv_type);
            return true;
        }
        if (IsVertexClass(stage_) && vertex_ != nullptr) {
            if (sgpr_idx == vertex_->base_vertex_sgpr) {
                out_id = VertexBuiltin(spv::BuiltIn::BaseVertex);
                return true;
            }
            if (sgpr_idx == vertex_->base_instance_sgpr) {
                out_id = VertexBuiltin(spv::BuiltIn::BaseInstance);
                return true;
            }
        }
        if (stage_ == Stage::Compute && compute_ != nullptr &&
            sgpr_idx >= compute_->user_data_dwords) {
            u32 ordinal = u32(sgpr_idx) - compute_->user_data_dwords;
            for (u32 dim = 0; dim < 3; ++dim) {
                if (!compute_->tgid_enable[dim]) {
                    continue;
                }
                if (ordinal == 0) {
                    out_id = ComputeBuiltin(spv::BuiltIn::WorkgroupId, dim);
                    return true;
                }
                --ordinal;
            }
            out_id = Undef(spv_type);
            return true;
        }
        if (ready_ != nullptr && sgpr_idx >= ::Shader::NUM_USER_DATA_REGS) {
            // Preserve the existing Ready check: if unused outside Copy/Bitcast, return 0.
            if (!EntryReachesLiveInst(entry_id)) {
                out_id = ConstU32(0);
                return true;
            }
        }
        out_id = UserDataWord(sgpr_idx);
        return true;
    }
    if (!Ir::GcnReg::IsVgpr(var_id)) {
        return false;
    }
    const u16 vgpr_idx = Ir::GcnReg::VgprIndex(var_id);
    if (type != Ir::Type::B32) {
        out_id = Undef(spv_type);
        return true;
    }
    if (stage_ == Stage::Compute) {
        out_id = vgpr_idx < 3 ? ComputeBuiltin(spv::BuiltIn::LocalInvocationId, vgpr_idx)
                              : Undef(spv_type);
        return true;
    }
    if (stage_ == Stage::Geometry) {
        u32 max_vgpr = 0;
        switch (geometry_->in_primitive) {
        case GeometryInputPrimitive::Points: max_vgpr = 0; break;
        case GeometryInputPrimitive::Lines: max_vgpr = 1; break;
        case GeometryInputPrimitive::LinesAdjacency: max_vgpr = 4; break;
        case GeometryInputPrimitive::Triangles: max_vgpr = 3; break;
        case GeometryInputPrimitive::TrianglesAdjacency: max_vgpr = 6; break;
        }
        if (vgpr_idx == 2) {
            out_id = module_.OpLoad(T(Basic::U32), TessPrimitiveIdVar());
        } else if (vgpr_idx <= max_vgpr) {
            out_id = ConstU32(vgpr_idx < 2 ? vgpr_idx : vgpr_idx - 1);
        } else {
            out_id = Undef(spv_type);
        }
        return true;
    }
    if (stage_ == Stage::Hull) {
        switch (vgpr_idx) {
        case 0:
            out_id = module_.OpLoad(T(Basic::U32), TessPrimitiveIdVar());
            return true;
        case 1:
            out_id = TessPassthrough()
                         ? ConstU32(0)
                         : module_.OpShiftLeftLogical(
                               T(Basic::U32), module_.OpLoad(T(Basic::U32), TessInvocationIdVar()),
                               ConstU32(8));
            return true;
        default:
            out_id = Undef(spv_type);
            return true;
        }
    }
    if (stage_ == Stage::Domain) {
        switch (vgpr_idx) {
        case 0:
        case 1: {
            const Sirit::Id pointer = module_.OpAccessChain(
                Ptr(spv::StorageClass::Input, T(Basic::F32)), TessCoordVar(), ConstU32(vgpr_idx));
            out_id = module_.OpBitcast(T(Basic::U32), module_.OpLoad(T(Basic::F32), pointer));
            return true;
        }
        case 2:
            out_id = ConstU32(0);
            return true;
        case 3:
            out_id = module_.OpLoad(T(Basic::U32), TessPrimitiveIdVar());
            return true;
        default:
            out_id = Undef(spv_type);
            return true;
        }
    }
    if (stage_ == Stage::Fragment) {
        out_id = FragmentInputValue(vgpr_idx);
        return true;
    }
    if (!IsVertexClass(stage_)) {
        out_id = Undef(spv_type);
        return true;
    }
    if (vertex_ != nullptr) {
        out_id = VertexInputValuePs4(vgpr_idx);
        return true;
    }
    return false;
}

bool Ps4SpirvContext::TryEmitLazyValue(u32 value_id) {
    if (ready_ == nullptr || !ready_->lazy_sharp || value_id >= lazy_sharp_state_.size()) {
        return false;
    }
    if (lazy_sharp_state_[value_id] == 1) {
        EmitLazySharpValue(value_id);
        return true;
    }
    return false;
}

bool Ps4SpirvContext::TryEmitScalarLoad(const Ir::Inst& inst, const Ir::MemInfo& mem,
                                        bool& handled) {
    handled = false;
    if (!lazy_sharp_state_.empty()) {
        for (const u32 id : MemResults(inst.imm)) {
            if (id != Ir::NoValue && id < lazy_sharp_state_.size() &&
                (lazy_sharp_state_[id] == 1 || lazy_sharp_state_[id] == 3) && !ValueReady(id)) {
                handled = true;
                return true;
            }
        }
    }
    if (ready_ == nullptr || !ready_->ReadsRealData()) {
        return true;
    }
    Sirit::Id address = ConstU32(mem.offset);
    if (mem.offset_arg != Ir::NoArg) {
        address = AddU32(address, AsU32(Value(program_.Args(inst)[mem.offset_arg])));
    }
    if (const Sirit::Id offset = NodeBufferOffset(inst); offset.value != 0) {
        address = AddU32(address, offset);
    }
    const std::vector<u32> results = MemResults(inst.imm);
    if (ready_->srt_direct && mem.words >= 2) {
        const auto wide = ReadySrtWords(inst, mem, address, mem.words, ready_->uniform_reads);
        if (wide[0].value != 0) {
            for (u32 word = 0; word < mem.words; ++word) {
                if (word < results.size() && results[word] != Ir::NoValue) {
                    SetValue(results[word], wide[word], T(Basic::U32));
                }
            }
            handled = true;
            return true;
        }
    }
    if (ready_->flat_roots && mem.words >= 2 && mem.words <= 16 && mem.resource_arg != Ir::NoArg) {
        const auto wide = ReadyFlatBufferWords(inst, mem, address, mem.words,
                                               mem.kind == Ir::MemKind::ScalarLoad);
        if (wide[0].value != 0) {
            for (u32 word = 0; word < mem.words; ++word) {
                if (word < results.size() && results[word] != Ir::NoValue) {
                    SetValue(results[word], wide[word], T(Basic::U32));
                }
            }
            handled = true;
            return true;
        }
    }
    return true;
}

bool Ps4SpirvContext::TryEmitBufferLoad(const Ir::Inst& inst, const Ir::MemInfo& mem,
                                        bool& handled) {
    handled = false;
    if (const u32 slot = MemSlot(inst); slot != Plan::NoSlot && slot < paged_slots_.size() &&
                                         paged_slots_[slot] != 0) {
        if ((mem.flags & (Ir::MemTyped | Ir::MemFormatted)) == 0 &&
            (mem.size == 1 || mem.size == 2)) {
            handled = true;
            return Fail("paged_subdword", std::to_string(mem.size));
        }
    }
    if ((mem.flags & (Ir::MemTyped | Ir::MemFormatted)) != 0) {
        handled = true;
        if (ready_ != nullptr && ready_->allow_formatted && (mem.flags & Ir::MemTyped) == 0) {
            return EmitReadyFormattedLoad(inst, mem);
        }
        Plan::BufferFormat format;
        std::string detail;
        if (!FormatOfMem(inst, mem, format, detail)) {
            return Fail("buffer_form", detail);
        }
        return EmitFormattedBufferLoad(inst, mem, format);
    }
    if (stage_ == Stage::Geometry &&
        (mem.flags & (Ir::MemGlc | Ir::MemSlc)) == (Ir::MemGlc | Ir::MemSlc)) {
        handled = true;
        return EmitGeometryLoad(inst, mem);
    }
    if (ready_ != nullptr && (mem.size == 1 || mem.size == 2)) {
        handled = true;
        const u32 bits = u32(mem.size) * 8;
        const Sirit::Id address = BufferAddress(inst, mem);
        const Sirit::Id raw = ReadyLoad(inst, mem, address, mem.size);
        Sirit::Id value{};
        if ((mem.flags & Ir::MemSigned) != 0) {
            value = module_.OpBitcast(
                T(Basic::U32),
                module_.OpBitFieldSExtract(T(Basic::I32), AsI32(raw), ConstU32(0), ConstU32(bits)));
        } else {
            value = module_.OpBitFieldUExtract(T(Basic::U32), raw, ConstU32(0), ConstU32(bits));
        }
        const std::vector<u32> results = MemResults(inst.imm);
        if (!results.empty() && results[0] != Ir::NoValue) {
            SetValue(results[0], value, T(Basic::U32));
        }
        return true;
    }
    if (ready_ != nullptr && ready_->flat_roots && ready_->ReadsRealData() && mem.size == 4 &&
        mem.words >= 2 && mem.words <= 4 && mem.resource_arg != Ir::NoArg) {
        const Sirit::Id address = BufferAddress(inst, mem);
        const auto wide = ReadyFlatBufferWords(inst, mem, address, mem.words, false);
        if (wide[0].value != 0) {
            const std::vector<u32> results = MemResults(inst.imm);
            for (u32 word = 0; word < mem.words; ++word) {
                if (word < results.size() && results[word] != Ir::NoValue) {
                    SetValue(results[word], wide[word], T(Basic::U32));
                }
            }
            handled = true;
            return true;
        }
    }
    return true;
}

bool Ps4SpirvContext::TryEmitBufferStore(const Ir::Inst& inst, const Ir::MemInfo& mem,
                                         bool& handled) {
    handled = false;
    if (mem.kind == Ir::MemKind::BufferAtomic) {
        if (IsDynamicComputeSlot(MemSlot(inst))) {
            handled = true;
            return EmitDynamicComputeAtomic(inst, mem);
        }
        return true;
    }
    const auto args = program_.Args(inst);
    if (stage_ == Stage::Hull && (mem.flags & (Ir::MemTyped | Ir::MemFormatted)) == 0 &&
        mem.soffset_arg != Ir::NoArg && TessFactorBuffer(args[mem.soffset_arg])) {
        handled = true;
        return EmitHullFactorStore(inst, mem);
    }
    if (stage_ == Stage::Hull) {
        handled = true;
        return Fail("hull_buffer_store", "store outside the tess factor buffer");
    }
    const u32 paged_slot = MemSlot(inst);
    const bool paged = paged_slot != Plan::NoSlot && paged_slot < paged_slots_.size() &&
                       paged_slots_[paged_slot] != 0;
    if (paged) {
        if ((mem.flags & (Ir::MemTyped | Ir::MemFormatted)) != 0) {
            Plan::BufferFormat format;
            std::string detail;
            if (FormatOfMem(inst, mem, format, detail) &&
                (format.data_format == Gcn::DataFormat::Format8 ||
                 format.data_format == Gcn::DataFormat::Format8_8 ||
                 format.data_format == Gcn::DataFormat::Format16)) {
                handled = true;
                return Fail("paged_format", "sub-dword buffer store");
            }
        } else if (mem.size == 1 || mem.size == 2) {
            handled = true;
            return Fail("paged_subdword", std::to_string(mem.size));
        }
    }
    if ((mem.flags & (Ir::MemTyped | Ir::MemFormatted)) != 0) {
        handled = true;
        Plan::BufferFormat format;
        std::string detail;
        if (!FormatOfMem(inst, mem, format, detail)) {
            return Fail("buffer_form", detail);
        }
        return EmitFormattedBufferStore(inst, mem, format);
    }
    if (stage_ == Stage::Export &&
        (mem.flags & (Ir::MemGlc | Ir::MemSlc)) == (Ir::MemGlc | Ir::MemSlc)) {
        handled = true;
        return EmitRingStore(inst, mem);
    }
    if (stage_ == Stage::Geometry &&
        (mem.flags & (Ir::MemGlc | Ir::MemSlc)) == (Ir::MemGlc | Ir::MemSlc)) {
        handled = true;
        return EmitGeometryStore(inst, mem);
    }
    if (IsDynamicComputeSlot(paged_slot)) {
        handled = true;
        return EmitDynamicComputeStore(inst, mem);
    }
    return true;
}

bool Ps4SpirvContext::TryLoadWord(const Ir::Inst& inst, const Ir::MemInfo& mem, u32 slot,
                                  Sirit::Id byte_address, Sirit::Id& out_id) {
    if (ready_ != nullptr) {
        out_id = ReadyLoad(inst, mem, byte_address, 4);
        return true;
    }
    if (IsDynamicBdaLoadSlot(slot)) {
        out_id = DynamicComputeLoadWord(inst, mem, byte_address);
        return out_id.value != 0;
    }
    if (slot != Plan::NoSlot && slot < paged_slots_.size() && paged_slots_[slot] != 0) {
        out_id = PagedLoadWord(inst, slot, byte_address);
        return true;
    }
    return false;
}

bool Ps4SpirvContext::TryEmitPagedBufferStore(u32 slot, Sirit::Id byte_address, Sirit::Id value,
                                              bool& handled) {
    if (slot == Plan::NoSlot || slot >= paged_slots_.size() || paged_slots_[slot] == 0) {
        handled = false;
        return true;
    }
    handled = true;
    PagedStoreWord(slot, byte_address, value,
                   compute_ != nullptr && compute_->is_buffer_copy_shader);
    return true;
}

bool Ps4SpirvContext::TryEmitBufferStride(const Ir::Inst& inst, const Ir::MemInfo& mem, u32 slot,
                                          Sirit::Id& out_id) {
    if (ready_ != nullptr || IsDynamicBdaLoadSlot(slot)) {
        // Ready extracts stride from the runtime V# word 1[29:16].
        if (mem.resource_arg == Ir::NoArg) {
            return false;
        }
        const auto args = program_.Args(inst);
        if (mem.resource_arg + 1 >= args.size()) {
            return false;
        }
        const Sirit::Id v1 = AsU32(Value(args[mem.resource_arg + 1]));
        out_id = module_.OpBitFieldUExtract(T(Basic::U32), v1, ConstU32(16u), ConstU32(14u));
        return true;
    }
    if (slot >= plan_.resources.size()) {
        return false;
    }
    const Plan::Resource& resource = plan_.resources[slot];
    if (resource.source_count < 2) {
        Fail("buffer_stride", "resource " + std::to_string(slot) + " has no V# word 1");
        out_id = ConstU32(0u);
        return true;
    }
    const Plan::DwordSource& source = resource.sources[1];
    Sirit::Id dword{};
    if (source.kind == Plan::RefKind::Immediate) {
        dword = ConstU32(u32(source.value));
    } else if (source.kind == Plan::RefKind::UserData && source.modified == 0) {
        const u32 index = source.offset / 4u;
        const u32 slot_index = source.table ? index : source.root + index;
        if (source.table) {
            const Sirit::Id pointer = module_.OpAccessChain(
                Ptr(spv::StorageClass::StorageBuffer, T(Basic::U32)), ConstantVar(source.root),
                ConstU32(0), ConstU32(slot_index));
            dword = module_.OpLoad(T(Basic::U32), pointer);
        } else {
            dword = UserDataWord(slot_index);
        }
    } else {
        Fail("buffer_stride", "resource " + std::to_string(slot) + " has a dynamic V# stride");
        out_id = ConstU32(0u);
        return true;
    }
    out_id = module_.OpBitFieldUExtract(T(Basic::U32), dword, ConstU32(16u), ConstU32(14u));
    return true;
}

bool Ps4SpirvContext::TryEmitShared(const Ir::Inst& inst, const Ir::MemInfo& mem,
                                    bool& handled) {
    handled = false;
    if (stage_ == Stage::Hull || stage_ == Stage::Domain) {
        handled = true;
        return EmitTessShared(inst, mem);
    }
    if (stage_ == Stage::Local && mem.kind == Ir::MemKind::SharedStore) {
        handled = true;
        return EmitLocalStore(inst, mem);
    }
    return true;
}

bool Ps4SpirvContext::TryEmitDataShareCounter(const Ir::Inst& inst, const Ir::MemInfo& mem,
                                              bool append, bool& handled) {
    handled = true;
    return EmitDataShareCounter(inst, mem, append);
}

bool Ps4SpirvContext::TryLoadImage(const Ir::Inst& inst, const Ir::MemInfo& mem, u32 slot,
                                   Sirit::Id image_type, Sirit::Id& out_id) {
    if (ready_ == nullptr || !ready_->allow_images) {
        return false;
    }
    out_id = ReadyLoadImage(inst, mem, slot, image_type);
    return true;
}

bool Ps4SpirvContext::TryLoadSampler(const Ir::Inst& inst, const Ir::MemInfo& mem, u32 slot,
                                     Sirit::Id& out_id) {
    if (ready_ != nullptr) {
        if (!ready_->allow_images) {
            return false;
        }
        out_id = ReadyLoadSampler(inst, mem, slot);
        return true;
    }
    if (slot == Plan::NoSlot && !bb_env_off("BB_V2_DYNAMIC_SAMPLER")) {
        const Sirit::Id sampler_type = module_.TypeSampler();
        if (dynamic_sampler_var_.value == 0) {
            const Sirit::Id ptr = Ptr(spv::StorageClass::UniformConstant, sampler_type);
            dynamic_sampler_var_ =
                module_.AddGlobalVariable(ptr, spv::StorageClass::UniformConstant);
            module_.Name(dynamic_sampler_var_, "dynamic_fallback_sampler");
            module_.Decorate(dynamic_sampler_var_, spv::Decoration::DescriptorSet, 0u);
            module_.Decorate(
                dynamic_sampler_var_, spv::Decoration::Binding,
                ::Shader::AbiV2::DynamicSamplerBindingForSlot(BindingSlot(stage_)));
        }
        out_id = module_.OpLoad(sampler_type, dynamic_sampler_var_);
        return true;
    }
    return false;
}

bool Ps4SpirvContext::RequiresNonUniformSampledImage(const Ir::Inst& inst,
                                                     const Ir::MemInfo& mem) const {
    if (ready_ == nullptr || !ready_->allow_images) {
        return false;
    }
    return !ready_->uniform_index || !ReadySharpUniform(inst, mem, true) ||
           !ReadySharpUniform(inst, mem, false);
}

Sirit::Id Ps4SpirvContext::ReadSceneJitter() {
    const auto storage = spv::StorageClass::StorageBuffer;
    const auto vec2 = Vec(T(Basic::F32), 2);
    const auto block = module_.TypeStruct(vec2);
    module_.Decorate(block, spv::Decoration::Block);
    module_.MemberDecorate(block, 0u, spv::Decoration::Offset, 0u);
    const auto buffer = module_.AddGlobalVariable(Ptr(storage, block), storage);
    module_.Name(buffer, "scene_jitter");
    module_.Decorate(buffer, spv::Decoration::DescriptorSet,
                     ready_ != nullptr ? Shader::AbiV2::ReadySet : 0u);
    module_.Decorate(buffer, spv::Decoration::Binding,
                     ready_ != nullptr ? Shader::AbiV2::ReadySceneJitterBinding
                                       : Shader::AbiV2::SceneJitterBinding);
    module_.Decorate(buffer, spv::Decoration::NonWritable);
    return module_.OpLoad(vec2,
                          module_.OpAccessChain(Ptr(storage, vec2), buffer, ConstU32(0)));
}

Sirit::Id Ps4SpirvContext::ReadClipPlaneWord(u32 word) {
    if (ready_ != nullptr && ready_->gpu_flat_prep) {
        return ReadyRowWord(Shader::AbiV2::ReadyGpuRowClipPlanesOffset(ready_->multistage) +
                            word * sizeof(u32));
    }
    const auto storage = spv::StorageClass::StorageBuffer;
    if (clip_planes_var_.value == 0) {
        clip_planes_var_ = module_.AddGlobalVariable(Ptr(storage, BufferStruct()), storage);
        module_.Name(clip_planes_var_, "user_clip_planes");
        module_.Decorate(clip_planes_var_, spv::Decoration::DescriptorSet, 0u);
        module_.Decorate(clip_planes_var_, spv::Decoration::Binding,
                         Shader::AbiV2::UserClipPlanesBinding);
        module_.Decorate(clip_planes_var_, spv::Decoration::NonWritable);
    }
    const auto type = T(Basic::U32);
    return module_.OpLoad(type, module_.OpAccessChain(Ptr(storage, type), clip_planes_var_,
                                                      ConstU32(0), ConstU32(word)));
}

bool Ps4SpirvContext::TryReadMotionParam(Sirit::Id& out_id) {
    if (ready_ != nullptr && ready_->gpu_flat_prep && ready_->motion_param_from_row) {
        out_id = ReadyRowWord(::Shader::AbiV2::ReadyGpuRowMotionParamOffset(ready_->multistage));
        return true;
    }
    return false;
}

bool Ps4SpirvContext::TryReadFlatUserData(u32 index, Sirit::Id& out_id) {
    return TryEmitFlatWord(index, out_id);
}

bool Ps4SpirvContext::TryReadPushWord(u32 member, Sirit::Id& out_id) {
    if (ready_ != nullptr) {
        out_id = ReadyPushWord(member);
        return true;
    }
    return false;
}

bool Ps4SpirvContext::TryGetCustomPushBlock(Sirit::Id& out_id) {
    if (ready_ != nullptr) {
        out_id = ReadyPush();
        return true;
    }
    return false;
}

bool Ps4SpirvContext::TryEmitExport(u32 /*block_order*/, const Ir::Inst& inst,
                                    const Ir::MemInfo& mem, bool& handled) {
    handled = false;
    (void)inst;
    (void)mem;
    return true;
}

bool Ps4SpirvContext::TryEmitImageAtomic(const Ir::Inst& /*inst*/, const Ir::MemInfo& /*mem*/,
                                         bool& handled) {
    handled = false;
    return true;
}

bool Ps4SpirvContext::TryEmitUserDataWord(u32 index, Sirit::Id& out_id) {
    if (ready_ == nullptr) {
        return false;
    }
    if (index >= 16) {
        Fail("ready_ud", "user-data register outside the Ready push block");
        out_id = ConstU32(0);
        return true;
    }
    const bool vertex_ud = IsVertexClass(stage_);
    if (IsAuxReadyStage()) {
        if (index < 16 && ready_aux_ud_vars_[index].value != 0) {
            out_id = module_.OpLoad(T(Basic::U32), ready_aux_ud_vars_[index]);
            return true;
        }
        out_id = ReadyRowWord(
            ::Shader::AbiV2::ReadyAuxUdOffset(u32(ReadyAuxSlot()), index));
        return true;
    }
    if (ready_->gpu_flat_prep) {
        const u32 ud_base =
            vertex_ud ? ::Shader::AbiV2::ReadyGpuRowVsUdOffset(ready_->multistage)
                      : ::Shader::AbiV2::ReadyGpuRowPsUdOffset(ready_->multistage);
        out_id = ReadyRowWord(ud_base + index * 4u);
        return true;
    }
    const u32 member = vertex_ud ? 0u : 1u;
    const Sirit::Id ptr = module_.OpAccessChain(
        Ptr(spv::StorageClass::PushConstant, T(Basic::U32)), ReadyPush(), ConstU32(member),
        ConstU32(index));
    out_id = module_.OpLoad(T(Basic::U32), ptr);
    return true;
}

bool Ps4SpirvContext::TryEmitFlatWord(u32 index, Sirit::Id& out_id) {
    if (ready_ != nullptr) {
        return TryEmitUserDataWord(index, out_id);
    }
    return false;
}

// -------------------------------------------------------------------------------------------
// Ring / Geometry / Local / PS4 Fragment / Vertex Input helpers
// -------------------------------------------------------------------------------------------

bool Ps4SpirvContext::EmitRingStore(const Ir::Inst& inst, const Ir::MemInfo& mem) {
    const auto args = program_.Args(inst);
    for (u32 word = 0; word < mem.data_words; ++word) {
        const u32 offset = mem.offset + word * 4;
        if (offset % 4 != 0) {
            return Fail("export_target", "ES ring offset " + std::to_string(offset));
        }
        const Sirit::Id value = Value(args[mem.data_arg + word]);
        if (offset < 16) {
            WriteComponent(PositionOutput(), offset / 4, value);
            continue;
        }
        const u32 location = offset / 16 - 1;
        if (location >= 32) {
            return Fail("export_target", "ES ring parameter " + std::to_string(location));
        }
        const Sirit::Id var = VertexOutput(location);
        if (var.value == 0) {
            return false;
        }
        WriteComponent(var, (offset / 4) % 4, value);
    }
    return true;
}

bool Ps4SpirvContext::EmitGeometryLoad(const Ir::Inst& inst, const Ir::MemInfo& mem) {
    if ((mem.size != 0 && mem.size != 4) || mem.words != 1) {
        return Fail("geometry_ring", "load size " + std::to_string(mem.size));
    }
    if (mem.offset != 0) {
        return Fail("geometry_ring", "ring load offset " + std::to_string(mem.offset));
    }
    const auto args = program_.Args(inst);
    u32 soffset = 0;
    if (mem.soffset_arg == Ir::NoArg || !LocalConstantBits(program_, args[mem.soffset_arg], soffset)) {
        return Fail("geometry_ring", "ring load without a constant bucket");
    }
    const u32 bucket = soffset / 256;
    u32 vertex_arg = Ir::NoArg;
    if ((mem.flags & Ir::MemIdxen) != 0) {
        vertex_arg = mem.index_arg;
    } else if ((mem.flags & Ir::MemOffen) != 0) {
        vertex_arg = mem.address_arg;
    }
    if (vertex_arg == Ir::NoArg || vertex_arg >= args.size()) {
        return Fail("geometry_ring", "ring load without a vertex index");
    }
    const Sirit::Id vertex =
        module_.OpShiftRightLogical(T(Basic::U32), AsU32(Value(args[vertex_arg])), ConstU32(2));
    const u32 component = bucket % 4;
    Sirit::Id value{};
    if (bucket < 4) {
        value = GeometryPosition(vertex, component);
    } else {
        const u32 location = bucket / 4 - 1;
        if (location >= 32) {
            return Fail("geometry_ring", "ring input parameter " + std::to_string(location));
        }
        value = GeometryInputComponent(location, vertex, component);
    }
    if (inst.result != Ir::NoValue) {
        SetValue(inst.result, value, T(Basic::U32));
    }
    return true;
}

bool Ps4SpirvContext::EmitGeometryStore(const Ir::Inst& inst, const Ir::MemInfo& mem) {
    if (mem.size != 0 && mem.size != 4) {
        return Fail("geometry_ring", "store size " + std::to_string(mem.size));
    }
    const auto args = program_.Args(inst);
    const u32 component_stride = geometry_->ring_vertices * 4;
    const u32 output_size = geometry_->output_vertices * geometry_->dwords_per_vertex * 4;
    for (u32 word = 0; word < mem.data_words; ++word) {
        const u32 offset = mem.offset + word * 4;
        const u32 ring_offset =
            (((offset / component_stride) * component_stride) % output_size) * 16;
        const GeometryOutput* output = nullptr;
        for (const GeometryOutput& candidate : geometry_->outputs) {
            if (candidate.ring_offset == ring_offset) {
                output = &candidate;
                break;
            }
        }
        if (output == nullptr) {
            return Fail("geometry_ring", "ring offset " + std::to_string(ring_offset));
        }
        const Sirit::Id value = Value(args[mem.data_arg + word]);
        if (output->position) {
            WriteComponent(PositionOutput(), output->component, value);
        } else {
            const Sirit::Id var = VertexOutput(output->location);
            if (var.value == 0) {
                return false;
            }
            WriteComponent(var, output->component, value);
        }
    }
    return true;
}

bool Ps4SpirvContext::EmitLocalStore(const Ir::Inst& inst, const Ir::MemInfo& mem) {
    if (mem.kind != Ir::MemKind::SharedStore || mem.data_arg == Ir::NoArg) {
        return Fail("shared_or_atomic", "local stage memory form");
    }
    const auto args = program_.Args(inst);
    u32 address = 0;
    const u32 address_value = mem.address_arg != Ir::NoArg ? args[mem.address_arg] : Ir::NoValue;
    if (!LocalConstantBits(program_, address_value, address, 0, true)) {
        return Fail("shared_or_atomic", MemName(program_, mem) + " local store address");
    }
    const u32 bytes = mem.size != 0 ? mem.size : 4;
    const u32 element_words = (bytes + 3) / 4;
    const bool dual = (mem.flags & Ir::MemDual) != 0;
    const u32 scale = bytes * ((mem.flags & Ir::MemStride) != 0 ? 64u : 1u);
    u32 data = mem.data_arg;
    for (u32 lane = 0; lane < (dual ? 2u : 1u); ++lane) {
        if (data + element_words > args.size()) {
            return Fail("shared_or_atomic", "local store data operands");
        }
        const u32 offset = address + (dual ? u32(lane == 0 ? mem.ds_offset0 : mem.ds_offset1) *
                                                 scale
                                           : u32(mem.ds_offset));
        for (u32 word = 0; word < element_words; ++word) {
            const u32 component = offset + word * 4;
            if (component % 4 != 0) {
                return Fail("shared_or_atomic",
                            "local store offset " + std::to_string(component));
            }
            const u32 location = component / 16;
            if (location >= 32) {
                return Fail("export_param", "LS patch attribute " + std::to_string(location));
            }
            const Sirit::Id var = VertexOutput(location);
            if (var.value == 0) {
                return false;
            }
            WriteComponent(var, (component / 4) % 4, Value(args[data + word]));
        }
        data += element_words;
    }
    return true;
}

Sirit::Id Ps4SpirvContext::FragmentBarycentricValue(spv::BuiltIn builtin, u32 component) {
    const bool pull_model = builtin == spv::BuiltIn::BaryCoordPullModelAMD;
    const u32 width = pull_model ? 3u : 2u;
    const Sirit::Id var = FragmentBuiltin(builtin, Vec(T(Basic::F32), width));
    const Sirit::Id pointer = module_.OpAccessChain(
        Ptr(spv::StorageClass::Input, T(Basic::F32)), var, ConstU32(component));
    return AsU32(NoteType(module_.OpLoad(T(Basic::F32), pointer), T(Basic::F32)));
}

Sirit::Id Ps4SpirvContext::FragmentBarycentricKhr(BaryKind kind, u32 component) {
    if (kind == BaryKind::LineStipple) {
        return Undef(T(Basic::U32));
    }
    const Sirit::Id f32 = T(Basic::F32);
    const Sirit::Id vec3 = Vec(f32, 3);
    const bool nopersp = kind == BaryKind::NoPersp || kind == BaryKind::NoPerspCentroid ||
                         kind == BaryKind::NoPerspSample;
    const Sirit::Id var = FragmentBuiltin(
        nopersp ? spv::BuiltIn::BaryCoordNoPerspKHR : spv::BuiltIn::BaryCoordKHR, vec3);
    if (kind == BaryKind::PullModel) {
        const Sirit::Id inv_w = FragCoordComponent(3u);
        if (component >= 2) {
            return AsU32(inv_w);
        }
        const Sirit::Id ij = NoteType(
            module_.OpCompositeExtract(f32, module_.OpLoad(vec3, var), component + 1), f32);
        return AsU32(NoteType(module_.OpFMul(f32, ij, inv_w), f32));
    }
    Sirit::Id value{};
    if (kind == BaryKind::SmoothCentroid || kind == BaryKind::NoPerspCentroid) {
        module_.AddCapability(spv::Capability::InterpolationFunction);
        value = module_.OpInterpolateAtCentroid(vec3, var);
    } else if (kind == BaryKind::SmoothSample || kind == BaryKind::NoPerspSample) {
        module_.AddCapability(spv::Capability::InterpolationFunction);
        const Sirit::Id sample = module_.OpLoad(
            T(Basic::U32), FragmentBuiltin(spv::BuiltIn::SampleId, T(Basic::U32)));
        value = module_.OpInterpolateAtSample(vec3, var, sample);
    } else {
        value = module_.OpLoad(vec3, var);
    }
    return AsU32(NoteType(module_.OpCompositeExtract(f32, value, component + 1), f32));
}

Sirit::Id Ps4SpirvContext::FragmentInputValue(u32 vgpr) {
    const Sirit::Id u32_type = T(Basic::U32);
    if (fragment_ == nullptr) {
        return Undef(u32_type);
    }
    const auto barycentric = [&](BaryKind bary_kind, u32 comp) -> Sirit::Id {
        switch (fragment_->barycentrics) {
        case BarycentricMode::Amd:
            return FragmentBarycentricValue(AmdBuiltin(bary_kind), comp);
        case BarycentricMode::Khr:
            return FragmentBarycentricKhr(bary_kind, comp);
        case BarycentricMode::None:
            return Undef(u32_type);
        }
        return Undef(u32_type);
    };
    BaryKind kind{};
    u32 comp = 0;
    u32 first = 0;
    if (BarycentricAt(*fragment_, vgpr, kind, comp, first)) {
        return barycentric(kind, comp);
    }
    u32 at = BarycentricVgprCount(*fragment_);
    const auto coord = [&](bool allocated, bool enabled, u32 component) -> Sirit::Id {
        if (!allocated) {
            return Sirit::Id{};
        }
        if (vgpr != at++) {
            return Sirit::Id{};
        }
        if (!enabled) {
            return ConstU32(0);
        }
        if (component == 3) {
            return AsU32(NoteType(
                module_.OpFDiv(T(Basic::F32), ConstF32(1.0f), FragCoordComponent(3u)),
                T(Basic::F32)));
        }
        return AsU32(FragCoordComponent(component));
    };
    if (const Sirit::Id id = coord(fragment_->pos_x, fragment_->en_pos_x, 0u); id.value != 0)
        return id;
    if (const Sirit::Id id = coord(fragment_->pos_y, fragment_->en_pos_y, 1u); id.value != 0)
        return id;
    if (const Sirit::Id id = coord(fragment_->pos_z, fragment_->en_pos_z, 2u); id.value != 0)
        return id;
    if (const Sirit::Id id = coord(fragment_->pos_w, fragment_->en_pos_w, 3u); id.value != 0)
        return id;

    if (fragment_->front_face && vgpr == at++) {
        if (!fragment_->en_front_face) {
            return ConstU32(0);
        }
        const Sirit::Id front = module_.OpLoad(
            T(Basic::Bool), FragmentBuiltin(spv::BuiltIn::FrontFacing, T(Basic::Bool)));
        if (fragment_->front_face_all_bits) {
            return module_.OpSelect(u32_type, front, ConstU32(1), ConstU32(0));
        }
        return AsU32(NoteType(
            module_.OpSelect(T(Basic::F32), front, ConstF32(1.0f), ConstF32(-1.0f)),
            T(Basic::F32)));
    }
    if (fragment_->ancillary && vgpr == at++) {
        if (!fragment_->en_ancillary) {
            return ConstU32(0);
        }
        const Sirit::Id sample = module_.OpLoad(
            u32_type, FragmentBuiltin(spv::BuiltIn::SampleId, u32_type));
        const Sirit::Id layer = module_.OpLoad(
            u32_type, FragmentBuiltin(spv::BuiltIn::Layer, u32_type));
        const Sirit::Id sample_bits = module_.OpShiftLeftLogical(
            u32_type, module_.OpBitwiseAnd(u32_type, sample, ConstU32(0xFu)), ConstU32(8u));
        const Sirit::Id layer_bits = module_.OpShiftLeftLogical(
            u32_type, module_.OpBitwiseAnd(u32_type, layer, ConstU32(0x7FFu)), ConstU32(16u));
        return module_.OpBitwiseOr(u32_type, sample_bits, layer_bits);
    }
    if (fragment_->sample_coverage && vgpr == at++) {
        if (!fragment_->en_sample_coverage) {
            return ConstU32(0);
        }
        const u32 samples = std::clamp<u32>(fragment_->num_samples, 1u, 16u);
        Sirit::Id coverage = ConstU32(1u);
        if (samples > 1) {
            const Sirit::Id mask_type = module_.TypeArray(u32_type, ConstU32(1u));
            const Sirit::Id var = FragmentBuiltin(spv::BuiltIn::SampleMask, mask_type);
            const Sirit::Id pointer = module_.OpAccessChain(
                Ptr(spv::StorageClass::Input, u32_type), var, ConstU32(0u));
            coverage = module_.OpBitwiseAnd(
                u32_type, module_.OpLoad(u32_type, pointer), ConstU32((1u << samples) - 1u));
        }
        const Sirit::Id helper = module_.OpLoad(
            T(Basic::Bool), FragmentBuiltin(spv::BuiltIn::HelperInvocation, T(Basic::Bool)));
        return module_.OpSelect(u32_type, helper, ConstU32(0), coverage);
    }
    return Undef(u32_type);
}

Sirit::Id Ps4SpirvContext::VertexAttributeComponent(const VertexInputAttribute& attribute,
                                                    u32 component) {
    if (vertex_ != nullptr) {
        for (u32 i = 0; i < u32(vertex_->attributes.size()); ++i) {
            const auto& a = vertex_->attributes[i];
            if (a.location == attribute.location && a.dest_vgpr == attribute.dest_vgpr) {
                return b_.VertexAttributeComponentByIndex(i, component);
            }
        }
    }
    return Undef(T(Basic::F32));
}

Sirit::Id Ps4SpirvContext::VertexInputValuePs4(u32 vgpr) {
    if (vertex_ != nullptr && !vertex_->pulled.empty() && vertex_pull_fn_.value != 0) {
        for (u32 i = u32(vertex_->pulled.size()); i-- > 0;) {
            const auto& a = vertex_->pulled[i];
            if (vgpr >= a.dest_vgpr && vgpr - a.dest_vgpr < 4) {
                return PulledVertexComponent(i, vgpr - a.dest_vgpr);
            }
        }
    }
    for (auto it = vertex_->attributes.rbegin(); it != vertex_->attributes.rend(); ++it) {
        if (vgpr < it->dest_vgpr || vgpr - it->dest_vgpr >= 4) {
            continue;
        }
        const u32 selector = u32(it->swizzle.array[vgpr - it->dest_vgpr]);
        if (selector == u32(Gcn::CompSwizzle::Zero)) {
            return ConstU32(0);
        }
        if (selector == u32(Gcn::CompSwizzle::One)) {
            return ConstU32(0x3F800000u);
        }
        if (selector < u32(Gcn::CompSwizzle::Red)) {
            return ConstU32(0);
        }
        return AsU32(VertexAttributeComponent(*it, selector - u32(Gcn::CompSwizzle::Red)));
    }
    const Sirit::Id u32_type = T(Basic::U32);
    switch (vgpr) {
    case 0: {
        const Sirit::Id vertex_id = VertexBuiltin(spv::BuiltIn::VertexIndex);
        if (!vertex_->subtract_base_vertex) {
            return vertex_id;
        }
        return module_.OpISub(u32_type, vertex_id, VertexBuiltin(spv::BuiltIn::BaseVertex));
    }
    case 1:
    case 2: {
        const u32 ordinal = vgpr - 1;
        if (vertex_->num_input_vgprs <= ordinal) {
            return Undef(u32_type);
        }
        const u32 step_rate = vgpr == 1 ? vertex_->step_rate_0 : vertex_->step_rate_1;
        if (step_rate == 0) {
            return ConstU32(0);
        }
        return module_.OpUDiv(u32_type, VertexBuiltin(spv::BuiltIn::InstanceIndex),
                              ConstU32(step_rate));
    }
    case 3: {
        if (vertex_->num_input_vgprs <= 2) {
            return Undef(u32_type);
        }
        const Sirit::Id instance_id = VertexBuiltin(spv::BuiltIn::InstanceIndex);
        if (!vertex_->subtract_base_instance) {
            return instance_id;
        }
        return module_.OpISub(u32_type, instance_id, VertexBuiltin(spv::BuiltIn::BaseInstance));
    }
    default:
        return Undef(u32_type);
    }
}

// -------------------------------------------------------------------------------------------
// Public PS4 entry points: Spirv::Generate & Compatibility Wrappers
// -------------------------------------------------------------------------------------------

bool BindlessCompatible(const Plan::Plan& plan, Stage stage,
                        const std::vector<ImageSpecialization>* images_specs, bool all) {
    if (stage != Stage::Fragment) {
        return false;
    }
    u32 images = 0;
    u32 eligible_images = 0;
    u32 samplers = 0;
    for (const auto& resource : plan.resources) {
        if (resource.kind == Plan::ResourceKind::Image) {
            const bool storage = (resource.usage & Plan::UsageStore) != 0;
            if (storage ||
                (resource.usage & (Plan::UsageSample | Plan::UsageGather | Plan::UsageLoad)) == 0) {
                return false;
            }
            ++images;
            if (ImageBindlessEligible(
                    resource, FindImageSpecialization(images_specs, resource.slot), all)) {
                ++eligible_images;
            }
        } else if (resource.kind == Plan::ResourceKind::Sampler) {
            ++samplers;
        }
    }
    return eligible_images != 0 && images <= ::Shader::AbiV2::BindlessMaxStageImages &&
           samplers <= ::Shader::AbiV2::BindlessMaxStageSamplers;
}

bool TableCompatible(const Plan::Plan& plan, bool allow_writable, bool allow_formatted) {
    if (!plan.dynamic.empty()) {
        return false;
    }
    u32 buffers = 0;
    u32 unsupported = 0;
    if (!allow_writable) {
        unsupported |= Plan::UsageWrite | Plan::UsageAtomic | Plan::UsageStore;
    }
    if (!allow_formatted) {
        unsupported |= Plan::UsageFormatted;
    }
    for (const auto& resource : plan.resources) {
        if (IsDynamicReadOnlyGraphicsPlanResource(resource) ||
            IsDynamicSamplerPlanResource(resource)) {
            return false;
        }
        if (resource.kind == Plan::ResourceKind::Buffer) {
            if ((resource.usage & unsupported) != 0) {
                return false;
            }
            if (++buffers > ::Shader::AbiV2::TableStageBuffers) {
                return false;
            }
        } else if (resource.kind == Plan::ResourceKind::Gds ||
                   resource.kind == Plan::ResourceKind::Shared) {
            return false;
        }
    }
    return true;
}

BindlessInfo BindlessInfoFor(const Plan::Plan& plan) {
    BindlessInfo info{
        .image_binding = ::Shader::AbiV2::BindlessImageBinding2D,
        .sampler_binding = ::Shader::AbiV2::BindlessSamplerBinding,
        .push_offset = ::Shader::AbiV2::BindlessPushOffset,
    };
    for (const auto& resource : plan.resources) {
        if (resource.kind == Plan::ResourceKind::Image) {
            ++info.image_count;
        } else if (resource.kind == Plan::ResourceKind::Sampler) {
            ++info.sampler_count;
        }
    }
    return info;
}

namespace {

void PatchAuxTessForwardReadyRow(std::vector<u32>& words, AuxTessKind kind) {
    if (words.size() <= 5u) {
        return;
    }
    const bool is_tcs = (kind != AuxTessKind::PassthroughTES);
    u32 bound = words[3];
    u32 t_u32 = 0;
    u32 t_s32 = 0;
    u32 c_zero_s32 = 0;
    u32 var_invoc_id = 0;

    std::vector<std::pair<u32, u32>> builtin_decs;
    std::size_t entry_point_idx = 0;
    std::size_t last_decorate_end = 0;
    std::size_t first_function_idx = 0;
    std::size_t first_return_idx = 0;

    std::size_t i = 5u;
    while (i < words.size()) {
        const u32 wc = words[i] >> 16;
        const u32 op = words[i] & 0xFFFFu;
        if (wc == 0u || i + wc > words.size()) {
            return;
        }
        if (op == static_cast<u32>(spv::Op::OpEntryPoint) && entry_point_idx == 0u) {
            entry_point_idx = i;
        } else if (op == static_cast<u32>(spv::Op::OpDecorate) ||
                   op == static_cast<u32>(spv::Op::OpMemberDecorate)) {
            last_decorate_end = i + wc;
            if (op == static_cast<u32>(spv::Op::OpDecorate) && wc >= 4u &&
                words[i + 2u] == static_cast<u32>(spv::Decoration::BuiltIn)) {
                builtin_decs.emplace_back(words[i + 1u], words[i + 3u]);
            }
        } else if (op == static_cast<u32>(spv::Op::OpTypeInt) && wc == 4u && words[i + 2u] == 32u) {
            if (words[i + 3u] == 0u && t_u32 == 0u) {
                t_u32 = words[i + 1u];
            } else if (words[i + 3u] == 1u && t_s32 == 0u) {
                t_s32 = words[i + 1u];
            }
        } else if (op == static_cast<u32>(spv::Op::OpConstant) && wc == 4u &&
                   words[i + 1u] == t_s32 && words[i + 3u] == 0u && c_zero_s32 == 0u) {
            c_zero_s32 = words[i + 2u];
        } else if (op == static_cast<u32>(spv::Op::OpFunction) && first_function_idx == 0u) {
            first_function_idx = i;
        } else if (op == static_cast<u32>(spv::Op::OpReturn) && first_return_idx == 0u) {
            first_return_idx = i;
        }
        i += wc;
    }
    for (const auto& [target, bi] : builtin_decs) {
        if (bi == static_cast<u32>(spv::BuiltIn::InvocationId)) {
            var_invoc_id = target;
            break;
        }
    }
    if (t_u32 == 0u || t_s32 == 0u || c_zero_s32 == 0u || entry_point_idx == 0u ||
        last_decorate_end == 0u || first_function_idx == 0u || first_return_idx == 0u ||
        (is_tcs && var_invoc_id == 0u)) {
        return;
    }

    const auto alloc_id = [&]() noexcept { return bound++; };
    const auto spv_op = [](spv::Op op, u32 wc) noexcept {
        return (wc << 16) | static_cast<u32>(op);
    };

    const u32 c32_id = alloc_id();
    const u32 arr_in_id = alloc_id();
    const u32 ptr_in_arr_id = alloc_id();
    const u32 ptr_in_u32_id = alloc_id();
    const u32 in_row_var_id = alloc_id();

    u32 c4_id = 0;
    u32 arr_out_id = 0;
    u32 ptr_out_arr_id = 0;
    if (is_tcs) {
        c4_id = alloc_id();
        arr_out_id = alloc_id();
        ptr_out_arr_id = alloc_id();
    }
    const u32 ptr_out_u32_id = alloc_id();
    const u32 out_row_var_id = alloc_id();

    const u32 ac_in0_id = alloc_id();
    const u32 row0_id = alloc_id();
    const u32 inv_load_id = is_tcs ? alloc_id() : 0u;
    const u32 ac_out_id = is_tcs ? alloc_id() : 0u;

    std::vector<u32> dec_words{
        spv_op(spv::Op::OpDecorate, 4u), in_row_var_id,
        static_cast<u32>(spv::Decoration::Location), ReadyMultiDrawRowLocation,
        spv_op(spv::Op::OpDecorate, 3u), in_row_var_id,
        static_cast<u32>(spv::Decoration::Flat),
        spv_op(spv::Op::OpDecorate, 4u), out_row_var_id,
        static_cast<u32>(spv::Decoration::Location), ReadyMultiDrawRowLocation,
        spv_op(spv::Op::OpDecorate, 3u), out_row_var_id,
        static_cast<u32>(spv::Decoration::Flat),
    };

    std::vector<u32> decl_words{
        spv_op(spv::Op::OpConstant, 4u), t_u32, c32_id, 32u,
        spv_op(spv::Op::OpTypeArray, 4u), arr_in_id, t_u32, c32_id,
        spv_op(spv::Op::OpTypePointer, 4u), ptr_in_arr_id,
        static_cast<u32>(spv::StorageClass::Input), arr_in_id,
        spv_op(spv::Op::OpTypePointer, 4u), ptr_in_u32_id,
        static_cast<u32>(spv::StorageClass::Input), t_u32,
        spv_op(spv::Op::OpVariable, 4u), ptr_in_arr_id, in_row_var_id,
        static_cast<u32>(spv::StorageClass::Input),
    };
    if (is_tcs) {
        decl_words.insert(decl_words.end(), {
            spv_op(spv::Op::OpConstant, 4u), t_u32, c4_id, 4u,
            spv_op(spv::Op::OpTypeArray, 4u), arr_out_id, t_u32, c4_id,
            spv_op(spv::Op::OpTypePointer, 4u), ptr_out_arr_id,
            static_cast<u32>(spv::StorageClass::Output), arr_out_id,
            spv_op(spv::Op::OpTypePointer, 4u), ptr_out_u32_id,
            static_cast<u32>(spv::StorageClass::Output), t_u32,
            spv_op(spv::Op::OpVariable, 4u), ptr_out_arr_id, out_row_var_id,
            static_cast<u32>(spv::StorageClass::Output),
        });
    } else {
        decl_words.insert(decl_words.end(), {
            spv_op(spv::Op::OpTypePointer, 4u), ptr_out_u32_id,
            static_cast<u32>(spv::StorageClass::Output), t_u32,
            spv_op(spv::Op::OpVariable, 4u), ptr_out_u32_id, out_row_var_id,
            static_cast<u32>(spv::StorageClass::Output),
        });
    }

    std::vector<u32> body_words{
        spv_op(spv::Op::OpAccessChain, 5u), ptr_in_u32_id, ac_in0_id, in_row_var_id, c_zero_s32,
        spv_op(spv::Op::OpLoad, 4u), t_u32, row0_id, ac_in0_id,
    };
    if (is_tcs) {
        body_words.insert(body_words.end(), {
            spv_op(spv::Op::OpLoad, 4u), t_s32, inv_load_id, var_invoc_id,
            spv_op(spv::Op::OpAccessChain, 5u), ptr_out_u32_id, ac_out_id, out_row_var_id,
            inv_load_id,
            spv_op(spv::Op::OpStore, 3u), ac_out_id, row0_id,
        });
    } else {
        body_words.insert(body_words.end(), {
            spv_op(spv::Op::OpStore, 3u), out_row_var_id, row0_id,
        });
    }

    // Insert from back to front so earlier indices stay exact.
    words.insert(words.begin() + static_cast<std::ptrdiff_t>(first_return_idx),
                 body_words.begin(), body_words.end());
    words.insert(words.begin() + static_cast<std::ptrdiff_t>(first_function_idx),
                 decl_words.begin(), decl_words.end());
    words.insert(words.begin() + static_cast<std::ptrdiff_t>(last_decorate_end),
                 dec_words.begin(), dec_words.end());

    const u32 ep_wc = words[entry_point_idx] >> 16;
    words[entry_point_idx] = spv_op(spv::Op::OpEntryPoint, ep_wc + 2u);
    const std::array<u32, 2> ep_add{in_row_var_id, out_row_var_id};
    words.insert(words.begin() + static_cast<std::ptrdiff_t>(entry_point_idx + ep_wc),
                 ep_add.begin(), ep_add.end());
    words[3] = bound;
}

} // namespace

std::vector<u32> EmitAuxTessShader(AuxTessKind kind, const Shader::HwFragmentRuntimeInfo& fs_info,
                                   bool forward_ready_row) {
    std::vector<u32> locations;
    locations.reserve(fs_info.num_inputs);
    for (u32 k = 0; k < fs_info.num_inputs; ++k) {
        if (!fs_info.inputs[k].IsDefault()) {
            locations.push_back(fs_info.inputs[k].param_index);
        }
    }
    std::vector<u32> words = Ps4Abi::EmitAuxTessWords(u8(kind), std::span<const u32>(locations));
    if (forward_ready_row) {
        PatchAuxTessForwardReadyRow(words, kind);
    }
    return words;
}

std::vector<u32> EmitDiscardFragmentShader(const Shader::OutputMaps& outputs) {
    std::vector<std::pair<u8, u8>> clips;
    for (u8 idx = 0; idx < 12; ++idx) {
        const u8 loc = idx >> 2;
        const u8 comp = idx & 3;
        const auto out = outputs[loc][comp];
        if (out >= Shader::Output::ClipDist0 && out <= Shader::Output::ClipDist7) {
            clips.emplace_back(loc, comp);
        }
    }
    return Ps4Abi::EmitDiscardWords(std::span<const std::pair<u8, u8>>(clips));
}

BineSpirvCustomEmitterVtable Ps4SpirvContext::MakeVtable() noexcept {
    BineSpirvCustomEmitterVtable vt{};
    vt.struct_size = static_cast<uint32_t>(sizeof(BineSpirvCustomEmitterVtable));
    vt.abi_version = BINE_SHADER_FRONTEND_ABI_VERSION;
    const auto self = [](void* ctx, BineShaderSpvBuilderHandle b) -> Ps4SpirvContext* {
        auto* c = static_cast<Ps4SpirvContext*>(ctx);
        c->Bind(b);
        return c;
    };
    const auto cself = [](const void* ctx) -> const Ps4SpirvContext* {
        return static_cast<const Ps4SpirvContext*>(ctx);
    };
    vt.check_preconditions = +[](void* ctx, BineShaderSpvBuilderHandle b) -> int {
        auto* c = static_cast<Ps4SpirvContext*>(ctx);
        c->Bind(b);
        return c->CheckPreconditions() ? 1 : 0;
    };
    vt.requires_physical_storage_buffer = +[](const void* ctx) -> int {
        return static_cast<const Ps4SpirvContext*>(ctx)->RequiresPhysicalStorageBuffer() ? 1 : 0;
    };
    vt.requires_inline_loop_control = +[](const void* ctx) -> int {
        return static_cast<const Ps4SpirvContext*>(ctx)->RequiresInlineLoopControl() ? 1 : 0;
    };
    vt.check_program_supported = +[](void* ctx, BineShaderSpvBuilderHandle b) -> int {
        auto* c = static_cast<Ps4SpirvContext*>(ctx);
        c->Bind(b);
        return c->CheckProgramSupported() ? 1 : 0;
    };
    vt.prepare_module = +[](void* ctx, BineShaderSpvBuilderHandle b) {
        auto* c = static_cast<Ps4SpirvContext*>(ctx);
        c->Bind(b);
        c->PrepareModule();
    };
    vt.declare_functions = +[](void* ctx, BineShaderSpvBuilderHandle b) {
        auto* c = static_cast<Ps4SpirvContext*>(ctx);
        c->Bind(b);
        c->DeclareFunctions();
    };
    vt.declare_entry_locals = +[](void* ctx, BineShaderSpvBuilderHandle b) {
        auto* c = static_cast<Ps4SpirvContext*>(ctx);
        c->Bind(b);
        c->DeclareEntryLocals();
    };
    vt.emit_entry_prologue = +[](void* ctx, BineShaderSpvBuilderHandle b) {
        auto* c = static_cast<Ps4SpirvContext*>(ctx);
        c->Bind(b);
        c->EmitEntryPrologue();
    };
    vt.emit_stage_prologue = +[](void* ctx, BineShaderSpvBuilderHandle b) -> int {
        auto* c = static_cast<Ps4SpirvContext*>(ctx);
        c->Bind(b);
        return c->EmitStagePrologue() ? 1 : 0;
    };
    vt.is_lowered_stage_inst = +[](const void* ctx, BineShaderSpvBuilderHandle,
                                   const BineShaderInstInfo* inst,
                                   const BineShaderMemInfo* mem) -> int {
        const auto ii = Ir::Inst::FromAbi(*inst);
        const auto mm = Ir::MemInfo::FromAbi(*mem);
        return static_cast<const Ps4SpirvContext*>(ctx)->IsLoweredStageInst(ii, mm) ? 1 : 0;
    };
    vt.check_memory_supported = +[](void* ctx, BineShaderSpvBuilderHandle b,
                                    const BineShaderInstInfo* inst, const BineShaderMemInfo* mem,
                                    int* out_handled) -> int {
        auto* c = static_cast<Ps4SpirvContext*>(ctx);
        c->Bind(b);
        bool h = false;
        const bool ok = c->CheckMemorySupported(Ir::Inst::FromAbi(*inst), Ir::MemInfo::FromAbi(*mem), h);
        if (out_handled) *out_handled = h ? 1 : 0;
        return ok ? 1 : 0;
    };
    vt.try_materialize_entry_var = +[](void* ctx, BineShaderSpvBuilderHandle b, uint32_t entry_id,
                                       uint32_t var, uint32_t ir_type, uint32_t* out_id) -> int {
        auto* c = static_cast<Ps4SpirvContext*>(ctx);
        c->Bind(b);
        Sirit::Id id{};
        if (c->TryMaterializeEntryVar(entry_id, var, static_cast<Ir::Type>(ir_type), id)) {
            if (out_id) *out_id = id.value;
            return 1;
        }
        return 0;
    };
    vt.try_emit_lazy_value = +[](void* ctx, BineShaderSpvBuilderHandle b, uint32_t value_id) -> int {
        auto* c = static_cast<Ps4SpirvContext*>(ctx);
        c->Bind(b);
        return c->TryEmitLazyValue(value_id) ? 1 : 0;
    };
    vt.try_emit_scalar_load = +[](void* ctx, BineShaderSpvBuilderHandle b,
                                  const BineShaderInstInfo* inst, const BineShaderMemInfo* mem,
                                  int* out_handled) -> int {
        auto* c = static_cast<Ps4SpirvContext*>(ctx);
        c->Bind(b);
        bool h = false;
        const bool ok = c->TryEmitScalarLoad(Ir::Inst::FromAbi(*inst), Ir::MemInfo::FromAbi(*mem), h);
        if (out_handled) *out_handled = h ? 1 : 0;
        return ok ? 1 : 0;
    };
    vt.try_emit_buffer_load = +[](void* ctx, BineShaderSpvBuilderHandle b,
                                  const BineShaderInstInfo* inst, const BineShaderMemInfo* mem,
                                  int* out_handled) -> int {
        auto* c = static_cast<Ps4SpirvContext*>(ctx);
        c->Bind(b);
        bool h = false;
        const bool ok = c->TryEmitBufferLoad(Ir::Inst::FromAbi(*inst), Ir::MemInfo::FromAbi(*mem), h);
        if (out_handled) *out_handled = h ? 1 : 0;
        return ok ? 1 : 0;
    };
    vt.try_emit_buffer_store = +[](void* ctx, BineShaderSpvBuilderHandle b,
                                   const BineShaderInstInfo* inst, const BineShaderMemInfo* mem,
                                   int* out_handled) -> int {
        auto* c = static_cast<Ps4SpirvContext*>(ctx);
        c->Bind(b);
        bool h = false;
        const bool ok = c->TryEmitBufferStore(Ir::Inst::FromAbi(*inst), Ir::MemInfo::FromAbi(*mem), h);
        if (out_handled) *out_handled = h ? 1 : 0;
        return ok ? 1 : 0;
    };
    vt.try_load_word = +[](void* ctx, BineShaderSpvBuilderHandle b, const BineShaderInstInfo* inst,
                           const BineShaderMemInfo* mem, uint32_t slot, uint32_t byte_address,
                           uint32_t* out_id) -> int {
        auto* c = static_cast<Ps4SpirvContext*>(ctx);
        c->Bind(b);
        Sirit::Id id{};
        if (c->TryLoadWord(Ir::Inst::FromAbi(*inst), Ir::MemInfo::FromAbi(*mem), slot,
                           {byte_address}, id)) {
            if (out_id) *out_id = id.value;
            return 1;
        }
        return 0;
    };
    vt.try_emit_paged_buffer_store = +[](void* ctx, BineShaderSpvBuilderHandle b, uint32_t slot,
                                         uint32_t byte_address, uint32_t val,
                                         int* out_handled) -> int {
        auto* c = static_cast<Ps4SpirvContext*>(ctx);
        c->Bind(b);
        bool h = false;
        const bool ok = c->TryEmitPagedBufferStore(slot, {byte_address}, {val}, h);
        if (out_handled) *out_handled = h ? 1 : 0;
        return ok ? 1 : 0;
    };
    vt.try_emit_buffer_stride = +[](void* ctx, BineShaderSpvBuilderHandle b,
                                    const BineShaderInstInfo* inst, const BineShaderMemInfo* mem,
                                    uint32_t slot, uint32_t* out_id) -> int {
        auto* c = static_cast<Ps4SpirvContext*>(ctx);
        c->Bind(b);
        Sirit::Id id{};
        if (c->TryEmitBufferStride(Ir::Inst::FromAbi(*inst), Ir::MemInfo::FromAbi(*mem), slot, id)) {
            if (out_id) *out_id = id.value;
            return 1;
        }
        return 0;
    };
    vt.try_emit_shared = +[](void* ctx, BineShaderSpvBuilderHandle b,
                             const BineShaderInstInfo* inst, const BineShaderMemInfo* mem,
                             int* out_handled) -> int {
        auto* c = static_cast<Ps4SpirvContext*>(ctx);
        c->Bind(b);
        bool h = false;
        const bool ok = c->TryEmitShared(Ir::Inst::FromAbi(*inst), Ir::MemInfo::FromAbi(*mem), h);
        if (out_handled) *out_handled = h ? 1 : 0;
        return ok ? 1 : 0;
    };
    vt.try_emit_data_share_counter = +[](void* ctx, BineShaderSpvBuilderHandle b,
                                         const BineShaderInstInfo* inst,
                                         const BineShaderMemInfo* mem, int append,
                                         int* out_handled) -> int {
        auto* c = static_cast<Ps4SpirvContext*>(ctx);
        c->Bind(b);
        bool h = false;
        const bool ok = c->TryEmitDataShareCounter(Ir::Inst::FromAbi(*inst),
                                                   Ir::MemInfo::FromAbi(*mem), append != 0, h);
        if (out_handled) *out_handled = h ? 1 : 0;
        return ok ? 1 : 0;
    };
    vt.try_load_image = +[](void* ctx, BineShaderSpvBuilderHandle b,
                            const BineShaderInstInfo* inst, const BineShaderMemInfo* mem,
                            uint32_t slot, uint32_t image_type, uint32_t* out_id) -> int {
        auto* c = static_cast<Ps4SpirvContext*>(ctx);
        c->Bind(b);
        Sirit::Id id{};
        if (c->TryLoadImage(Ir::Inst::FromAbi(*inst), Ir::MemInfo::FromAbi(*mem), slot,
                            {image_type}, id)) {
            if (out_id) *out_id = id.value;
            return 1;
        }
        return 0;
    };
    vt.try_load_sampler = +[](void* ctx, BineShaderSpvBuilderHandle b,
                              const BineShaderInstInfo* inst, const BineShaderMemInfo* mem,
                              uint32_t slot, uint32_t* out_id) -> int {
        auto* c = static_cast<Ps4SpirvContext*>(ctx);
        c->Bind(b);
        Sirit::Id id{};
        if (c->TryLoadSampler(Ir::Inst::FromAbi(*inst), Ir::MemInfo::FromAbi(*mem), slot, id)) {
            if (out_id) *out_id = id.value;
            return 1;
        }
        return 0;
    };
    vt.requires_non_uniform_sampled_image = +[](const void* ctx, BineShaderSpvBuilderHandle,
                                                const BineShaderInstInfo* inst,
                                                const BineShaderMemInfo* mem) -> int {
        return static_cast<const Ps4SpirvContext*>(ctx)->RequiresNonUniformSampledImage(
                   Ir::Inst::FromAbi(*inst), Ir::MemInfo::FromAbi(*mem))
                   ? 1
                   : 0;
    };
    vt.try_read_scene_jitter = +[](void* ctx, BineShaderSpvBuilderHandle b,
                                   uint32_t* out_id) -> int {
        auto* c = static_cast<Ps4SpirvContext*>(ctx);
        c->Bind(b);
        *out_id = c->ReadSceneJitter().value;
        return 1;
    };
    vt.try_read_clip_plane_word = +[](void* ctx, BineShaderSpvBuilderHandle b, uint32_t word,
                                      uint32_t* out_id) -> int {
        auto* c = static_cast<Ps4SpirvContext*>(ctx);
        c->Bind(b);
        *out_id = c->ReadClipPlaneWord(word).value;
        return 1;
    };
    vt.try_read_motion_param = +[](void* ctx, BineShaderSpvBuilderHandle b,
                                   uint32_t* out_id) -> int {
        auto* c = static_cast<Ps4SpirvContext*>(ctx);
        c->Bind(b);
        Sirit::Id id{};
        if (c->TryReadMotionParam(id)) {
            if (out_id) *out_id = id.value;
            return 1;
        }
        return 0;
    };
    vt.try_read_flat_user_data = +[](void* ctx, BineShaderSpvBuilderHandle b, uint32_t index,
                                     uint32_t* out_id) -> int {
        auto* c = static_cast<Ps4SpirvContext*>(ctx);
        c->Bind(b);
        Sirit::Id id{};
        if (c->TryReadFlatUserData(index, id)) {
            if (out_id) *out_id = id.value;
            return 1;
        }
        return 0;
    };
    vt.try_read_push_word = +[](void* ctx, BineShaderSpvBuilderHandle b, uint32_t member,
                                uint32_t* out_id) -> int {
        auto* c = static_cast<Ps4SpirvContext*>(ctx);
        c->Bind(b);
        Sirit::Id id{};
        if (c->TryReadPushWord(member, id)) {
            if (out_id) *out_id = id.value;
            return 1;
        }
        return 0;
    };
    vt.try_get_custom_push_block = +[](void* ctx, BineShaderSpvBuilderHandle b,
                                       uint32_t* out_id) -> int {
        auto* c = static_cast<Ps4SpirvContext*>(ctx);
        c->Bind(b);
        Sirit::Id id{};
        if (c->TryGetCustomPushBlock(id)) {
            if (out_id) *out_id = id.value;
            return 1;
        }
        return 0;
    };
    vt.try_emit_export = +[](void* ctx, BineShaderSpvBuilderHandle b, uint32_t block_idx,
                             const BineShaderInstInfo* inst, const BineShaderMemInfo* mem,
                             int* out_handled) -> int {
        auto* c = static_cast<Ps4SpirvContext*>(ctx);
        c->Bind(b);
        bool h = false;
        const bool ok =
            c->TryEmitExport(block_idx, Ir::Inst::FromAbi(*inst), Ir::MemInfo::FromAbi(*mem), h);
        if (out_handled) *out_handled = h ? 1 : 0;
        return ok ? 1 : 0;
    };
    vt.try_emit_image_atomic = +[](void* ctx, BineShaderSpvBuilderHandle b,
                                   const BineShaderInstInfo* inst, const BineShaderMemInfo* mem,
                                   int* out_handled) -> int {
        auto* c = static_cast<Ps4SpirvContext*>(ctx);
        c->Bind(b);
        bool h = false;
        const bool ok =
            c->TryEmitImageAtomic(Ir::Inst::FromAbi(*inst), Ir::MemInfo::FromAbi(*mem), h);
        if (out_handled) *out_handled = h ? 1 : 0;
        return ok ? 1 : 0;
    };
    vt.try_emit_user_data_word = +[](void* ctx, BineShaderSpvBuilderHandle b, uint32_t index,
                                     uint32_t* out_id) -> int {
        auto* c = static_cast<Ps4SpirvContext*>(ctx);
        c->Bind(b);
        Sirit::Id id{};
        if (c->TryEmitUserDataWord(index, id)) {
            if (out_id) *out_id = id.value;
            return 1;
        }
        return 0;
    };
    vt.try_emit_flat_word = +[](void* ctx, BineShaderSpvBuilderHandle b, uint32_t index,
                                uint32_t* out_id) -> int {
        auto* c = static_cast<Ps4SpirvContext*>(ctx);
        c->Bind(b);
        Sirit::Id id{};
        if (c->TryEmitFlatWord(index, id)) {
            if (out_id) *out_id = id.value;
            return 1;
        }
        return 0;
    };
    (void)self;
    (void)cself;
    return vt;
}

bool Generate(const Ir::Program& program, const Ps4Abi::CfgState& cfg, const Plan::Plan& plan,
              Stage stage, std::vector<u32>& out, Error* error, const VertexExportMap* exports,
              u32 subgroup_size, const ComputeInfo* compute, const GeometryInfo* geometry,
              const TessellationInfo* tess, u32 user_data_binding, const VertexStageInfo* vertex,
              const FragmentStageInfo* fragment, u32 user_data_mask, bool user_data_vertex,
              bool buffer_offsets, const FloatModes* float_modes,
              const Inject::Program* injection, const BindlessInfo* bindless, bool table,
              bool table_draw_id, u64 program_hash, const ReadyInfo* ready,
              Ps4Abi::VsRole vs_role, const Ps4Abi::UpscaleHints* upscale,
              u32 sparse_page_shift) {
    const std::vector<ImageSpecialization>* images_specs =
        vertex != nullptr     ? &vertex->images
        : fragment != nullptr ? &fragment->images
        : compute != nullptr  ? &compute->images
                              : nullptr;
    const std::vector<SamplerSpecialization>* sampler_specs =
        vertex != nullptr     ? &vertex->samplers
        : fragment != nullptr ? &fragment->samplers
        : compute != nullptr  ? &compute->samplers
                              : nullptr;
    const bool bindless_all = fragment != nullptr && fragment->bindless_all;

    std::string interp_reason;
    std::string interp_detail;
    const StageInterfaceStorage stage_interface = BuildStageInterface(
        program, stage, program_hash, exports, subgroup_size, compute, geometry, tess,
        user_data_binding, user_data_mask, user_data_vertex, buffer_offsets, vertex, fragment,
        float_modes, bindless, table, table_draw_id, ready, vs_role, upscale, interp_reason,
        interp_detail);
    if (!interp_reason.empty()) {
        if (error != nullptr) {
            error->reason = std::move(interp_reason);
            error->detail = std::move(interp_detail);
        }
        return false;
    }

    const std::vector<BineShaderResourceBinding> resources = ConvertResources(
        program, plan, stage, compute, images_specs, sampler_specs, bindless_all, ready, upscale,
        bindless);

    Ps4SpirvContext ps4_ctx{
        program, cfg, plan, stage, exports, subgroup_size, compute, geometry,
        tess, vertex, fragment, injection, bindless, bindless_all, table, table_draw_id, ready,
        upscale, sparse_page_shift};
    DynamicFsSpecContextGuard dyn_fs_guard{};
    if (!bb_env_off("BB_GPL_FS_DYNAMIC_SPEC") && ready != nullptr && !ready->multistage) {
        DynamicFsSpecContextState init_dyn{};
        init_dyn.enabled = true;
        init_dyn.gpu_flat_prep = static_cast<bool>(ready->gpu_flat_prep);
        init_dyn.is_fragment = (stage == Stage::Fragment);
        if (init_dyn.is_fragment) {
            init_dyn.active_mrt_mask = ComputeFragmentColorExportMask(program);
            if ((fragment != nullptr && fragment->motion_vectors) || injection != nullptr) {
                init_dyn.active_mrt_mask |= 0xFFu;
            }
        }
        RegisterDynamicFsSpecContext(&ps4_ctx, init_dyn);
        dyn_fs_guard.ctx = &ps4_ctx;
    }

    const BineShaderCoreApi* api = Ps4Abi::CoreApi();
    if (api == nullptr || api->spv_emit == nullptr) {
        if (error != nullptr) {
            error->reason = "shader_core_api";
            error->detail = "missing spv_emit";
        }
        return false;
    }

    const BineSpirvCustomEmitterVtable custom_vtable = Ps4SpirvContext::MakeVtable();
    BineSpirvEmitOptions options{};
    options.struct_size = static_cast<uint32_t>(sizeof(BineSpirvEmitOptions));
    options.abi_version = BINE_SHADER_FRONTEND_ABI_VERSION;
    options.subgroup_size = stage_interface.desc.subgroup_size;
    options.spirv_magic = BinePs4::SpirvHeaderMagic();
    options.allow_image_mods = Ps4Abi::HostAllowImageMods() ? 1u : 0u;
    options.buffer_offsets = buffer_offsets ? 1u : 0u;
    options.vs_role = u8(vs_role);
    if (upscale != nullptr) {
        options.has_upscale = 1u;
        options.upscale = upscale->ToAbi();
        if (vs_role != Ps4Abi::VsRole::Unknown) {
            options.upscale.vs_role = u8(vs_role);
        }
    } else if (vs_role != Ps4Abi::VsRole::Unknown) {
        options.has_upscale = 1u;
        options.upscale = {};
        options.upscale.vs_role = u8(vs_role);
    }
    options.opaque_injection = injection;
    options.custom_vtable = &custom_vtable;
    options.custom_ctx = &ps4_ctx;

    char err_reason[256]{};
    char err_detail[512]{};
    int uses_flat_ud = 0;
    const int ok = api->spv_emit(
        program.Handle(), cfg.Handle(), resources.data(), uint32_t(resources.size()),
        plan.node_slots.data(), uint32_t(plan.node_slots.size()), plan.node_sampler_slots.data(),
        uint32_t(plan.node_sampler_slots.size()), &stage_interface.desc, &options,
        [](void* ctx, const uint32_t* words, uint32_t count) {
            static_cast<std::vector<u32>*>(ctx)->assign(words, words + count);
        },
        &out, err_reason, sizeof(err_reason), err_detail, sizeof(err_detail), &uses_flat_ud);
    if (error != nullptr) {
        error->uses_flat_ud = uses_flat_ud != 0;
        if (ok == 0) {
            error->reason = err_reason;
            error->detail = err_detail;
        }
    }
    if (ok != 0) {
        ps4_ctx.PostProcessMultiDrawSpirv(out);
        DynamicFsSpecContextState final_dyn{};
        if (GetDynamicFsSpecContext(&ps4_ctx, final_dyn) && final_dyn.enabled) {
            PostProcessDynamicColorSpecSpirv(out, final_dyn);
        }
    }
    return ok != 0;
}

} // namespace GcnV2::Spirv

namespace GcnV2::Plan {

Ps4Abi::MotionPlan AnalyzeMotionPlan(const Ps4Abi::IrProgram& program, const Plan& plan,
                                     u32 pos0_export_target) {
    std::vector<BineShaderResourceBinding> resources;
    resources.reserve(plan.resources.size());
    for (const Resource& r : plan.resources) {
        BineShaderResourceBinding d{};
        d.slot = r.slot;
        switch (r.kind) {
        case ResourceKind::Buffer: d.kind = BINE_SHADER_RESOURCE_STORAGE_BUF; break;
        case ResourceKind::Image: d.kind = BINE_SHADER_RESOURCE_SAMPLED_IMAGE; break;
        case ResourceKind::Sampler: d.kind = BINE_SHADER_RESOURCE_SAMPLER; break;
        case ResourceKind::Constant: d.kind = BINE_SHADER_RESOURCE_CONSTANT_BUF; break;
        case ResourceKind::Shared: d.kind = BINE_SHADER_RESOURCE_SHARED; break;
        case ResourceKind::Gds: d.kind = BINE_SHADER_RESOURCE_GDS; break;
        }
        d.usage_mask = r.usage;
        if (r.source_count >= 2 && r.sources[1].kind == RefKind::Immediate) {
            d.buffer_stride = (u32(r.sources[1].value) >> 16) & 0x3FFFu;
        }
        resources.push_back(d);
    }
    return Ps4Abi::AnalyzeMotionPlanAbi(program, resources, plan.node_slots, pos0_export_target);
}

Ps4Abi::UpscaleHints AnalyzeUpscale(const Ps4Abi::IrProgram& program, const Plan& plan,
                                    Spirv::Stage stage, const Spirv::VertexStageInfo* vertex,
                                    const Spirv::FragmentStageInfo* fragment) {
    std::vector<BineShaderResourceBinding> resources;
    resources.reserve(plan.resources.size());
    for (const Resource& r : plan.resources) {
        BineShaderResourceBinding d{};
        d.slot = r.slot;
        switch (r.kind) {
        case ResourceKind::Buffer: d.kind = BINE_SHADER_RESOURCE_STORAGE_BUF; break;
        case ResourceKind::Image: d.kind = BINE_SHADER_RESOURCE_SAMPLED_IMAGE; break;
        case ResourceKind::Sampler: d.kind = BINE_SHADER_RESOURCE_SAMPLER; break;
        case ResourceKind::Constant: d.kind = BINE_SHADER_RESOURCE_CONSTANT_BUF; break;
        case ResourceKind::Shared: d.kind = BINE_SHADER_RESOURCE_SHARED; break;
        case ResourceKind::Gds: d.kind = BINE_SHADER_RESOURCE_GDS; break;
        }
        d.usage_mask = r.usage;
        resources.push_back(d);
    }
    BineShaderStageInterface si{};
    si.struct_size = static_cast<uint32_t>(sizeof(BineShaderStageInterface));
    si.abi_version = BINE_SHADER_FRONTEND_ABI_VERSION;
    si.tess_constants_slot = NoSlot;
    si.base_vertex_entry_var = Ps4Abi::NoVar;
    si.base_instance_entry_var = Ps4Abi::NoVar;
    si.export_null_target = 9;
    si.export_pos0_target = 12;
    si.export_first_param_target = 32;
    si.num_color_exports = 8;
    si.native_width = 1920;
    si.native_height = 1080;
    switch (stage) {
    case Spirv::Stage::Vertex:
    case Spirv::Stage::Export:
    case Spirv::Stage::Local:
        si.stage = BINE_SHADER_STAGE_VERTEX;
        break;
    case Spirv::Stage::Fragment:
        si.stage = BINE_SHADER_STAGE_FRAGMENT;
        break;
    case Spirv::Stage::Compute:
        si.stage = BINE_SHADER_STAGE_COMPUTE;
        break;
    case Spirv::Stage::Geometry:
        si.stage = BINE_SHADER_STAGE_GEOMETRY;
        break;
    case Spirv::Stage::Hull:
        si.stage = BINE_SHADER_STAGE_TESS_CONTROL;
        break;
    case Spirv::Stage::Domain:
        si.stage = BINE_SHADER_STAGE_TESS_EVAL;
        break;
    }
    std::vector<BineShaderStageInputAttr> inputs_storage;
    std::vector<BineShaderSystemValueBinding> sys_storage;
    if (vertex != nullptr) {
        for (const auto& attr : vertex->attributes) {
            BineShaderStageInputAttr sa{};
            sa.location = attr.location;
            sa.component_mask = 0xFu;
            sa.entry_var = Ir::GcnReg::Vgpr(attr.dest_vgpr);
            for (u32 c = 0; c < 4; ++c) {
                sa.component_entry_vars[c] = Ir::GcnReg::Vgpr(attr.dest_vgpr + c);
            }
            inputs_storage.push_back(sa);
        }
    }
    if (fragment != nullptr) {
        u32 at = 0;
        at += fragment->persp_sample ? 2u : 0u;
        at += fragment->persp_center ? 2u : 0u;
        at += fragment->persp_centroid ? 2u : 0u;
        at += fragment->persp_pull_model ? 3u : 0u;
        at += fragment->linear_sample ? 2u : 0u;
        at += fragment->linear_center ? 2u : 0u;
        at += fragment->linear_centroid ? 2u : 0u;
        at += fragment->line_stipple ? 1u : 0u;
        for (u32 c = 0; c < 4; ++c) {
            const bool has = c == 0 ? fragment->pos_x
                           : c == 1 ? fragment->pos_y
                           : c == 2 ? fragment->pos_z
                                    : fragment->pos_w;
            if (has) {
                BineShaderSystemValueBinding sys{};
                sys.kind = u8(Ps4Abi::CoreSystemValueKind::FragCoord);
                sys.entry_var = Ir::GcnReg::Vgpr(at++);
                sys.component = u8(c);
                sys.enabled = 1u;
                sys_storage.push_back(sys);
            }
        }
    }
    si.inputs = inputs_storage.empty() ? nullptr : inputs_storage.data();
    si.input_count = static_cast<uint32_t>(inputs_storage.size());
    si.system_inputs = sys_storage.empty() ? nullptr : sys_storage.data();
    si.system_input_count = static_cast<uint32_t>(sys_storage.size());
    return Ps4Abi::AnalyzeUpscaleAbi(program, resources, plan.node_slots,
                                     plan.node_sampler_slots, si);
}

} // namespace GcnV2::Plan
