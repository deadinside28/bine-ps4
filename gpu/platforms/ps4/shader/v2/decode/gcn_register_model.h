// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include "bine/shader_frontend_abi.h"
#include "platform/ps4_core_api.h"

namespace GcnV2::Ir {

enum class GcnBankId : u8 {
    Sgpr = 0,
    Vgpr = 1,
    Vcc = 2,
    Exec = 3,
    Scc = 4,
    M0 = 5,
};

/// AMD GCN Southern Islands (PS4) register variable encoding and bounds.
struct GcnReg {
    static constexpr u16 InvalidVar = BINE_SHADER_FRONTEND_INVALID_VAR;
    static constexpr u16 SgprCount = 104;
    static constexpr u16 VgprCount = 256;
    static constexpr u16 VccVar = SgprCount + VgprCount;
    static constexpr u16 ExecVar = SgprCount + VgprCount + 1;
    static constexpr u16 SccVar = SgprCount + VgprCount + 2;
    static constexpr u16 M0Var = SgprCount + VgprCount + 3;
    static constexpr u16 TotalVars = SgprCount + VgprCount + 4;

    [[nodiscard]] static constexpr u16 Sgpr(u16 idx) noexcept {
        return idx < SgprCount ? idx : InvalidVar;
    }
    [[nodiscard]] static constexpr u16 Vgpr(u16 idx) noexcept {
        return idx < VgprCount ? u16(SgprCount + idx) : InvalidVar;
    }
    [[nodiscard]] static constexpr u16 Vcc() noexcept { return VccVar; }
    [[nodiscard]] static constexpr u16 Exec() noexcept { return ExecVar; }
    [[nodiscard]] static constexpr u16 Scc() noexcept { return SccVar; }
    [[nodiscard]] static constexpr u16 M0() noexcept { return M0Var; }

    [[nodiscard]] static constexpr bool IsSgpr(u16 var) noexcept { return var < SgprCount; }
    [[nodiscard]] static constexpr u16 SgprIndex(u16 var) noexcept { return var; }
    [[nodiscard]] static constexpr bool IsVgpr(u16 var) noexcept {
        return var >= SgprCount && var < SgprCount + VgprCount;
    }
    [[nodiscard]] static constexpr u16 VgprIndex(u16 var) noexcept {
        return u16(var - SgprCount);
    }
    [[nodiscard]] static constexpr bool IsVcc(u16 var) noexcept { return var == VccVar; }
    [[nodiscard]] static constexpr bool IsExec(u16 var) noexcept { return var == ExecVar; }
    [[nodiscard]] static constexpr bool IsScc(u16 var) noexcept { return var == SccVar; }
    [[nodiscard]] static constexpr bool IsM0(u16 var) noexcept { return var == M0Var; }
};

inline constexpr BineShaderRegBankDesc MakeRegBank(uint8_t id, uint8_t is_uniform, uint16_t count,
                                                   uint16_t base_var, uint32_t value_type,
                                                   const char* name_prefix) noexcept {
    BineShaderRegBankDesc b{};
    b.id = id;
    b.is_uniform = is_uniform;
    b.count = count;
    b.base_var = base_var;
    b.value_type = value_type;
    b.name_prefix = name_prefix;
    return b;
}

inline constexpr BineShaderRegisterModel kGcnAbiRegisterModel{
    .struct_size = static_cast<uint32_t>(sizeof(BineShaderRegisterModel)),
    .abi_version = BINE_SHADER_FRONTEND_ABI_VERSION,
    .native_wave_size = 64u,
    .bank_count = 6u,
    .reserved0 = 0u,
    .exec_var = GcnReg::ExecVar,
    .cond_var = GcnReg::SccVar,
    .carry_var = GcnReg::VccVar,
    .aux_var = GcnReg::M0Var,
    .total_vars = GcnReg::TotalVars,
    .banks = {
        MakeRegBank(u8(GcnBankId::Sgpr), 1u, GcnReg::SgprCount, 0u, BINE_SHADER_TYPE_B32, "s"),
        MakeRegBank(u8(GcnBankId::Vgpr), 0u, GcnReg::VgprCount, GcnReg::SgprCount, BINE_SHADER_TYPE_B32, "v"),
        MakeRegBank(u8(GcnBankId::Vcc), 1u, 1u, GcnReg::VccVar, BINE_SHADER_TYPE_B64, "vcc"),
        MakeRegBank(u8(GcnBankId::Exec), 1u, 1u, GcnReg::ExecVar, BINE_SHADER_TYPE_B64, "exec"),
        MakeRegBank(u8(GcnBankId::Scc), 1u, 1u, GcnReg::SccVar, BINE_SHADER_TYPE_U1, "scc"),
        MakeRegBank(u8(GcnBankId::M0), 1u, 1u, GcnReg::M0Var, BINE_SHADER_TYPE_B32, "m0"),
    },
};

[[nodiscard]] inline const BineShaderRegisterModel& GcnAbiRegisterModel() noexcept {
    return kGcnAbiRegisterModel;
}

} // namespace GcnV2::Ir
