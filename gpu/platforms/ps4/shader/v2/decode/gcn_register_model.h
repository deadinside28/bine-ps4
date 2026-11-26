// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include "shader/v2/ir/register_model.h"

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
    static constexpr u16 SgprCount = 104;
    static constexpr u16 VgprCount = 256;
    static constexpr u16 VccVar = SgprCount + VgprCount;
    static constexpr u16 ExecVar = SgprCount + VgprCount + 1;
    static constexpr u16 SccVar = SgprCount + VgprCount + 2;
    static constexpr u16 M0Var = SgprCount + VgprCount + 3;
    static constexpr u16 TotalVars = SgprCount + VgprCount + 4;

    [[nodiscard]] static constexpr u16 Sgpr(u16 idx) noexcept {
        return idx < SgprCount ? idx : kInvalidVar;
    }
    [[nodiscard]] static constexpr u16 Vgpr(u16 idx) noexcept {
        return idx < VgprCount ? u16(SgprCount + idx) : kInvalidVar;
    }
    [[nodiscard]] static constexpr u16 Vcc() noexcept {
        return VccVar;
    }
    [[nodiscard]] static constexpr u16 Exec() noexcept {
        return ExecVar;
    }
    [[nodiscard]] static constexpr u16 Scc() noexcept {
        return SccVar;
    }
    [[nodiscard]] static constexpr u16 M0() noexcept {
        return M0Var;
    }

    [[nodiscard]] static constexpr bool IsSgpr(u16 var) noexcept {
        return var < SgprCount;
    }
    [[nodiscard]] static constexpr u16 SgprIndex(u16 var) noexcept {
        return var;
    }
    [[nodiscard]] static constexpr bool IsVgpr(u16 var) noexcept {
        return var >= SgprCount && var < SgprCount + VgprCount;
    }
    [[nodiscard]] static constexpr u16 VgprIndex(u16 var) noexcept {
        return u16(var - SgprCount);
    }
    [[nodiscard]] static constexpr bool IsVcc(u16 var) noexcept {
        return var == VccVar;
    }
    [[nodiscard]] static constexpr bool IsExec(u16 var) noexcept {
        return var == ExecVar;
    }
    [[nodiscard]] static constexpr bool IsScc(u16 var) noexcept {
        return var == SccVar;
    }
    [[nodiscard]] static constexpr bool IsM0(u16 var) noexcept {
        return var == M0Var;
    }
};

inline constexpr RegisterModel kGcnRegisterModel{
    .native_wave_size = 64,
    .banks = {{
        {u8(GcnBankId::Sgpr), "s", GcnReg::SgprCount, 0, Type::B32, true},
        {u8(GcnBankId::Vgpr), "v", GcnReg::VgprCount, GcnReg::SgprCount, Type::B32, false},
        {u8(GcnBankId::Vcc), "vcc", 1, GcnReg::VccVar, Type::B64, true},
        {u8(GcnBankId::Exec), "exec", 1, GcnReg::ExecVar, Type::B64, true},
        {u8(GcnBankId::Scc), "scc", 1, GcnReg::SccVar, Type::U1, true},
        {u8(GcnBankId::M0), "m0", 1, GcnReg::M0Var, Type::B32, true},
    }},
    .bank_count = 6,
    .exec_var = GcnReg::ExecVar,
    .cond_var = GcnReg::SccVar,
    .carry_var = GcnReg::VccVar,
    .aux_var = GcnReg::M0Var,
    .total_vars = GcnReg::TotalVars,
};

[[nodiscard]] inline const RegisterModel& GcnRegisterModel() noexcept {
    return kGcnRegisterModel;
}

} // namespace GcnV2::Ir
