// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2, step 3: ALU semantics against hand-written ISA tables, SSA phi and
// uniform/varying checks, and the fallback/memory node shapes. The corpus is checked by ir-check.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

#include "shader/core/shader_c_abi.h"
#include "shader/v2/decode/gcn_register_model.h"
#include "shader/v2/decode/isa.h"
#include "shader/v2/ir/build.h"
#include "shader/v2/ir/interp.h"

namespace {

using namespace GcnV2;
using namespace GcnV2::Ir;
using GcnInst = GcnV2::Inst;

struct GcnMachineState {
    std::array<u32, GcnReg::SgprCount> sgpr{};
    std::array<std::array<u32, WaveLanes>, GcnReg::VgprCount> vgpr{};
    u64 vcc = 0;
    u64 exec = ~u64{0};
    bool scc = false;
    u32 m0 = 0;
};

int failures = 0;

void Expect(bool condition, std::string_view what) {
    if (!condition) {
        std::printf("FAIL: %s\n", std::string(what).c_str());
        ++failures;
    }
}

void ExpectEq(u64 got, u64 want, std::string_view what) {
    if (got != want) {
        std::printf("FAIL: %s: got 0x%llx, want 0x%llx\n", std::string(what).c_str(),
                    (unsigned long long)got, (unsigned long long)want);
        ++failures;
    }
}

void ExpectF32(u64 got, f32 want, std::string_view what) {
    f32 value;
    const u32 bits = u32(got);
    std::memcpy(&value, &bits, sizeof(value));
    if (std::isnan(value) || std::isnan(want) ? !(std::isnan(value) && std::isnan(want))
                                              : value != want) {
        std::printf("FAIL: %s: got %.9g, want %.9g\n", std::string(what).c_str(), value, want);
        ++failures;
    }
}

GcnInst Make(std::string_view name, Encoding encoding, InstCategory category) {
    GcnInst inst;
    inst.name = name.data();
    inst.encoding = encoding;
    inst.length = 4;
    inst.format.inst_category = category;
    inst.format.inst_class = category == InstCategory::ScalarALU ? InstClass::ScalarArith
                                                                 : InstClass::VectorFpArith32;
    return inst;
}

void Src(GcnInst& inst, u32 index, OperandField field, u32 code, ScalarType type = ScalarType::Uint32) {
    inst.src[index].field = field;
    inst.src[index].code = code;
    inst.src[index].type = type;
    inst.src_count = std::max(inst.src_count, index + 1);
}

void Dst(GcnInst& inst, u32 index, OperandField field, u32 code, ScalarType type = ScalarType::Uint32) {
    inst.dst[index].field = field;
    inst.dst[index].code = code;
    inst.dst[index].type = type;
    inst.dst_count = std::max(inst.dst_count, index + 1);
}

GcnInst Scalar(std::string_view name, Encoding encoding = Encoding::SOP2) {
    return Make(name, encoding, InstCategory::ScalarALU);
}

GcnInst Vector(std::string_view name, Encoding encoding = Encoding::VOP2) {
    return Make(name, encoding, InstCategory::VectorALU);
}

GcnInst Compare(std::string_view name) {
    GcnInst inst = Make(name, Encoding::VOPC, InstCategory::VectorALU);
    inst.src[0].type = ScalarType::Float32;
    inst.src[1].type = ScalarType::Float32;
    inst.src_count = 2;
    inst.dst[1].field = OperandField::VccLo;
    inst.dst[1].code = u32(OperandField::VccLo);
    inst.dst[1].type = ScalarType::Uint64;
    inst.dst_count = 1;
    return inst;
}

bool Build(const std::vector<GcnInst>& insts, Program& program) {
    BuildError error;
    Ps4Abi::IrProgram abi_program;
    if (!BuildFromInstructions(insts, abi_program, &error)) {
        std::printf("FAIL: build: %s at pc %u\n", error.message.c_str(), error.pc);
        ++failures;
        return false;
    }
    program = CoreAbi::UnwrapIr(abi_program.Handle());
    return true;
}

bool Run(const std::vector<GcnInst>& insts, GcnMachineState& state, Program& program) {
    if (!Build(insts, program)) {
        return false;
    }
    if (program.blocks.empty()) {
        std::printf("FAIL: no IR block\n");
        ++failures;
        return false;
    }
    Ir::MachineState ir_state{GcnReg::TotalVars, state.exec};
    for (u16 i = 0; i < GcnReg::SgprCount; ++i) {
        ir_state.SetUniform(GcnReg::Sgpr(i), state.sgpr[i]);
    }
    for (u16 i = 0; i < GcnReg::VgprCount; ++i) {
        for (u32 lane = 0; lane < WaveLanes; ++lane) {
            ir_state.SetLane(GcnReg::Vgpr(i), lane, state.vgpr[i][lane]);
        }
    }
    ir_state.SetUniform(GcnReg::Vcc(), state.vcc);
    ir_state.SetUniform(GcnReg::Scc(), state.scc ? 1u : 0u);
    ir_state.SetUniform(GcnReg::M0(), state.m0);

    Interpreter interp{program};
    std::string error;
    if (!interp.RunBlock(0, ir_state, &error)) {
        std::printf("FAIL: interpreter: %s\n", error.c_str());
        ++failures;
        return false;
    }
    for (u16 i = 0; i < GcnReg::SgprCount; ++i) {
        state.sgpr[i] = u32(ir_state.GetLane(GcnReg::Sgpr(i), 0));
    }
    for (u16 i = 0; i < GcnReg::VgprCount; ++i) {
        for (u32 lane = 0; lane < WaveLanes; ++lane) {
            state.vgpr[i][lane] = u32(ir_state.GetLane(GcnReg::Vgpr(i), lane));
        }
    }
    state.vcc = ir_state.GetLane(GcnReg::Vcc(), 0);
    state.exec = ir_state.exec;
    state.scc = (ir_state.GetLane(GcnReg::Scc(), 0) & 1u) != 0;
    state.m0 = u32(ir_state.GetLane(GcnReg::M0(), 0));
    return true;
}

using MachineState = GcnMachineState;

void TestScalar() {
    {
        MachineState state;
        state.sgpr[0] = 0xffffffffu;
        state.sgpr[1] = 1;
        GcnInst inst = Scalar("S_ADD_U32");
        Src(inst, 0, OperandField::ScalarGPR, 0);
        Src(inst, 1, OperandField::ScalarGPR, 1);
        Dst(inst, 0, OperandField::ScalarGPR, 2);
        Program program;
        if (Run({inst}, state, program)) {
            ExpectEq(state.sgpr[2], 0, "S_ADD_U32 result");
            Expect(state.scc, "S_ADD_U32 carry");
        }
    }
    {
        MachineState state;
        state.sgpr[0] = 0x7fffffffu;
        state.sgpr[1] = 1;
        GcnInst inst = Scalar("S_ADD_I32");
        Src(inst, 0, OperandField::ScalarGPR, 0);
        Src(inst, 1, OperandField::ScalarGPR, 1);
        Dst(inst, 0, OperandField::ScalarGPR, 2);
        Program program;
        if (Run({inst}, state, program)) {
            ExpectEq(state.sgpr[2], 0x80000000u, "S_ADD_I32 result");
            Expect(state.scc, "S_ADD_I32 signed overflow");
        }
    }
    {
        MachineState state;
        state.sgpr[0] = 0;
        state.sgpr[1] = 1;
        GcnInst inst = Scalar("S_SUB_U32");
        Src(inst, 0, OperandField::ScalarGPR, 0);
        Src(inst, 1, OperandField::ScalarGPR, 1);
        Dst(inst, 0, OperandField::ScalarGPR, 2);
        Program program;
        if (Run({inst}, state, program)) {
            ExpectEq(state.sgpr[2], 0xffffffffu, "S_SUB_U32 result");
            Expect(state.scc, "S_SUB_U32 borrow");
        }
    }
    {
        MachineState state;
        state.sgpr[0] = 0x80000001u;
        state.sgpr[1] = 1;
        GcnInst inst = Scalar("S_LSHL_B32");
        Src(inst, 0, OperandField::ScalarGPR, 0);
        Src(inst, 1, OperandField::ScalarGPR, 1);
        Dst(inst, 0, OperandField::ScalarGPR, 2);
        Program program;
        if (Run({inst}, state, program)) {
            ExpectEq(state.sgpr[2], 2, "S_LSHL_B32 result");
            Expect(state.scc, "S_LSHL_B32 SCC");
        }
    }
    {
        MachineState state;
        state.sgpr[0] = 0x12345678u;
        state.sgpr[1] = 8 | (8u << 16); // offset 8, width 8
        GcnInst inst = Scalar("S_BFE_U32");
        Src(inst, 0, OperandField::ScalarGPR, 0);
        Src(inst, 1, OperandField::ScalarGPR, 1);
        Dst(inst, 0, OperandField::ScalarGPR, 2);
        Program program;
        if (Run({inst}, state, program)) {
            ExpectEq(state.sgpr[2], 0x56, "S_BFE_U32 result");
            Expect(state.scc, "S_BFE_U32 SCC");
        }
    }
    {
        MachineState state;
        state.sgpr[0] = 0;
        GcnInst inst = Scalar("S_MOVK_I32", Encoding::SOPK);
        inst.control.sopk.simm = s16(0x8000);
        Dst(inst, 0, OperandField::ScalarGPR, 0);
        Program program;
        if (Run({inst}, state, program)) {
            ExpectEq(state.sgpr[0], 0xffff8000u, "S_MOVK_I32 sign extension");
        }
    }
    {
        MachineState state;
        state.scc = true;
        state.sgpr[0] = 11;
        state.sgpr[1] = 22;
        GcnInst inst = Scalar("S_CSELECT_B32");
        Src(inst, 0, OperandField::ScalarGPR, 0);
        Src(inst, 1, OperandField::ScalarGPR, 1);
        Dst(inst, 0, OperandField::ScalarGPR, 2);
        Program program;
        if (Run({inst}, state, program)) {
            ExpectEq(state.sgpr[2], 11, "S_CSELECT_B32 SCC true");
        }
    }
    {
        MachineState state;
        state.sgpr[0] = 0xdeadbeefu;
        GcnInst mov = Scalar("S_MOV_B32", Encoding::SOP1);
        Src(mov, 0, OperandField::ScalarGPR, 0);
        Dst(mov, 0, OperandField::ScalarGPR, 1);
        GcnInst copy = Scalar("S_MOV_B32", Encoding::SOP1);
        Src(copy, 0, OperandField::ScalarGPR, 1);
        Dst(copy, 0, OperandField::ScalarGPR, 2);
        Program program;
        if (Run({mov, copy}, state, program)) {
            ExpectEq(state.sgpr[2], 0xdeadbeefu, "S_MOV_B32 copy chain");
        }
    }
    {
        MachineState state;
        state.sgpr[5] = 10;
        GcnInst inst = Scalar("S_CMPK_LT_U32", Encoding::SOPK);
        inst.control.sopk.simm = 16;
        Dst(inst, 0, OperandField::ScalarGPR, 5);
        Program program;
        if (Run({inst}, state, program)) {
            Expect(state.scc, "S_CMPK_LT_U32 10 < 16");
        }
    }
    {
        MachineState state;
        state.sgpr[5] = 20;
        GcnInst inst = Scalar("S_CMPK_LT_U32", Encoding::SOPK);
        inst.control.sopk.simm = 16;
        Dst(inst, 0, OperandField::ScalarGPR, 5);
        Program program;
        if (Run({inst}, state, program)) {
            Expect(!state.scc, "S_CMPK_LT_U32 20 < 16");
        }
    }
}

void TestVector() {
    {
        MachineState state;
        GcnInst inst = Vector("V_ADD_F32");
        Src(inst, 0, OperandField::VectorGPR, 0, ScalarType::Float32);
        Src(inst, 1, OperandField::VectorGPR, 1, ScalarType::Float32);
        Dst(inst, 0, OperandField::VectorGPR, 2, ScalarType::Float32);
        state.vgpr[0][0] = std::bit_cast<u32>(1.5f);
        state.vgpr[1][0] = std::bit_cast<u32>(2.25f);
        Program program;
        if (Run({inst}, state, program)) {
            ExpectF32(state.vgpr[2][0], 3.75f, "V_ADD_F32");
        }
    }
    {
        MachineState state;
        GcnInst inst = Vector("V_SUBREV_F32");
        Src(inst, 0, OperandField::VectorGPR, 0, ScalarType::Float32);
        Src(inst, 1, OperandField::VectorGPR, 1, ScalarType::Float32);
        Dst(inst, 0, OperandField::VectorGPR, 2, ScalarType::Float32);
        state.vgpr[0][0] = std::bit_cast<u32>(3.0f);
        state.vgpr[1][0] = std::bit_cast<u32>(8.0f);
        Program program;
        if (Run({inst}, state, program)) {
            ExpectF32(state.vgpr[2][0], 5.0f, "V_SUBREV_F32");
        }
    }
    {
        MachineState state;
        GcnInst inst = Vector("V_MUL_LEGACY_F32");
        Src(inst, 0, OperandField::VectorGPR, 0, ScalarType::Float32);
        Src(inst, 1, OperandField::VectorGPR, 1, ScalarType::Float32);
        Dst(inst, 0, OperandField::VectorGPR, 2, ScalarType::Float32);
        state.vgpr[0][0] = std::bit_cast<u32>(0.0f);
        state.vgpr[1][0] = std::bit_cast<u32>(INFINITY);
        Program program;
        if (Run({inst}, state, program)) {
            ExpectF32(state.vgpr[2][0], 0.0f, "V_MUL_LEGACY_F32 zero wins");
        }
    }
    {
        MachineState state;
        GcnInst inst = Vector("V_MAC_F32");
        Src(inst, 0, OperandField::VectorGPR, 0, ScalarType::Float32);
        Src(inst, 1, OperandField::VectorGPR, 1, ScalarType::Float32);
        Dst(inst, 0, OperandField::VectorGPR, 2, ScalarType::Float32);
        state.vgpr[0][0] = std::bit_cast<u32>(2.0f);
        state.vgpr[1][0] = std::bit_cast<u32>(3.0f);
        state.vgpr[2][0] = std::bit_cast<u32>(10.0f);
        Program program;
        if (Run({inst}, state, program)) {
            ExpectF32(state.vgpr[2][0], 16.0f, "V_MAC_F32 reads old destination");
        }
    }
    {
        MachineState state;
        GcnInst inst = Vector("V_FMA_F32", Encoding::VOP3);
        Src(inst, 0, OperandField::VectorGPR, 0, ScalarType::Float32);
        Src(inst, 1, OperandField::VectorGPR, 1, ScalarType::Float32);
        Src(inst, 2, OperandField::VectorGPR, 2, ScalarType::Float32);
        Dst(inst, 0, OperandField::VectorGPR, 3, ScalarType::Float32);
        state.vgpr[0][0] = std::bit_cast<u32>(2.0f);
        state.vgpr[1][0] = std::bit_cast<u32>(3.0f);
        state.vgpr[2][0] = std::bit_cast<u32>(4.0f);
        Program program;
        if (Run({inst}, state, program)) {
            ExpectF32(state.vgpr[3][0], 10.0f, "V_FMA_F32");
        }
    }
    {
        // GCN's V_SIN takes revolutions (the old frontend multiplies by 2π before OpSin): a
        // quarter turn is exactly 1, where the raw-radian reading would give sin(0.25) = 0.247.
        MachineState state;
        GcnInst inst = Vector("V_SIN_F32", Encoding::VOP1);
        Src(inst, 0, OperandField::VectorGPR, 0, ScalarType::Float32);
        Dst(inst, 0, OperandField::VectorGPR, 1, ScalarType::Float32);
        state.vgpr[0][0] = std::bit_cast<u32>(0.25f);
        Program program;
        if (Run({inst}, state, program)) {
            ExpectF32(state.vgpr[1][0], 1.0f, "V_SIN_F32 takes revolutions");
        }
    }
    {
        MachineState state;
        GcnInst inst = Vector("V_COS_F32", Encoding::VOP1);
        Src(inst, 0, OperandField::VectorGPR, 0, ScalarType::Float32);
        Dst(inst, 0, OperandField::VectorGPR, 1, ScalarType::Float32);
        state.vgpr[0][0] = std::bit_cast<u32>(0.5f);
        Program program;
        if (Run({inst}, state, program)) {
            ExpectF32(state.vgpr[1][0], -1.0f, "V_COS_F32 takes revolutions");
        }
    }
    {
        // V_MADAK_F32 is V_FMA with a literal addend: the old frontend fuses it (FPFma).
        // (1+2^-23)*(1-2^-23)-1 is -2^-46 fused and 0 when the product is rounded first.
        MachineState state;
        GcnInst inst = Vector("V_MADAK_F32", Encoding::VOP2);
        Src(inst, 0, OperandField::VectorGPR, 0, ScalarType::Float32);
        Src(inst, 1, OperandField::VectorGPR, 1, ScalarType::Float32);
        Src(inst, 2, OperandField::LiteralConst, 0xbf800000u, ScalarType::Float32);
        Dst(inst, 0, OperandField::VectorGPR, 2, ScalarType::Float32);
        state.vgpr[0][0] = std::bit_cast<u32>(1.0f + std::ldexp(1.0f, -23));
        state.vgpr[1][0] = std::bit_cast<u32>(1.0f - std::ldexp(1.0f, -23));
        Program program;
        if (Run({inst}, state, program)) {
            ExpectF32(state.vgpr[2][0], -std::ldexp(1.0f, -46), "V_MADAK_F32 is fused");
        }
    }
    {
        MachineState state;
        GcnInst inst = Vector("V_CNDMASK_B32");
        Src(inst, 0, OperandField::VectorGPR, 0);
        Src(inst, 1, OperandField::VectorGPR, 1);
        Dst(inst, 0, OperandField::VectorGPR, 2);
        state.vgpr[0][0] = 0x11;
        state.vgpr[1][0] = 0x22;
        state.vgpr[0][1] = 0x11;
        state.vgpr[1][1] = 0x22;
        state.vcc = 1;
        Program program;
        if (Run({inst}, state, program)) {
            ExpectEq(state.vgpr[2][0], 0x22, "V_CNDMASK_B32 true lane");
            ExpectEq(state.vgpr[2][1], 0x11, "V_CNDMASK_B32 false lane");
        }
    }
    {
        MachineState state;
        GcnInst inst = Compare("V_CMP_LT_F32");
        Src(inst, 0, OperandField::VectorGPR, 0, ScalarType::Float32);
        Src(inst, 1, OperandField::VectorGPR, 1, ScalarType::Float32);
        state.vgpr[0][0] = std::bit_cast<u32>(NAN);
        state.vgpr[1][0] = std::bit_cast<u32>(1.0f);
        Program program;
        if (Run({inst}, state, program)) {
            ExpectEq(state.vcc, 0, "V_CMP_LT_F32 NaN is false");
        }
    }
    {
        MachineState state;
        GcnInst inst = Compare("V_CMP_U_F32");
        Src(inst, 0, OperandField::VectorGPR, 0, ScalarType::Float32);
        Src(inst, 1, OperandField::VectorGPR, 1, ScalarType::Float32);
        state.vgpr[0][0] = std::bit_cast<u32>(NAN);
        state.vgpr[1][0] = std::bit_cast<u32>(1.0f);
        Program program;
        if (Run({inst}, state, program)) {
            Expect(state.vcc != 0, "V_CMP_U_F32 NaN is true");
        }
    }
    {
        MachineState state;
        GcnInst inst = Make("V_CMPX_EQ_I32", Encoding::VOPC, InstCategory::VectorALU);
        inst.src[0].type = ScalarType::Sint32;
        inst.src[1].type = ScalarType::Sint32;
        inst.src_count = 2;
        inst.dst[1].field = OperandField::VccLo;
        inst.dst[1].code = u32(OperandField::VccLo);
        inst.dst[1].type = ScalarType::Uint64;
        Src(inst, 0, OperandField::VectorGPR, 0);
        Src(inst, 1, OperandField::VectorGPR, 1);
        state.vgpr[0][0] = 5;
        state.vgpr[1][0] = 5;
        state.exec = 0b1010;
        Program program;
        if (Run({inst}, state, program)) {
            ExpectEq(state.vcc, 0b1010, "V_CMPX_EQ_I32 VCC mask");
            ExpectEq(state.exec, 0b1010, "V_CMPX_EQ_I32 EXEC mask");
        }
    }
}

void TestLane() {
    {
        MachineState state;
        for (u32 lane = 0; lane < WaveLanes; ++lane) {
            state.vgpr[0][lane] = 0x100 + lane;
        }
        state.sgpr[1] = 3;
        GcnInst inst = Vector("V_READLANE_B32");
        Src(inst, 0, OperandField::VectorGPR, 0);
        Src(inst, 1, OperandField::ScalarGPR, 1);
        Dst(inst, 0, OperandField::ScalarGPR, 2);
        Program program;
        if (Run({inst}, state, program)) {
            ExpectEq(state.sgpr[2], 0x103, "V_READLANE_B32");
        }
    }
    {
        MachineState state;
        for (u32 lane = 0; lane < WaveLanes; ++lane) {
            state.vgpr[0][lane] = lane;
        }
        state.exec = 1ull << 5;
        GcnInst inst = Vector("V_READFIRSTLANE_B32", Encoding::VOP1);
        Src(inst, 0, OperandField::VectorGPR, 0);
        Dst(inst, 0, OperandField::ScalarGPR, 1);
        Program program;
        if (Run({inst}, state, program)) {
            ExpectEq(state.sgpr[1], 5, "V_READFIRSTLANE_B32");
        }
    }
    {
        MachineState state;
        for (u32 lane = 0; lane < WaveLanes; ++lane) {
            state.vgpr[0][lane] = 7;
        }
        state.sgpr[0] = 9;
        state.sgpr[1] = 2;
        GcnInst inst = Vector("V_WRITELANE_B32");
        Src(inst, 0, OperandField::ScalarGPR, 0);
        Src(inst, 1, OperandField::ScalarGPR, 1);
        Dst(inst, 0, OperandField::VectorGPR, 0);
        Program program;
        if (Run({inst}, state, program)) {
            ExpectEq(state.vgpr[0][2], 9, "V_WRITELANE_B32 written lane");
            ExpectEq(state.vgpr[0][3], 7, "V_WRITELANE_B32 untouched lane");
        }
    }
    {
        MachineState state;
        for (u32 lane = 0; lane < WaveLanes; ++lane) {
            state.vgpr[0][lane] = 0b1011;
            state.vgpr[1][lane] = 5;
        }
        GcnInst inst = Vector("V_MBCNT_LO_U32_B32");
        Src(inst, 0, OperandField::VectorGPR, 0);
        Src(inst, 1, OperandField::VectorGPR, 1);
        Dst(inst, 0, OperandField::VectorGPR, 2);
        Program program;
        if (Run({inst}, state, program)) {
            ExpectEq(state.vgpr[2][4], 8, "V_MBCNT_LO_U32_B32");
            ExpectEq(state.vgpr[2][40], 8, "V_MBCNT_LO_U32_B32 upper half counts all bits");
        }
    }
    {
        MachineState state;
        for (u32 lane = 0; lane < WaveLanes; ++lane) {
            state.vgpr[0][lane] = 0b1011;
            state.vgpr[1][lane] = 5;
        }
        GcnInst inst = Vector("V_MBCNT_HI_U32_B32");
        Src(inst, 0, OperandField::VectorGPR, 0);
        Src(inst, 1, OperandField::VectorGPR, 1);
        Dst(inst, 0, OperandField::VectorGPR, 2);
        Program program;
        if (Run({inst}, state, program)) {
            ExpectEq(state.vgpr[2][4], 5, "V_MBCNT_HI_U32_B32 low half is addend");
            ExpectEq(state.vgpr[2][36], 8, "V_MBCNT_HI_U32_B32");
        }
    }
    {
        MachineState state;
        for (u32 lane = 0; lane < WaveLanes; ++lane) {
            state.vgpr[0][lane] = 0;
            state.vgpr[1][lane] = 0;
        }
        state.vcc = 0b1010;
        GcnInst inst = Vector("V_ADDC_U32");
        Src(inst, 0, OperandField::VectorGPR, 0);
        Src(inst, 1, OperandField::VectorGPR, 1);
        Dst(inst, 0, OperandField::VectorGPR, 2);
        Program program;
        if (Run({inst}, state, program)) {
            ExpectEq(state.vgpr[2][0], 0, "V_ADDC_U32 carry-in lane 0");
            ExpectEq(state.vgpr[2][1], 1, "V_ADDC_U32 carry-in lane 1");
            ExpectEq(state.vgpr[2][2], 0, "V_ADDC_U32 carry-in lane 2");
            ExpectEq(state.vgpr[2][3], 1, "V_ADDC_U32 carry-in lane 3");
        }
    }
    {
        MachineState state;
        GcnInst inst = Compare("V_CMP_T_I32");
        Src(inst, 0, OperandField::VectorGPR, 0, ScalarType::Uint32);
        Src(inst, 1, OperandField::VectorGPR, 1, ScalarType::Uint32);
        Program program;
        if (Run({inst}, state, program)) {
            ExpectEq(state.vcc, ~u64{0}, "V_CMP_T_I32 all lanes");
        }
    }
    {
        MachineState state;
        GcnInst inst = Compare("V_CMP_O_F32");
        Src(inst, 0, OperandField::VectorGPR, 0, ScalarType::Float32);
        Src(inst, 1, OperandField::VectorGPR, 1, ScalarType::Float32);
        state.vgpr[0][0] = std::bit_cast<u32>(1.0f);
        state.vgpr[1][0] = std::bit_cast<u32>(2.0f);
        state.vgpr[0][1] = std::bit_cast<u32>(std::nanf(""));
        state.vgpr[1][1] = std::bit_cast<u32>(2.0f);
        Program program;
        if (Run({inst}, state, program)) {
            Expect((state.vcc & 3) == 1, "V_CMP_O_F32 ordered vs NaN");
        }
    }
    {
        MachineState state;
        GcnInst inst = Compare("V_CMP_CLASS_F32");
        Src(inst, 0, OperandField::VectorGPR, 0, ScalarType::Float32);
        Src(inst, 1, OperandField::ScalarGPR, 0, ScalarType::Uint32);
        state.vgpr[0][0] = std::bit_cast<u32>(std::nanf(""));
        state.sgpr[0] = 0x3; // quiet + signalling NaN
        Program program;
        if (Run({inst}, state, program)) {
            Expect((state.vcc & 1) != 0, "V_CMP_CLASS_F32 mask intersection");
        }
    }
}

void TestIntegerAndConversions() {
    {
        MachineState state;
        GcnInst inst = Vector("V_BFE_U32", Encoding::VOP3);
        Src(inst, 0, OperandField::VectorGPR, 0);
        Src(inst, 1, OperandField::ScalarGPR, 1);
        Src(inst, 2, OperandField::ScalarGPR, 2);
        Dst(inst, 0, OperandField::VectorGPR, 3);
        state.vgpr[0][0] = 0x12345678;
        state.sgpr[1] = 8;
        state.sgpr[2] = 8;
        Program program;
        if (Run({inst}, state, program)) {
            ExpectEq(state.vgpr[3][0], 0x56, "V_BFE_U32");
        }
    }
    {
        MachineState state;
        GcnInst inst = Vector("V_MUL_HI_U32");
        Src(inst, 0, OperandField::VectorGPR, 0);
        Src(inst, 1, OperandField::VectorGPR, 1);
        Dst(inst, 0, OperandField::VectorGPR, 2);
        state.vgpr[0][0] = 0xffffffffu;
        state.vgpr[1][0] = 0xffffffffu;
        Program program;
        if (Run({inst}, state, program)) {
            ExpectEq(state.vgpr[2][0], 0xfffffffeu, "V_MUL_HI_U32");
        }
    }
    {
        MachineState state;
        GcnInst inst = Vector("V_SAD_U32", Encoding::VOP3);
        Src(inst, 0, OperandField::VectorGPR, 0);
        Src(inst, 1, OperandField::VectorGPR, 1);
        Src(inst, 2, OperandField::VectorGPR, 2);
        Dst(inst, 0, OperandField::VectorGPR, 3);
        state.vgpr[0][0] = 10;
        state.vgpr[1][0] = 3;
        state.vgpr[2][0] = 1;
        Program program;
        if (Run({inst}, state, program)) {
            ExpectEq(state.vgpr[3][0], 8, "V_SAD_U32");
        }
    }
    {
        MachineState state;
        GcnInst inst = Vector("V_CVT_F32_U32", Encoding::VOP1);
        Src(inst, 0, OperandField::VectorGPR, 0);
        Dst(inst, 0, OperandField::VectorGPR, 1, ScalarType::Float32);
        state.vgpr[0][0] = 3;
        Program program;
        if (Run({inst}, state, program)) {
            ExpectF32(state.vgpr[1][0], 3.0f, "V_CVT_F32_U32");
        }
    }
    {
        MachineState state;
        GcnInst inst = Vector("V_CVT_I32_F32", Encoding::VOP1);
        Src(inst, 0, OperandField::VectorGPR, 0, ScalarType::Float32);
        Dst(inst, 0, OperandField::VectorGPR, 1);
        state.vgpr[0][0] = std::bit_cast<u32>(-3.9f);
        Program program;
        if (Run({inst}, state, program)) {
            ExpectEq(state.vgpr[1][0], 0xfffffffdu, "V_CVT_I32_F32 truncation");
        }
    }
    {
        MachineState state;
        GcnInst inst = Vector("V_CVT_PKRTZ_F16_F32", Encoding::VOP3);
        Src(inst, 0, OperandField::VectorGPR, 0, ScalarType::Float32);
        Src(inst, 1, OperandField::VectorGPR, 1, ScalarType::Float32);
        Dst(inst, 0, OperandField::VectorGPR, 2);
        state.vgpr[0][0] = std::bit_cast<u32>(1.0f);
        state.vgpr[1][0] = std::bit_cast<u32>(2.0f);
        Program program;
        if (Run({inst}, state, program)) {
            ExpectEq(state.vgpr[2][0], 0x40003c00u, "V_CVT_PKRTZ_F16_F32");
        }
    }
    {
        // An exact tie rounds to even (0), as the old frontend's RoundEven does; adding 0.5 and
        // truncating produced 1.
        MachineState state;
        GcnInst inst = Vector("V_CVT_PK_U8_F32", Encoding::VOP3);
        Src(inst, 0, OperandField::VectorGPR, 0, ScalarType::Float32);
        Src(inst, 1, OperandField::VectorGPR, 1);
        Src(inst, 2, OperandField::VectorGPR, 2);
        Dst(inst, 0, OperandField::VectorGPR, 3);
        state.vgpr[0][0] = std::bit_cast<u32>(0.5f);
        state.vgpr[1][0] = 0;
        state.vgpr[2][0] = 0xabcdef00u;
        Program program;
        if (Run({inst}, state, program)) {
            ExpectEq(state.vgpr[3][0], 0xabcdef00u, "V_CVT_PK_U8_F32 ties to even");
        }
    }
    {
        // GLSL packSnorm2x16 scales -1.0 by 32767, not by -32768.
        MachineState state;
        GcnInst inst = Vector("V_CVT_PKNORM_I16_F32", Encoding::VOP2);
        Src(inst, 0, OperandField::VectorGPR, 0, ScalarType::Float32);
        Src(inst, 1, OperandField::VectorGPR, 1, ScalarType::Float32);
        Dst(inst, 0, OperandField::VectorGPR, 2);
        state.vgpr[0][0] = std::bit_cast<u32>(-1.0f);
        state.vgpr[1][0] = 0;
        Program program;
        if (Run({inst}, state, program)) {
            ExpectEq(state.vgpr[2][0], 0x00008001u, "V_CVT_PKNORM_I16_F32 -1.0");
        }
    }
    {
        MachineState state;
        GcnInst inst = Vector("V_CVT_PK_I16_I32", Encoding::VOP3);
        Src(inst, 0, OperandField::VectorGPR, 0);
        Src(inst, 1, OperandField::VectorGPR, 1);
        Dst(inst, 0, OperandField::VectorGPR, 2);
        state.vgpr[0][0] = 0x00012345u;
        state.vgpr[1][0] = 0xffff8000u;
        Program program;
        if (Run({inst}, state, program)) {
            ExpectEq(state.vgpr[2][0], 0x80002345u, "V_CVT_PK_I16_I32 truncates");
        }
    }
    {
        MachineState state;
        GcnInst inst = Vector("V_CVT_F32_F16", Encoding::VOP1);
        Src(inst, 0, OperandField::VectorGPR, 0);
        Dst(inst, 0, OperandField::VectorGPR, 1, ScalarType::Float32);
        state.vgpr[0][0] = 0x3c00;
        Program program;
        if (Run({inst}, state, program)) {
            ExpectF32(state.vgpr[1][0], 1.0f, "V_CVT_F32_F16");
        }
    }
    {
        MachineState state;
        GcnInst inst = Vector("V_ADD_I32", Encoding::VOP3);
        Src(inst, 0, OperandField::VectorGPR, 0);
        Src(inst, 1, OperandField::VectorGPR, 1);
        Dst(inst, 0, OperandField::VectorGPR, 2);
        inst.dst[1].field = OperandField::VccLo;
        inst.dst[1].code = u32(OperandField::VccLo);
        inst.dst[1].type = ScalarType::Uint64;
        inst.dst_count = 2;
        state.vgpr[0][0] = 0xffffffffu;
        state.vgpr[1][0] = 1;
        Program program;
        if (Run({inst}, state, program)) {
            ExpectEq(state.vgpr[2][0], 0, "V_ADD_I32 result");
            Expect(state.vcc != 0, "V_ADD_I32 carry");
        }
    }
    {
        MachineState state;
        GcnInst inst = Vector("V_MUL_I32_I24");
        Src(inst, 0, OperandField::VectorGPR, 0);
        Src(inst, 1, OperandField::VectorGPR, 1);
        Dst(inst, 0, OperandField::VectorGPR, 2);
        state.vgpr[0][0] = 0xfffffffeu; // -2 in 24 bits
        state.vgpr[1][0] = 3;
        Program program;
        if (Run({inst}, state, program)) {
            ExpectEq(state.vgpr[2][0], 0xfffffffau, "V_MUL_I32_I24");
        }
    }
}

void TestSccAndModifiers() {
    {
        MachineState state;
        state.vcc = 0;
        state.exec = 0b101;
        state.sgpr[1] = 0b110;
        GcnInst inst = Scalar("S_AND_SAVEEXEC_B64", Encoding::SOP1);
        Src(inst, 0, OperandField::ScalarGPR, 1, ScalarType::Uint64);
        Dst(inst, 0, OperandField::ScalarGPR, 0, ScalarType::Uint64);
        Program program;
        if (Run({inst}, state, program)) {
            ExpectEq(state.sgpr[0] | (u64(state.sgpr[1]) << 32), 0b101, "SAVEEXEC old EXEC");
            ExpectEq(state.exec, 0b100, "SAVEEXEC new EXEC");
            Expect(state.scc, "SAVEEXEC SCC");
        }
    }
    {
        // S_ORN2_SAVEEXEC_B64 is EXEC = S0 | ~EXEC: the negated operand is the old EXEC, not
        // S0. The old frontend's S_SAVEEXEC_B64 negates `exec` for NegateMode::Src1.
        MachineState state;
        state.exec = 0b1010;
        state.sgpr[2] = 0b0011;
        state.sgpr[3] = 0;
        GcnInst inst = Scalar("S_ORN2_SAVEEXEC_B64", Encoding::SOP1);
        Src(inst, 0, OperandField::ScalarGPR, 2, ScalarType::Uint64);
        Dst(inst, 0, OperandField::ScalarGPR, 0, ScalarType::Uint64);
        Program program;
        if (Run({inst}, state, program)) {
            ExpectEq(state.sgpr[0] | (u64(state.sgpr[1]) << 32), 0b1010,
                     "ORN2_SAVEEXEC old EXEC");
            ExpectEq(state.exec, ~u64{0b1010} | 0b0011, "ORN2_SAVEEXEC new EXEC = S0 | ~EXEC");
            Expect(state.scc, "ORN2_SAVEEXEC SCC");
        }
    }
    {
        MachineState state;
        state.vgpr[0][0] = std::bit_cast<u32>(-2.0f);
        state.vgpr[1][0] = std::bit_cast<u32>(3.0f);
        GcnInst inst = Vector("V_MUL_F32", Encoding::VOP3);
        Src(inst, 0, OperandField::VectorGPR, 0, ScalarType::Float32);
        Src(inst, 1, OperandField::VectorGPR, 1, ScalarType::Float32);
        Dst(inst, 0, OperandField::VectorGPR, 2, ScalarType::Float32);
        inst.src[0].input_modifier.abs = true;
        inst.dst[0].output_modifier.multiplier = 0.5f;
        Program program;
        if (Run({inst}, state, program)) {
            ExpectF32(state.vgpr[2][0], 3.0f, "VOP3 abs + omod");
        }
    }
    {
        MachineState state;
        state.vgpr[0][0] = std::bit_cast<u32>(10.0f);
        state.vgpr[1][0] = std::bit_cast<u32>(10.0f);
        GcnInst inst = Vector("V_ADD_F32", Encoding::VOP3);
        Src(inst, 0, OperandField::VectorGPR, 0, ScalarType::Float32);
        Src(inst, 1, OperandField::VectorGPR, 1, ScalarType::Float32);
        Dst(inst, 0, OperandField::VectorGPR, 2, ScalarType::Float32);
        inst.dst[0].output_modifier.clamp = true;
        Program program;
        if (Run({inst}, state, program)) {
            ExpectF32(state.vgpr[2][0], 1.0f, "VOP3 clamp");
        }
    }
    {
        MachineState state;
        state.vgpr[0][0] = std::bit_cast<u32>(1.5f);
        GcnInst inst = Vector("V_ADD_F32");
        Src(inst, 0, OperandField::VectorGPR, 0, ScalarType::Float32);
        Src(inst, 1, OperandField::LiteralConst, std::bit_cast<u32>(2.0f), ScalarType::Float32);
        Dst(inst, 0, OperandField::VectorGPR, 1, ScalarType::Float32);
        Program program;
        if (Run({inst}, state, program)) {
            ExpectF32(state.vgpr[1][0], 3.5f, "V_ADD_F32 literal");
        }
    }
    {
        MachineState state;
        state.vgpr[0][0] = std::bit_cast<u32>(NAN);
        state.vgpr[1][0] = std::bit_cast<u32>(5.0f);
        GcnInst inst = Vector("V_MIN_LEGACY_F32");
        Src(inst, 0, OperandField::VectorGPR, 0, ScalarType::Float32);
        Src(inst, 1, OperandField::VectorGPR, 1, ScalarType::Float32);
        Dst(inst, 0, OperandField::VectorGPR, 2, ScalarType::Float32);
        Program program;
        if (Run({inst}, state, program)) {
            ExpectF32(state.vgpr[2][0], 5.0f, "V_MIN_LEGACY_F32 NaN");
        }
    }
}

void TestPartialExecWrite() {
    // GCN masks a vector instruction's writeback by EXEC. After s_and_saveexec leaves only the
    // lanes of the saved mask, v0 must keep its old value in every other lane. The structured
    // branch around such a scope is uniform (EXEC is wave-wide), so the masked write itself has
    // to carry the per-lane select.
    MachineState state;
    // Distinct per-lane values catch a lane taking another lane's result, not only a value
    // that stayed behind.
    for (u32 lane = 0; lane < WaveLanes; ++lane) {
        state.vgpr[0][lane] = std::bit_cast<u32>(f32(lane));
    }
    state.exec = ~u64{0};
    state.sgpr[4] = 0xffffffffu;
    state.sgpr[5] = 0;

    GcnInst save = Scalar("S_AND_SAVEEXEC_B64", Encoding::SOP1);
    Src(save, 0, OperandField::ScalarGPR, 4, ScalarType::Uint64);
    Dst(save, 0, OperandField::ScalarGPR, 0, ScalarType::Uint64);

    GcnInst add = Vector("V_ADD_F32");
    Src(add, 0, OperandField::VectorGPR, 0, ScalarType::Float32);
    Src(add, 1, OperandField::LiteralConst, std::bit_cast<u32>(1.0f), ScalarType::Float32);
    Dst(add, 0, OperandField::VectorGPR, 0, ScalarType::Float32);

    GcnInst restore = Scalar("S_OR_B64");
    Src(restore, 0, OperandField::ExecLo, 0, ScalarType::Uint64);
    Src(restore, 1, OperandField::ScalarGPR, 0, ScalarType::Uint64);
    Dst(restore, 0, OperandField::ExecLo, 0, ScalarType::Uint64);

    Program program;
    if (Run({save, add, restore}, state, program)) {
        for (u32 lane = 0; lane < WaveLanes; ++lane) {
            ExpectF32(state.vgpr[0][lane], lane < 32 ? f32(lane) + 1.0f : f32(lane),
                      "partial EXEC: active lanes get the new value, the rest keep the old");
        }
        ExpectEq(state.exec, ~u64{0}, "partial EXEC: restore");
    }
}

void TestSsa() {
    {
        std::vector<GcnInst> insts;
        GcnInst cond = Make("S_CBRANCH_SCC1", Encoding::SOPP, InstCategory::FlowControl);
        cond.control.sopp.simm = 2; // target pc 12
        insts.push_back(cond);

        GcnInst left = Scalar("S_MOV_B32", Encoding::SOP1);
        Src(left, 0, OperandField::LiteralConst, 1);
        Dst(left, 0, OperandField::ScalarGPR, 0);
        insts.push_back(left);

        GcnInst jump = Make("S_BRANCH", Encoding::SOPP, InstCategory::FlowControl);
        jump.control.sopp.simm = 1; // pc 8 -> 16
        insts.push_back(jump);

        GcnInst right = Scalar("S_MOV_B32", Encoding::SOP1);
        Src(right, 0, OperandField::LiteralConst, 2);
        Dst(right, 0, OperandField::ScalarGPR, 0);
        insts.push_back(right);

        GcnInst merge = Scalar("S_MOV_B32", Encoding::SOP1);
        Src(merge, 0, OperandField::LiteralConst, 3);
        Dst(merge, 0, OperandField::ScalarGPR, 1);
        insts.push_back(merge);

        Program program;
        if (Build(insts, program)) {
            ExpectEq(program.blocks.size(), 4, "diamond IR blocks");
            const u32 merge_block = program.block_of_cfg[3];
            Expect(merge_block != NoBlock, "diamond merge block exists");
            if (merge_block != NoBlock) {
                bool found = false;
                for (const Phi& phi : program.blocks[merge_block].phis) {
                    if (GcnReg::IsSgpr(u16(phi.var)) &&
                        GcnReg::SgprIndex(u16(phi.var)) == 0) {
                        found = true;
                        const auto incoming = program.Incoming(phi);
                        ExpectEq(incoming.size(), 4, "phi incoming slots");
                        Expect(incoming[1] != NoValue && incoming[2] != NoValue,
                               "phi has both predecessors");
                        Expect(incoming[1] != incoming[2], "phi inputs differ");
                    }
                }
                Expect(found, "phi for s0 at merge");
            }
        }
    }
    {
        // A buffer load defines vdata (src[1], not dst[0]); defs.cpp and EmitOpaque must agree,
        // otherwise the merge has no phi for the loaded VGPR.
        std::vector<GcnInst> insts;
        GcnInst cond = Make("S_CBRANCH_SCC1", Encoding::SOPP, InstCategory::FlowControl);
        cond.control.sopp.simm = 2; // target pc 12
        insts.push_back(cond);

        const auto buffer_load = [] {
            GcnInst load = Make("BUFFER_LOAD_DWORD", Encoding::MUBUF, InstCategory::VectorMemory);
            load.control.mubuf.count = 1;
            Src(load, 0, OperandField::VectorGPR, 0);
            Src(load, 1, OperandField::VectorGPR, 5);
            Src(load, 2, OperandField::ScalarGPR, 0);
            Dst(load, 0, OperandField::VectorGPR, 4);
            return load;
        };
        insts.push_back(buffer_load());
        GcnInst jump = Make("S_BRANCH", Encoding::SOPP, InstCategory::FlowControl);
        jump.control.sopp.simm = 1; // pc 8 -> 16
        insts.push_back(jump);
        insts.push_back(buffer_load());
        GcnInst use = Vector("V_ADD_F32");
        Src(use, 0, OperandField::VectorGPR, 5, ScalarType::Float32);
        Src(use, 1, OperandField::VectorGPR, 5, ScalarType::Float32);
        Dst(use, 0, OperandField::VectorGPR, 2, ScalarType::Float32);
        insts.push_back(use);

        Program program;
        if (Build(insts, program)) {
            const u32 merge_block = program.block_of_cfg[3];
            bool found = false;
            if (merge_block != NoBlock) {
                for (const Phi& phi : program.blocks[merge_block].phis) {
                    if (GcnReg::IsVgpr(u16(phi.var)) &&
                        GcnReg::VgprIndex(u16(phi.var)) == 5) {
                        found = true;
                        const auto incoming = program.Incoming(phi);
                        Expect(incoming[1] != NoValue && incoming[2] != NoValue,
                               "buffer-load phi has both predecessors");
                    }
                }
            }
            Expect(found, "phi for buffer-load vdata");
        }
    }
    {
        GcnInst scalar = Scalar("S_ADD_U32");
        Src(scalar, 0, OperandField::ScalarGPR, 0);
        Src(scalar, 1, OperandField::ScalarGPR, 1);
        Dst(scalar, 0, OperandField::ScalarGPR, 2);
        GcnInst vector = Vector("V_ADD_F32");
        Src(vector, 0, OperandField::VectorGPR, 0, ScalarType::Float32);
        Src(vector, 1, OperandField::VectorGPR, 1, ScalarType::Float32);
        Dst(vector, 0, OperandField::VectorGPR, 2, ScalarType::Float32);
        Program program;
        if (Build({scalar, vector}, program)) {
            bool saw_sgpr = false;
            bool saw_vgpr = false;
            for (const ValueInfo& value : program.values) {
                if (value.var == NoVar) {
                    continue;
                }
                const u16 v = u16(value.var);
                if (GcnReg::IsSgpr(v) && GcnReg::SgprIndex(v) == 2) {
                    saw_sgpr = true;
                    Expect(value.uniform, "SGPR value is uniform");
                }
                if (GcnReg::IsVgpr(v) && GcnReg::VgprIndex(v) == 2) {
                    saw_vgpr = true;
                    Expect(!value.uniform, "VGPR value is varying");
                }
            }
            Expect(saw_sgpr && saw_vgpr, "both destination classes present");
        }
    }
    {
        GcnInst unsupported = Vector("V_PK_ADD_F16", Encoding::VOP3P);
        Src(unsupported, 0, OperandField::VectorGPR, 0);
        Src(unsupported, 1, OperandField::VectorGPR, 1);
        Dst(unsupported, 0, OperandField::VectorGPR, 2);
        Program program;
        if (Build({unsupported}, program)) {
            ExpectEq(program.alu_unsupported, 1, "unsupported ALU counted");
            Expect(!program.unsupported.empty(), "unsupported name recorded");
        }
    }
    {
        GcnInst load = Make("BUFFER_LOAD_DWORD", Encoding::MUBUF, InstCategory::VectorMemory);
        Src(load, 0, OperandField::VectorGPR, 0);
        Src(load, 1, OperandField::VectorGPR, 1);
        Src(load, 2, OperandField::ScalarGPR, 0);
        Dst(load, 0, OperandField::VectorGPR, 4);
        Program program;
        if (Build({load}, program)) {
            ExpectEq(program.memory_nodes, 1, "memory node counted");
            bool found = false;
            for (const GcnV2::Ir::Inst& inst : program.blocks[0].insts) {
                if (inst.op == Op::BufferLoad) {
                    found = true;
                    ExpectEq(program.mem[inst.imm].kind == MemKind::BufferLoad, 1,
                             "buffer load payload is typed");
                }
            }
            Expect(found, "memory instruction is a typed buffer load");
        }
    }
    {
        // SMRD with SQ_SRC_LITERAL: offset=0xFF means src[1] is the dword offset, not SGPR 255.
        // Before the fix this indexed the SSA stacks out of bounds and ir-check crashed.
        GcnInst load = Make("S_LOAD_DWORDX8", Encoding::SMRD, InstCategory::ScalarMemory);
        load.control.smrd.offset = 0xFF;
        load.control.smrd.imm = false;
        load.control.smrd.count = 8;
        Src(load, 0, OperandField::ScalarGPR, 6);
        Src(load, 1, OperandField::LiteralConst, 264);
        Dst(load, 0, OperandField::ScalarGPR, 48);
        Program program;
        if (Build({load}, program)) {
            ExpectEq(program.memory_nodes, 1, "SMRD literal offset: one memory instruction");
            u32 words = 0;
            for (const GcnV2::Ir::Inst& inst : program.blocks[0].insts) {
                if (inst.op == Op::ScalarLoad) {
                    ++words;
                    const MemInfo& mem = program.mem[inst.imm];
                    ExpectEq(mem.offset, 264 * 4, "SMRD literal offset: dword offset in bytes");
                    ExpectEq(mem.word, words - 1, "SMRD literal offset: result word index");
                }
            }
            ExpectEq(words, 8, "SMRD literal offset: eight typed words");
        }
    }
    {
        // An operand register outside the GCN file is malformed input, not a reason to read
        // past the per-variable SSA stacks.
        GcnInst bad = Vector("V_MOV_B32", Encoding::VOP1);
        Src(bad, 0, OperandField::ScalarGPR, 120);
        Dst(bad, 0, OperandField::ScalarGPR, 121);
        Program program;
        if (Build({bad}, program)) {
            ExpectEq(program.alu_translated, 1, "out-of-range operand still builds");
        }
    }
}

void TestArgPoolAndUses() {
    // 1. Hand-built IR: verify arg_pool, SetArgs, AppendArg, Incoming, copy/move semantics,
    //    and BuildUses accuracy for both Inst and Phi users.
    Program program;
    program.blocks.resize(3);
    for (u32 i = 0; i < 3; ++i) {
        program.blocks[i].cfg_block = i;
        program.blocks[i].order = i;
    }
    const u32 v_entry0 =
        program.AddValue(Type::B32, true, ValueKind::Entry, GcnReg::Sgpr(0));
    const u32 v_entry1 =
        program.AddValue(Type::B32, true, ValueKind::Entry, GcnReg::Sgpr(1));
    const u32 v_add =
        program.AddInst(program.blocks[0], Op::IAdd, Type::B32, true, {v_entry0, v_entry1});
    const u32 v_mul =
        program.AddInst(program.blocks[1], Op::IMul, Type::B32, true, {v_add, v_entry0});

    Phi phi;
    phi.var = GcnReg::Sgpr(2);
    phi.type = Type::B32;
    phi.uniform = true;
    phi.result = program.AddValue(Type::B32, true, ValueKind::Phi, phi.var);
    program.Value(phi.result).block = 2;
    program.Value(phi.result).index = 0;
    program.SetIncoming(phi, {v_add, v_mul, NoValue});
    program.blocks[2].phis.push_back(phi);

    const u32 v_sub =
        program.AddInst(program.blocks[2], Op::ISub, Type::B32, true, {phi.result, v_entry1});

    // Test AppendArg and SetArgs on an instruction.
    GcnV2::Ir::Inst& sub_inst = program.blocks[2].insts[0];
    ExpectEq(program.Args(sub_inst).size(), 2, "arg_pool: initial ISub arg count");
    program.AppendArg(sub_inst, v_entry0);
    ExpectEq(program.Args(sub_inst).size(), 3, "arg_pool: AppendArg grows arg count");
    ExpectEq(program.Args(sub_inst)[2], v_entry0, "arg_pool: AppendArg appended value");
    program.SetArgs(sub_inst, {phi.result, v_entry1});
    ExpectEq(program.Args(sub_inst).size(), 2, "arg_pool: SetArgs shrinks in place");
    ExpectEq(program.Args(sub_inst)[0], phi.result, "arg_pool: SetArgs arg 0");
    ExpectEq(program.Args(sub_inst)[1], v_entry1, "arg_pool: SetArgs arg 1");

    // Copy and move semantics: copied Program must own an independent arg_pool and rebound views.
    Program copied = program;
    ExpectEq(copied.arg_pool.size(), program.arg_pool.size(), "arg_pool: copy preserves pool size");
    copied.MutableArgs(copied.blocks[0].insts[0])[0] = v_entry1;
    ExpectEq(program.Args(program.blocks[0].insts[0])[0], v_entry0,
             "arg_pool: mutating copy does not mutate original");
    ExpectEq(copied.blocks[0].insts[0].args[0], v_entry1,
             "arg_pool: copy ArgView is rebound to copied pool");

    Program moved = std::move(copied);
    ExpectEq(moved.Args(moved.blocks[0].insts[0])[0], v_entry1,
             "arg_pool: move preserves args");
    ExpectEq(moved.blocks[0].insts[0].args[0], v_entry1,
             "arg_pool: move ArgView is rebound to moved pool");

    // BuildUses check on original program:
    // v_entry0 is used in block 0 inst 0 arg 0, and block 1 inst 0 arg 1.
    // v_entry1 is used in block 0 inst 0 arg 1, and block 2 inst 0 arg 1.
    // v_add is used in block 1 inst 0 arg 0, and block 2 phi 0 arg 0.
    // v_mul is used in block 2 phi 0 arg 1.
    // phi.result is used in block 2 inst 0 arg 0.
    // v_sub has 0 uses.
    const UseIndex uses = BuildUses(program);
    ExpectEq(uses.Count(v_entry0), 2, "BuildUses: v_entry0 use count");
    ExpectEq(uses.Count(v_entry1), 2, "BuildUses: v_entry1 use count");
    ExpectEq(uses.Count(v_add), 2, "BuildUses: v_add use count (1 inst + 1 phi)");
    ExpectEq(uses.Count(v_mul), 1, "BuildUses: v_mul use count (1 phi)");
    ExpectEq(uses.Count(phi.result), 1, "BuildUses: phi.result use count");
    Expect(!uses.HasUses(v_sub), "BuildUses: v_sub has no uses");

    const auto add_uses = uses.UsesOf(v_add);
    if (add_uses.size() == 2) {
        Expect(add_uses[0] == Use{UseKind::Inst, 1, 0, 0},
               "BuildUses: v_add first use is block 1 inst 0 arg 0");
        Expect(add_uses[1] == Use{UseKind::Phi, 2, 0, 0},
               "BuildUses: v_add second use is block 2 phi 0 arg 0");
    }
    const auto mul_uses = uses[v_mul];
    if (mul_uses.size() == 1) {
        Expect(mul_uses[0] == Use{UseKind::Phi, 2, 0, 1},
               "BuildUses: v_mul use is block 2 phi 0 arg 1");
    }

    // AppendArg/AppendIncoming relocate a non-tail range to the end of the pool. shrink_to_fit
    // makes the following resize reallocate, the case where the old data pointer dies.
    {
        Program grow;
        grow.blocks.resize(1);
        grow.blocks[0].cfg_block = 0;
        grow.blocks[0].order = 0;
        const u32 g0 =
            grow.AddValue(Type::B32, true, ValueKind::Entry, GcnReg::Sgpr(10));
        const u32 g1 =
            grow.AddValue(Type::B32, true, ValueKind::Entry, GcnReg::Sgpr(11));
        const u32 g2 =
            grow.AddValue(Type::B32, true, ValueKind::Entry, GcnReg::Sgpr(12));
        (void)grow.AddInst(grow.blocks[0], Op::IAdd, Type::B32, true, {g0, g1});
        (void)grow.AddInst(grow.blocks[0], Op::IMul, Type::B32, true, {g1, g2});
        GcnV2::Ir::Inst& head = grow.blocks[0].insts[0];
        const u32 old_begin = head.arg_begin;
        grow.arg_pool.shrink_to_fit();
        // shrink_to_fit is not required to drop the spare capacity; only compare data pointers
        // (the reallocation case) when this standard library did shrink.
        const bool head_exact = grow.arg_pool.capacity() == grow.arg_pool.size();
        const u32* old_pool = grow.arg_pool.data();
        grow.AppendArg(head, g2);
        if (head_exact) {
            Expect(grow.arg_pool.data() != old_pool,
                   "arg_pool: non-tail AppendArg reallocated the pool");
        }
        Expect(head.arg_begin != old_begin, "arg_pool: non-tail AppendArg moved the range");
        Expect(grow.Args(head).size() == 3 && grow.Args(head)[0] == g0 && grow.Args(head)[1] == g1 &&
                   grow.Args(head)[2] == g2,
               "arg_pool: non-tail AppendArg keeps the old args and appends");
        Expect(grow.Args(grow.blocks[0].insts[1]).size() == 2 &&
                   grow.Args(grow.blocks[0].insts[1])[0] == g1,
               "arg_pool: other instruction keeps its range");

        Phi p0;
        p0.type = Type::B32;
        p0.uniform = true;
        p0.var = GcnReg::Sgpr(13);
        p0.result = grow.AddValue(Type::B32, true, ValueKind::Phi, p0.var);
        Phi p1;
        p1.type = Type::B32;
        p1.uniform = true;
        p1.var = GcnReg::Sgpr(14);
        p1.result = grow.AddValue(Type::B32, true, ValueKind::Phi, p1.var);
        grow.SetIncoming(p0, {g0, g1, g2});
        grow.SetIncoming(p1, {g1, g2});
        grow.blocks[0].phis.push_back(p0);
        grow.blocks[0].phis.push_back(p1);
        grow.arg_pool.shrink_to_fit();
        const bool incoming_exact = grow.arg_pool.capacity() == grow.arg_pool.size();
        old_pool = grow.arg_pool.data();
        grow.AppendIncoming(grow.blocks[0].phis[0], g0);
        if (incoming_exact) {
            Expect(grow.arg_pool.data() != old_pool,
                   "arg_pool: non-tail AppendIncoming reallocated the pool");
        }
        Expect(grow.Incoming(grow.blocks[0].phis[0]).size() == 4 &&
                   grow.Incoming(grow.blocks[0].phis[0])[3] == g0,
               "arg_pool: non-tail AppendIncoming keeps the old incoming and appends");
        Expect(grow.Incoming(grow.blocks[0].phis[1]).size() == 2 &&
                   grow.Incoming(grow.blocks[0].phis[1])[0] == g1,
               "arg_pool: other phi keeps its incoming");
    }

    // SetArgs/SetIncoming may receive a slice of their own pool: growing across a reallocation
    // and copying over an overlapping destination must not read freed or overwritten words.
    {
        Program alias;
        alias.blocks.resize(1);
        alias.blocks[0].cfg_block = 0;
        alias.blocks[0].order = 0;
        const u32 a0 =
            alias.AddValue(Type::B32, true, ValueKind::Entry, GcnReg::Sgpr(20));
        const u32 a1 =
            alias.AddValue(Type::B32, true, ValueKind::Entry, GcnReg::Sgpr(21));
        const u32 a2 =
            alias.AddValue(Type::B32, true, ValueKind::Entry, GcnReg::Sgpr(22));
        (void)alias.AddInst(alias.blocks[0], Op::IAdd, Type::B32, true, {a0, a1, a2, a0});
        (void)alias.AddInst(alias.blocks[0], Op::ISub, Type::B32, true, {a1});
        GcnV2::Ir::Inst& src = alias.blocks[0].insts[0];
        GcnV2::Ir::Inst& dst = alias.blocks[0].insts[1];
        alias.arg_pool.shrink_to_fit();
        const bool alias_exact = alias.arg_pool.capacity() == alias.arg_pool.size();
        const u32* pool_before = alias.arg_pool.data();
        alias.SetArgs(dst, alias.Args(src));
        if (alias_exact) {
            Expect(alias.arg_pool.data() != pool_before,
                   "SetArgs: self-aliased growth reallocated the pool");
        }
        const std::span<const u32> grown = alias.Args(dst);
        Expect(grown.size() == 4 && grown[0] == a0 && grown[1] == a1 && grown[2] == a2 &&
                   grown[3] == a0,
               "SetArgs: self-aliased growth copies the source words");
        Expect(alias.Args(src).size() == 4 && alias.Args(src)[3] == a0,
               "SetArgs: self-aliased growth leaves the source range");

        // Overlapping left shift: the destination starts before the source range.
        alias.SetArgs(src, alias.Args(src).subspan(1, 3));
        Expect(alias.Args(src).size() == 3 && alias.Args(src)[0] == a1 &&
                   alias.Args(src)[1] == a2 && alias.Args(src)[2] == a0,
               "SetArgs: overlapping left shift copies the right words");

        // Shrinking to an empty list releases the range without touching the pool.
        const size_t pool_size = alias.arg_pool.size();
        alias.SetArgs(dst, {});
        ExpectEq(alias.Args(dst).size(), 0, "SetArgs: shrink to empty");
        ExpectEq(dst.arg_count, 0, "SetArgs: shrink to empty clears the count");
        ExpectEq(alias.arg_pool.size(), pool_size, "SetArgs: shrink to empty keeps the pool");

        Phi qsrc;
        qsrc.type = Type::B32;
        qsrc.uniform = true;
        qsrc.var = GcnReg::Sgpr(23);
        qsrc.result = alias.AddValue(Type::B32, true, ValueKind::Phi, qsrc.var);
        Phi qdst;
        qdst.type = Type::B32;
        qdst.uniform = true;
        qdst.var = GcnReg::Sgpr(24);
        qdst.result = alias.AddValue(Type::B32, true, ValueKind::Phi, qdst.var);
        alias.SetIncoming(qsrc, {a0, a1, a2});
        alias.SetIncoming(qdst, {a0});
        alias.arg_pool.shrink_to_fit();
        alias.SetIncoming(qdst, alias.Incoming(qsrc));
        Expect(alias.Incoming(qdst).size() == 3 && alias.Incoming(qdst)[0] == a0 &&
                   alias.Incoming(qdst)[2] == a2,
               "SetIncoming: self-aliased growth copies the source words");
        alias.SetIncoming(qsrc, alias.Incoming(qsrc).first(2));
        Expect(alias.Incoming(qsrc).size() == 2 && alias.Incoming(qsrc)[1] == a1,
               "SetIncoming: overlapping shrink copies the right words");
    }

    // Overlap in the direction a forward copy cannot survive: the destination starts inside the
    // source range, so the first destination write lands on the next word std::copy_n would read.
    {
        Program shift;
        shift.blocks.resize(1);
        shift.blocks[0].cfg_block = 0;
        shift.blocks[0].order = 0;
        const u32 o0 =
            shift.AddValue(Type::B32, true, ValueKind::Entry, GcnReg::Sgpr(40));
        const u32 o1 =
            shift.AddValue(Type::B32, true, ValueKind::Entry, GcnReg::Sgpr(41));
        const u32 o2 =
            shift.AddValue(Type::B32, true, ValueKind::Entry, GcnReg::Sgpr(42));
        const u32 o3 =
            shift.AddValue(Type::B32, true, ValueKind::Entry, GcnReg::Sgpr(43));
        (void)shift.AddInst(shift.blocks[0], Op::IAdd, Type::B32, true, {o0, o1, o2, o3});
        (void)shift.AddInst(shift.blocks[0], Op::ISub, Type::B32, true, {o0, o1});
        GcnV2::Ir::Inst& wide = shift.blocks[0].insts[0];
        GcnV2::Ir::Inst& late = shift.blocks[0].insts[1];
        // Point the second range at the middle of the first: overlapping caller slices never
        // come out of the allocator itself, so the overlap is set up explicitly.
        late.arg_begin = wide.arg_begin + 2;
        late.arg_count = 2;
        shift.RebindArgViews();
        shift.SetArgs(late, shift.Args(wide).subspan(1, 2));
        Expect(shift.Args(late).size() == 2 && shift.Args(late)[0] == o1 &&
                   shift.Args(late)[1] == o2,
               "SetArgs: overlapping right shift copies the right words");

        Phi wide_phi;
        wide_phi.type = Type::B32;
        wide_phi.uniform = true;
        wide_phi.var = GcnReg::Sgpr(44);
        wide_phi.result = shift.AddValue(Type::B32, true, ValueKind::Phi, wide_phi.var);
        Phi late_phi;
        late_phi.type = Type::B32;
        late_phi.uniform = true;
        late_phi.var = GcnReg::Sgpr(45);
        late_phi.result = shift.AddValue(Type::B32, true, ValueKind::Phi, late_phi.var);
        shift.SetIncoming(wide_phi, {o0, o1, o2, o3});
        late_phi.arg_begin = wide_phi.arg_begin + 2;
        late_phi.arg_count = 2;
        shift.SetIncoming(late_phi, shift.Incoming(wide_phi).subspan(1, 2));
        Expect(shift.Incoming(late_phi).size() == 2 && shift.Incoming(late_phi)[0] == o1 &&
                   shift.Incoming(late_phi)[1] == o2,
               "SetIncoming: overlapping right shift copies the right words");
    }

    // Assignment operators must deep-copy the pool and rebind every ArgView to the new owner.
    {
        Program assigned;
        assigned = program;
        ExpectEq(assigned.arg_pool.size(), program.arg_pool.size(),
                 "arg_pool: copy assignment preserves the pool");
        Expect(assigned.blocks[0].insts[0].args.pool == &assigned.arg_pool,
               "arg_pool: copy assignment rebinds ArgView");
        ExpectEq(assigned.Args(assigned.blocks[0].insts[0])[0], v_entry0,
                 "arg_pool: copy assignment args");
        assigned.MutableArgs(assigned.blocks[0].insts[0])[0] = v_entry1;
        ExpectEq(program.Args(program.blocks[0].insts[0])[0], v_entry0,
                 "arg_pool: mutating an assigned copy does not mutate the original");

        Program tmp = program;
        Program move_assigned;
        move_assigned = std::move(tmp);
        Expect(move_assigned.blocks[0].insts[0].args.pool == &move_assigned.arg_pool,
               "arg_pool: move assignment rebinds ArgView");
        ExpectEq(move_assigned.Args(move_assigned.blocks[0].insts[0])[0], v_entry0,
                 "arg_pool: move assignment preserves args");
    }

    // BuildUses must ignore the empty program, NoValue and out-of-range ids, and keep every use
    // of one value inside a single instruction.
    {
        const UseIndex empty = BuildUses(Program{});
        ExpectEq(empty.ranges.size(), 0, "BuildUses: empty program has no ranges");
        Expect(!empty.HasUses(0), "BuildUses: empty program has no uses");
        Expect(empty.UsesOf(NoValue).empty(), "BuildUses: empty program has no NoValue uses");
    }
    {
        Program edge;
        edge.blocks.resize(1);
        edge.blocks[0].cfg_block = 0;
        edge.blocks[0].order = 0;
        const u32 value =
            edge.AddValue(Type::B32, true, ValueKind::Entry, GcnReg::Sgpr(30));
        (void)edge.AddInst(edge.blocks[0], Op::IAdd, Type::B32, true,
                           {value, value, NoValue, value + 1000, value});
        const UseIndex edge_uses = BuildUses(edge);
        ExpectEq(edge_uses.Count(value), 3, "BuildUses: duplicate uses in one instruction");
        ExpectEq(edge_uses.pool.size(), 3,
                 "BuildUses: NoValue and out-of-range values are skipped");
        ExpectEq(edge_uses.Count(NoValue), 0, "BuildUses: NoValue has no range");
        const auto edge_span = edge_uses.UsesOf(value);
        if (edge_span.size() == 3) {
            Expect(edge_span[0] == Use{UseKind::Inst, 0, 0, 0},
                   "BuildUses: duplicate use at arg 0");
            Expect(edge_span[1] == Use{UseKind::Inst, 0, 0, 1},
                   "BuildUses: duplicate use at arg 1");
            Expect(edge_span[2] == Use{UseKind::Inst, 0, 0, 4},
                   "BuildUses: use after a skipped operand");
        }
    }
}

} // namespace

int main() {
    TestScalar();
    TestVector();
    TestLane();
    TestIntegerAndConversions();
    TestSccAndModifiers();
    TestPartialExecWrite();
    TestSsa();
    TestArgPoolAndUses();
    if (failures == 0) {
        std::printf("PASS: gcn IR ALU semantics, SSA, uniform/varying and opaque nodes\n");
        return 0;
    }
    std::printf("FAIL: %d checks\n", failures);
    return 1;
}
