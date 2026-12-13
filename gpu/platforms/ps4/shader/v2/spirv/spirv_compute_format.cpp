// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Runtime V#[3] formatted buffer load/store lowering for Compute shaders (BB_V2_COMPUTE_FORMATTED).
// Eliminates translation-time V# format specialization (buffer_form refusals & per-format CS
// recompiles) by decoding dfmt, nfmt and DST_SEL directly from V#[3] at runtime.
#include <array>
#include <vector>

#include "shader/v2/spirv/ps4_spirv_emitter.h"

namespace GcnV2::Spirv {

namespace {

constexpr u32 kFmtInvalid = 0u;
constexpr u32 kFmt8 = 1u;
constexpr u32 kFmt16 = 2u;
constexpr u32 kFmt8_8 = 3u;
constexpr u32 kFmt32 = 4u;
constexpr u32 kFmt16_16 = 5u;
constexpr u32 kFmt10_11_11 = 6u;
constexpr u32 kFmt11_11_10 = 7u;
constexpr u32 kFmt10_10_10_2 = 8u;
constexpr u32 kFmt2_10_10_10 = 9u;
constexpr u32 kFmt8_8_8_8 = 10u;
constexpr u32 kFmt32_32 = 11u;
constexpr u32 kFmt16_16_16_16 = 12u;
constexpr u32 kFmt32_32_32 = 13u;
constexpr u32 kFmt32_32_32_32 = 14u;

constexpr u32 kNfmtUnorm = 0u;
constexpr u32 kNfmtSnorm = 1u;
constexpr u32 kNfmtUscaled = 2u;
constexpr u32 kNfmtSscaled = 3u;
constexpr u32 kNfmtUint = 4u;
constexpr u32 kNfmtSint = 5u;
constexpr u32 kNfmtSnormNz = 6u;
constexpr u32 kNfmtFloat = 7u;

} // namespace

bool Ps4SpirvContext::EmitComputeFormattedLoad(const Ir::Inst& inst, const Ir::MemInfo& mem) {
    const auto args = program_.Args(inst);
    if (mem.resource_arg == Ir::NoArg || mem.resource_arg + 4u > args.size()) {
        return Fail("buffer_form", "compute formatted load has no four-word V# operand");
    }
    const auto u32_t = T(Basic::U32);
    const auto i32_t = T(Basic::I32);
    const auto f32_t = T(Basic::F32);
    const auto b1_t = T(Basic::Bool);

    const Sirit::Id d3 = AsU32(Value(args[mem.resource_arg + 3]));
    const Sirit::Id dfmt = module_.OpBitFieldUExtract(u32_t, d3, ConstU32(15), ConstU32(4));
    const Sirit::Id nfmt = module_.OpBitFieldUExtract(u32_t, d3, ConstU32(12), ConstU32(3));
    const Sirit::Id address = BufferAddress(inst, mem);

    const auto eq_u32 = [&](Sirit::Id a, u32 c) { return module_.OpIEqual(b1_t, a, ConstU32(c)); };
    const auto sel_u32 = [&](Sirit::Id c, Sirit::Id a, Sirit::Id b) {
        return module_.OpSelect(u32_t, c, a, b);
    };
    const auto word_at = [&](u32 w) {
        return w == 0 ? address : AddU32(address, ConstU32(w * 4u));
    };

    const Sirit::Id is_uint = eq_u32(nfmt, kNfmtUint);
    const Sirit::Id is_sint = eq_u32(nfmt, kNfmtSint);
    const Sirit::Id is_int = module_.OpLogicalOr(b1_t, is_uint, is_sint);
    const Sirit::Id is_snorm =
        module_.OpLogicalOr(b1_t, eq_u32(nfmt, kNfmtSnorm), eq_u32(nfmt, kNfmtSnormNz));
    const Sirit::Id is_uscaled = eq_u32(nfmt, kNfmtUscaled);
    const Sirit::Id is_sscaled = eq_u32(nfmt, kNfmtSscaled);
    const Sirit::Id is_float = eq_u32(nfmt, kNfmtFloat);

    const auto f32_to_u32 = [&](Sirit::Id v) { return module_.OpBitcast(u32_t, v); };
    const auto u32_to_i32 = [&](Sirit::Id v) { return module_.OpBitcast(i32_t, v); };
    const auto u32_to_f32 = [&](Sirit::Id v) { return module_.OpBitcast(f32_t, v); };

    // Decode a single N-bit field from `word` at `bit_off` according to runtime `nfmt`.
    const auto decode_8 = [&](Sirit::Id word, u32 idx) -> Sirit::Id {
        const Sirit::Id uval = module_.OpBitFieldUExtract(u32_t, word, ConstU32(idx * 8u), ConstU32(8u));
        const Sirit::Id sval = module_.OpBitcast(
            u32_t, module_.OpBitFieldSExtract(i32_t, u32_to_i32(word), ConstU32(idx * 8u), ConstU32(8u)));
        const Sirit::Id unorm_v = module_.OpCompositeExtract(
            f32_t, module_.OpUnpackUnorm4x8(Vec(f32_t, 4), word), idx);
        const Sirit::Id snorm_v = module_.OpCompositeExtract(
            f32_t, module_.OpUnpackSnorm4x8(Vec(f32_t, 4), word), idx);
        const Sirit::Id uscaled_v = module_.OpConvertUToF(f32_t, uval);
        const Sirit::Id sscaled_v = module_.OpConvertSToF(f32_t, u32_to_i32(sval));
        Sirit::Id res = f32_to_u32(unorm_v);
        res = sel_u32(is_snorm, f32_to_u32(snorm_v), res);
        res = sel_u32(is_uscaled, f32_to_u32(uscaled_v), res);
        res = sel_u32(is_sscaled, f32_to_u32(sscaled_v), res);
        res = sel_u32(is_uint, uval, res);
        res = sel_u32(is_sint, sval, res);
        return res;
    };

    const auto decode_16 = [&](Sirit::Id word, u32 idx) -> Sirit::Id {
        const Sirit::Id uval =
            module_.OpBitFieldUExtract(u32_t, word, ConstU32(idx * 16u), ConstU32(16u));
        const Sirit::Id sval = module_.OpBitcast(
            u32_t,
            module_.OpBitFieldSExtract(i32_t, u32_to_i32(word), ConstU32(idx * 16u), ConstU32(16u)));
        const Sirit::Id unorm_v = module_.OpCompositeExtract(
            f32_t, module_.OpUnpackUnorm2x16(Vec(f32_t, 2), word), idx);
        const Sirit::Id snorm_v = module_.OpCompositeExtract(
            f32_t, module_.OpUnpackSnorm2x16(Vec(f32_t, 2), word), idx);
        const Sirit::Id half_v = module_.OpCompositeExtract(
            f32_t, module_.OpUnpackHalf2x16(Vec(f32_t, 2), word), idx);
        const Sirit::Id uscaled_v = module_.OpConvertUToF(f32_t, uval);
        const Sirit::Id sscaled_v = module_.OpConvertSToF(f32_t, u32_to_i32(sval));
        Sirit::Id res = f32_to_u32(unorm_v);
        res = sel_u32(is_snorm, f32_to_u32(snorm_v), res);
        res = sel_u32(is_uscaled, f32_to_u32(uscaled_v), res);
        res = sel_u32(is_sscaled, f32_to_u32(sscaled_v), res);
        res = sel_u32(is_float, f32_to_u32(half_v), res);
        res = sel_u32(is_uint, uval, res);
        res = sel_u32(is_sint, sval, res);
        return res;
    };

    const auto decode_packed_bits = [&](Sirit::Id word, u32 bit_off, u32 width) -> Sirit::Id {
        const Sirit::Id uval =
            module_.OpBitFieldUExtract(u32_t, word, ConstU32(bit_off), ConstU32(width));
        const Sirit::Id sval = module_.OpBitcast(
            u32_t,
            module_.OpBitFieldSExtract(i32_t, u32_to_i32(word), ConstU32(bit_off), ConstU32(width)));
        const f32 umax = static_cast<f32>((1u << width) - 1u);
        const f32 smax = static_cast<f32>((1u << (width - 1u)) - 1u);
        const Sirit::Id uf = module_.OpConvertUToF(f32_t, uval);
        const Sirit::Id sf = module_.OpConvertSToF(f32_t, u32_to_i32(sval));
        const Sirit::Id unorm_v = module_.OpFMul(f32_t, uf, ConstF32(1.0f / umax));
        const Sirit::Id snorm_v = module_.OpFClamp(
            f32_t, module_.OpFMul(f32_t, sf, ConstF32(1.0f / smax)), ConstF32(-1.0f),
            ConstF32(1.0f));
        Sirit::Id res = f32_to_u32(unorm_v);
        res = sel_u32(is_snorm, f32_to_u32(snorm_v), res);
        res = sel_u32(is_uscaled, f32_to_u32(uf), res);
        res = sel_u32(is_sscaled, f32_to_u32(sf), res);
        res = sel_u32(is_uint, uval, res);
        res = sel_u32(is_sint, sval, res);
        return res;
    };
    (void)u32_to_f32;

    const auto& raw_vars = compute_fmt_raw_vars_;
    for (u32 i = 0; i < 4; ++i) {
        module_.OpStore(raw_vars[i], ConstU32(0));
    }

    auto emit_case = [&](u32 target_dfmt, auto&& body) {
        const Sirit::Id cond = eq_u32(dfmt, target_dfmt);
        const auto then_lbl = module_.OpLabel();
        const auto merge_lbl = module_.OpLabel();
        module_.OpSelectionMerge(merge_lbl, spv::SelectionControlMask::MaskNone);
        module_.OpBranchConditional(cond, then_lbl, merge_lbl);
        module_.AddLabel(then_lbl);
        body();
        module_.OpBranch(merge_lbl);
        AddLabel(merge_lbl);
        SetBlockExitLabel(CurrentBlock(), merge_lbl);
    };

    emit_case(kFmt8, [&] {
        const Sirit::Id w = LoadSubDword(inst, mem, address, 1);
        module_.OpStore(raw_vars[0], decode_8(w, 0));
    });
    emit_case(kFmt16, [&] {
        const Sirit::Id w = LoadSubDword(inst, mem, address, 2);
        module_.OpStore(raw_vars[0], decode_16(w, 0));
    });
    emit_case(kFmt8_8, [&] {
        const Sirit::Id w = LoadSubDword(inst, mem, address, 2);
        module_.OpStore(raw_vars[0], decode_8(w, 0));
        module_.OpStore(raw_vars[1], decode_8(w, 1));
    });
    emit_case(kFmt32, [&] {
        module_.OpStore(raw_vars[0], LoadWord(inst, mem, word_at(0)));
    });
    emit_case(kFmt16_16, [&] {
        const Sirit::Id w = LoadWord(inst, mem, word_at(0));
        module_.OpStore(raw_vars[0], decode_16(w, 0));
        module_.OpStore(raw_vars[1], decode_16(w, 1));
    });
    emit_case(kFmt10_11_11, [&] {
        const Sirit::Id w = LoadWord(inst, mem, word_at(0));
        module_.OpStore(raw_vars[0],
                        f32_to_u32(UfloatToF32(6, module_.OpBitFieldUExtract(u32_t, w, ConstU32(0), ConstU32(11)))));
        module_.OpStore(raw_vars[1],
                        f32_to_u32(UfloatToF32(6, module_.OpBitFieldUExtract(u32_t, w, ConstU32(11), ConstU32(11)))));
        module_.OpStore(raw_vars[2],
                        f32_to_u32(UfloatToF32(5, module_.OpBitFieldUExtract(u32_t, w, ConstU32(22), ConstU32(10)))));
    });
    emit_case(kFmt11_11_10, [&] {
        const Sirit::Id w = LoadWord(inst, mem, word_at(0));
        module_.OpStore(raw_vars[0],
                        f32_to_u32(UfloatToF32(5, module_.OpBitFieldUExtract(u32_t, w, ConstU32(0), ConstU32(10)))));
        module_.OpStore(raw_vars[1],
                        f32_to_u32(UfloatToF32(6, module_.OpBitFieldUExtract(u32_t, w, ConstU32(10), ConstU32(11)))));
        module_.OpStore(raw_vars[2],
                        f32_to_u32(UfloatToF32(6, module_.OpBitFieldUExtract(u32_t, w, ConstU32(21), ConstU32(11)))));
    });
    emit_case(kFmt10_10_10_2, [&] {
        const Sirit::Id w = LoadWord(inst, mem, word_at(0));
        module_.OpStore(raw_vars[0], decode_packed_bits(w, 0, 2));
        module_.OpStore(raw_vars[1], decode_packed_bits(w, 2, 10));
        module_.OpStore(raw_vars[2], decode_packed_bits(w, 12, 10));
        module_.OpStore(raw_vars[3], decode_packed_bits(w, 22, 10));
    });
    emit_case(kFmt2_10_10_10, [&] {
        const Sirit::Id w = LoadWord(inst, mem, word_at(0));
        module_.OpStore(raw_vars[0], decode_packed_bits(w, 0, 10));
        module_.OpStore(raw_vars[1], decode_packed_bits(w, 10, 10));
        module_.OpStore(raw_vars[2], decode_packed_bits(w, 20, 10));
        module_.OpStore(raw_vars[3], decode_packed_bits(w, 30, 2));
    });
    emit_case(kFmt8_8_8_8, [&] {
        const Sirit::Id w = LoadWord(inst, mem, word_at(0));
        for (u32 i = 0; i < 4; ++i) {
            module_.OpStore(raw_vars[i], decode_8(w, i));
        }
    });
    emit_case(kFmt32_32, [&] {
        module_.OpStore(raw_vars[0], LoadWord(inst, mem, word_at(0)));
        module_.OpStore(raw_vars[1], LoadWord(inst, mem, word_at(1)));
    });
    emit_case(kFmt16_16_16_16, [&] {
        const Sirit::Id lo = LoadWord(inst, mem, word_at(0));
        const Sirit::Id hi = LoadWord(inst, mem, word_at(1));
        module_.OpStore(raw_vars[0], decode_16(lo, 0));
        module_.OpStore(raw_vars[1], decode_16(lo, 1));
        module_.OpStore(raw_vars[2], decode_16(hi, 0));
        module_.OpStore(raw_vars[3], decode_16(hi, 1));
    });
    emit_case(kFmt32_32_32, [&] {
        for (u32 i = 0; i < 3; ++i) {
            module_.OpStore(raw_vars[i], LoadWord(inst, mem, word_at(i)));
        }
    });
    emit_case(kFmt32_32_32_32, [&] {
        for (u32 i = 0; i < 4; ++i) {
            module_.OpStore(raw_vars[i], LoadWord(inst, mem, word_at(i)));
        }
    });

    std::array<Sirit::Id, 4> raw{};
    for (u32 i = 0; i < 4; ++i) {
        raw[i] = module_.OpLoad(u32_t, raw_vars[i]);
    }

    // Apply DST_SEL (with GCN RemapSwizzle for 10_10_10_2, 11_11_10, and single-channel Alpha->Red).
    std::array<Sirit::Id, 4> sel{};
    for (u32 k = 0; k < 4; ++k) {
        sel[k] = module_.OpBitFieldUExtract(u32_t, d3, ConstU32(3u * k), ConstU32(3u));
    }
    const Sirit::Id is_rev = eq_u32(dfmt, kFmt10_10_10_2);
    const Sirit::Id is_xz = eq_u32(dfmt, kFmt11_11_10);
    const Sirit::Id is_single = module_.OpLogicalOr(
        b1_t, eq_u32(dfmt, kFmt8),
        module_.OpLogicalOr(b1_t, eq_u32(dfmt, kFmt16), eq_u32(dfmt, kFmt32)));
    std::array<Sirit::Id, 4> mapped{};
    mapped[0] = sel_u32(is_rev, sel[3], sel_u32(is_xz, sel[2], sel[0]));
    mapped[1] = sel_u32(is_rev, sel[2], sel[1]);
    mapped[2] = sel_u32(is_rev, sel[1], sel_u32(is_xz, sel[0], sel[2]));
    mapped[3] = sel_u32(is_rev, sel[0], sel[3]);
    for (u32 k = 0; k < 4; ++k) {
        const Sirit::Id a2r = sel_u32(eq_u32(sel[k], 7u), ConstU32(4u), sel[k]);
        mapped[k] = sel_u32(is_single, a2r, mapped[k]);
    }

    const Sirit::Id one_bits = sel_u32(is_int, ConstU32(1u), ConstU32(0x3F800000u));
    const Sirit::Id is_valid = module_.OpINotEqual(b1_t, dfmt, ConstU32(kFmtInvalid));
    const std::vector<u32> results = MemResults(inst.imm);
    for (u32 k = 0; k < mem.words && k < 4u; ++k) {
        if (k >= results.size() || results[k] == Ir::NoValue) {
            continue;
        }
        Sirit::Id v = ConstU32(0);
        v = sel_u32(eq_u32(mapped[k], 1u), one_bits, v);
        v = sel_u32(eq_u32(mapped[k], 4u), raw[0], v);
        v = sel_u32(eq_u32(mapped[k], 5u), raw[1], v);
        v = sel_u32(eq_u32(mapped[k], 6u), raw[2], v);
        v = sel_u32(eq_u32(mapped[k], 7u), raw[3], v);
        v = sel_u32(is_valid, v, ConstU32(0));
        SetValue(results[k], v, u32_t);
    }
    return true;
}

bool Ps4SpirvContext::EmitComputeFormattedStore(const Ir::Inst& inst, const Ir::MemInfo& mem) {
    const auto args = program_.Args(inst);
    if (mem.resource_arg == Ir::NoArg || mem.resource_arg + 4u > args.size()) {
        return Fail("buffer_form", "compute formatted store has no four-word V# operand");
    }
    const auto u32_t = T(Basic::U32);
    const auto f32_t = T(Basic::F32);
    const auto b1_t = T(Basic::Bool);

    const Sirit::Id d3 = AsU32(Value(args[mem.resource_arg + 3]));
    const Sirit::Id dfmt = module_.OpBitFieldUExtract(u32_t, d3, ConstU32(15), ConstU32(4));
    const Sirit::Id nfmt = module_.OpBitFieldUExtract(u32_t, d3, ConstU32(12), ConstU32(3));
    const Sirit::Id address = BufferAddress(inst, mem);

    const auto eq_u32 = [&](Sirit::Id a, u32 c) { return module_.OpIEqual(b1_t, a, ConstU32(c)); };
    const auto sel_u32 = [&](Sirit::Id c, Sirit::Id a, Sirit::Id b) {
        return module_.OpSelect(u32_t, c, a, b);
    };
    const auto word_at = [&](u32 w) {
        return w == 0 ? address : AddU32(address, ConstU32(w * 4u));
    };

    const Sirit::Id is_uint = eq_u32(nfmt, kNfmtUint);
    const Sirit::Id is_sint = eq_u32(nfmt, kNfmtSint);
    const Sirit::Id is_int = module_.OpLogicalOr(b1_t, is_uint, is_sint);
    const Sirit::Id is_snorm =
        module_.OpLogicalOr(b1_t, eq_u32(nfmt, kNfmtSnorm), eq_u32(nfmt, kNfmtSnormNz));
    const Sirit::Id is_float = eq_u32(nfmt, kNfmtFloat);

    std::array<Sirit::Id, 4> data{ConstU32(0), ConstU32(0), ConstU32(0), ConstU32(0)};
    for (u32 i = 0; i < 4u && i < mem.data_words; ++i) {
        data[i] = AsU32(Value(args[mem.data_arg + i]));
    }

    // Compute runtime inverse DST_SEL swizzle.
    std::array<Sirit::Id, 4> sel{};
    for (u32 k = 0; k < 4; ++k) {
        sel[k] = module_.OpBitFieldUExtract(u32_t, d3, ConstU32(3u * k), ConstU32(3u));
    }
    const Sirit::Id is_rev = eq_u32(dfmt, kFmt10_10_10_2);
    const Sirit::Id is_xz = eq_u32(dfmt, kFmt11_11_10);
    const Sirit::Id is_single = module_.OpLogicalOr(
        b1_t, eq_u32(dfmt, kFmt8),
        module_.OpLogicalOr(b1_t, eq_u32(dfmt, kFmt16), eq_u32(dfmt, kFmt32)));
    std::array<Sirit::Id, 4> mapped{};
    mapped[0] = sel_u32(is_rev, sel[3], sel_u32(is_xz, sel[2], sel[0]));
    mapped[1] = sel_u32(is_rev, sel[2], sel[1]);
    mapped[2] = sel_u32(is_rev, sel[1], sel_u32(is_xz, sel[0], sel[2]));
    mapped[3] = sel_u32(is_rev, sel[0], sel[3]);
    for (u32 k = 0; k < 4; ++k) {
        const Sirit::Id a2r = sel_u32(eq_u32(sel[k], 7u), ConstU32(4u), sel[k]);
        mapped[k] = sel_u32(is_single, a2r, mapped[k]);
    }
    std::array<Sirit::Id, 4> comp_u{};
    std::array<Sirit::Id, 4> comp_f{};
    for (u32 c = 0; c < 4; ++c) {
        Sirit::Id v = ConstU32(0);
        for (u32 k = 4; k-- > 0;) {
            v = sel_u32(eq_u32(mapped[k], 4u + c), data[k], v);
        }
        comp_u[c] = NoteType(v, u32_t);
        comp_f[c] = NoteType(module_.OpBitcast(f32_t, v), f32_t);
    }

    const auto pack4x8 = [&]() -> Sirit::Id {
        Sirit::Id iw = comp_u[0];
        iw = module_.OpBitFieldInsert(u32_t, iw, comp_u[1], ConstU32(8), ConstU32(8));
        iw = module_.OpBitFieldInsert(u32_t, iw, comp_u[2], ConstU32(16), ConstU32(8));
        iw = module_.OpBitFieldInsert(u32_t, iw, comp_u[3], ConstU32(24), ConstU32(8));
        const Sirit::Id fv = module_.OpCompositeConstruct(
            Vec(f32_t, 4), std::vector<Sirit::Id>{comp_f[0], comp_f[1], comp_f[2], comp_f[3]});
        const Sirit::Id un = module_.OpPackUnorm4x8(u32_t, fv);
        const Sirit::Id sn = module_.OpPackSnorm4x8(u32_t, fv);
        return sel_u32(is_int, iw, sel_u32(is_snorm, sn, un));
    };

    const auto pack2x16 = [&](u32 a, u32 b) -> Sirit::Id {
        const Sirit::Id iw = module_.OpBitFieldInsert(u32_t, comp_u[a], comp_u[b], ConstU32(16), ConstU32(16));
        const Sirit::Id fv =
            module_.OpCompositeConstruct(Vec(f32_t, 2), std::vector<Sirit::Id>{comp_f[a], comp_f[b]});
        const Sirit::Id un = module_.OpPackUnorm2x16(u32_t, fv);
        const Sirit::Id sn = module_.OpPackSnorm2x16(u32_t, fv);
        const Sirit::Id hf = module_.OpPackHalf2x16(u32_t, fv);
        return sel_u32(is_int, iw, sel_u32(is_float, hf, sel_u32(is_snorm, sn, un)));
    };

    const auto pack_bits = [&](u32 idx, u32 width) -> Sirit::Id {
        const f32 umax = static_cast<f32>((1u << width) - 1u);
        const f32 smax = static_cast<f32>((1u << (width - 1u)) - 1u);
        const Sirit::Id uc = module_.OpFClamp(f32_t, comp_f[idx], ConstF32(0.0f), ConstF32(1.0f));
        const Sirit::Id uval =
            module_.OpConvertFToU(u32_t, module_.OpRoundEven(f32_t, module_.OpFMul(f32_t, uc, ConstF32(umax))));
        const Sirit::Id sc = module_.OpFClamp(f32_t, comp_f[idx], ConstF32(-1.0f), ConstF32(1.0f));
        const Sirit::Id sval = module_.OpBitcast(
            u32_t, module_.OpConvertFToS(
                       T(Basic::I32),
                       module_.OpRoundEven(f32_t, module_.OpFMul(f32_t, sc, ConstF32(smax)))));
        return sel_u32(is_int, comp_u[idx], sel_u32(is_snorm, sval, uval));
    };

    bool ok = true;
    auto emit_case = [&](u32 target_dfmt, auto&& body) {
        if (!ok) {
            return;
        }
        const Sirit::Id cond = eq_u32(dfmt, target_dfmt);
        const auto then_lbl = module_.OpLabel();
        const auto merge_lbl = module_.OpLabel();
        module_.OpSelectionMerge(merge_lbl, spv::SelectionControlMask::MaskNone);
        module_.OpBranchConditional(cond, then_lbl, merge_lbl);
        module_.AddLabel(then_lbl);
        if (!body()) {
            ok = false;
        }
        module_.OpBranch(merge_lbl);
        AddLabel(merge_lbl);
        SetBlockExitLabel(CurrentBlock(), merge_lbl);
    };

    emit_case(kFmt8, [&] { return StoreSubDword(inst, mem, address, 1, pack4x8()); });
    emit_case(kFmt16, [&] { return StoreSubDword(inst, mem, address, 2, pack2x16(0, 1)); });
    emit_case(kFmt8_8, [&] { return StoreSubDword(inst, mem, address, 2, pack4x8()); });
    emit_case(kFmt32, [&] { return StoreBufferDword(inst, mem, word_at(0), comp_u[0]); });
    emit_case(kFmt16_16, [&] { return StoreBufferDword(inst, mem, word_at(0), pack2x16(0, 1)); });
    emit_case(kFmt10_11_11, [&] {
        Sirit::Id w = F32ToUfloat(6, comp_f[0]);
        w = module_.OpBitFieldInsert(u32_t, w, F32ToUfloat(6, comp_f[1]), ConstU32(11), ConstU32(11));
        w = module_.OpBitFieldInsert(u32_t, w, F32ToUfloat(5, comp_f[2]), ConstU32(22), ConstU32(10));
        return StoreBufferDword(inst, mem, word_at(0), w);
    });
    emit_case(kFmt11_11_10, [&] {
        Sirit::Id w = F32ToUfloat(5, comp_f[0]);
        w = module_.OpBitFieldInsert(u32_t, w, F32ToUfloat(6, comp_f[1]), ConstU32(10), ConstU32(11));
        w = module_.OpBitFieldInsert(u32_t, w, F32ToUfloat(6, comp_f[2]), ConstU32(21), ConstU32(11));
        return StoreBufferDword(inst, mem, word_at(0), w);
    });
    emit_case(kFmt10_10_10_2, [&] {
        Sirit::Id w = pack_bits(0, 2);
        w = module_.OpBitFieldInsert(u32_t, w, pack_bits(1, 10), ConstU32(2), ConstU32(10));
        w = module_.OpBitFieldInsert(u32_t, w, pack_bits(2, 10), ConstU32(12), ConstU32(10));
        w = module_.OpBitFieldInsert(u32_t, w, pack_bits(3, 10), ConstU32(22), ConstU32(10));
        return StoreBufferDword(inst, mem, word_at(0), w);
    });
    emit_case(kFmt2_10_10_10, [&] {
        Sirit::Id w = pack_bits(0, 10);
        w = module_.OpBitFieldInsert(u32_t, w, pack_bits(1, 10), ConstU32(10), ConstU32(10));
        w = module_.OpBitFieldInsert(u32_t, w, pack_bits(2, 10), ConstU32(20), ConstU32(10));
        w = module_.OpBitFieldInsert(u32_t, w, pack_bits(3, 2), ConstU32(30), ConstU32(2));
        return StoreBufferDword(inst, mem, word_at(0), w);
    });
    emit_case(kFmt8_8_8_8, [&] { return StoreBufferDword(inst, mem, word_at(0), pack4x8()); });
    emit_case(kFmt32_32, [&] {
        return StoreBufferDword(inst, mem, word_at(0), comp_u[0]) &&
               StoreBufferDword(inst, mem, word_at(1), comp_u[1]);
    });
    emit_case(kFmt16_16_16_16, [&] {
        return StoreBufferDword(inst, mem, word_at(0), pack2x16(0, 1)) &&
               StoreBufferDword(inst, mem, word_at(1), pack2x16(2, 3));
    });
    emit_case(kFmt32_32_32, [&] {
        return StoreBufferDword(inst, mem, word_at(0), comp_u[0]) &&
               StoreBufferDword(inst, mem, word_at(1), comp_u[1]) &&
               StoreBufferDword(inst, mem, word_at(2), comp_u[2]);
    });
    emit_case(kFmt32_32_32_32, [&] {
        return StoreBufferDword(inst, mem, word_at(0), comp_u[0]) &&
               StoreBufferDword(inst, mem, word_at(1), comp_u[1]) &&
               StoreBufferDword(inst, mem, word_at(2), comp_u[2]) &&
               StoreBufferDword(inst, mem, word_at(3), comp_u[3]);
    });
    return ok;
}

} // namespace GcnV2::Spirv
