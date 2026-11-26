// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2, step 5: formatted buffer loads and stores (BUFFER_*_FORMAT_* and
// MTBUF). The lowering mirrors the old frontend's LowerBufferFormatToRaw: the format's element
// is read as dwords, its components unpacked and number-converted, the destination select
// applied, and the instruction's component count taken as the result words; stores do the
// reverse. The stored footprint is the whole format element, exactly as the old path writes it.
#include <array>
#include <string>
#include <vector>

#include "shader/v2/spirv/ps4_spirv_emitter.h"

#include "gcn/formats.h"

namespace GcnV2::Spirv {

namespace {

/// The fields of the packed formats: the bit offset and width of each component.
struct Layout {
    u32 components = 0;
    std::array<u32, 4> width{};
};

Layout LayoutOf(Gcn::DataFormat format) {
    switch (format) {
    case Gcn::DataFormat::Format8:
        return {.components = 1, .width = {8, 0, 0, 0}};
    case Gcn::DataFormat::Format8_8:
        return {.components = 2, .width = {8, 8, 0, 0}};
    case Gcn::DataFormat::Format8_8_8_8:
        return {.components = 4, .width = {8, 8, 8, 8}};
    case Gcn::DataFormat::Format16:
        return {.components = 1, .width = {16, 0, 0, 0}};
    case Gcn::DataFormat::Format16_16:
        return {.components = 2, .width = {16, 16, 0, 0}};
    case Gcn::DataFormat::Format16_16_16_16:
        return {.components = 4, .width = {16, 16, 16, 16}};
    case Gcn::DataFormat::Format10_11_11:
        return {.components = 3, .width = {11, 11, 10, 0}};
    case Gcn::DataFormat::Format2_10_10_10:
        return {.components = 4, .width = {10, 10, 10, 2}};
    case Gcn::DataFormat::Format32:
        return {.components = 1, .width = {32, 0, 0, 0}};
    case Gcn::DataFormat::Format32_32:
        return {.components = 2, .width = {32, 32, 0, 0}};
    case Gcn::DataFormat::Format32_32_32:
        return {.components = 3, .width = {32, 32, 32, 0}};
    case Gcn::DataFormat::Format32_32_32_32:
        return {.components = 4, .width = {32, 32, 32, 32}};
    default:
        return {};
    }
}

u32 FieldOffset(const Layout& layout, u32 component) {
    u32 offset = 0;
    for (u32 i = 0; i < component; ++i) {
        offset += layout.width[i];
    }
    return offset;
}

bool IsFloat16(Gcn::NumberFormat format) {
    return format == Gcn::NumberFormat::Float;
}

bool IsUnorm(Gcn::NumberFormat format) {
    return format == Gcn::NumberFormat::Unorm;
}

bool IsSnorm(Gcn::NumberFormat format) {
    return format == Gcn::NumberFormat::Snorm;
}

bool IsUint(Gcn::NumberFormat format) {
    return format == Gcn::NumberFormat::Uint;
}

bool IsSint(Gcn::NumberFormat format) {
    return format == Gcn::NumberFormat::Sint;
}

} // namespace

bool Ps4SpirvContext::FormatOfMem(const Ir::Inst& inst, const Ir::MemInfo& mem,
                          Plan::BufferFormat& format, std::string& detail) {
    if ((mem.flags & Ir::MemTyped) != 0) {
        format = Plan::FormatOfInstruction(mem.dfmt, mem.nfmt);
        if (!format.valid) {
            detail = "typed buffer without a dfmt";
            return false;
        }
        return true;
    }
    if ((mem.flags & Ir::MemFormatted) == 0) {
        detail = "not a formatted buffer";
        return false;
    }
    const u32 slot =
        inst.imm < plan_.node_slots.size() ? plan_.node_slots[inst.imm] : Plan::NoSlot;
    if (slot == Plan::NoSlot || slot >= plan_.resources.size()) {
        detail = "formatted buffer with a dynamic V#";
        return false;
    }
    format = plan_.resources[slot].format;
    if (!format.valid) {
        // The V# is draw state: without the draw's sharp there is no format to compile for.
        detail = "formatted buffer without a V# format";
        return false;
    }
    return true;
}

bool Ps4SpirvContext::EmitReadyFormattedLoad(const Ir::Inst& inst, const Ir::MemInfo& mem) {
    // BB_V2_READY_FORMATTED: the V# the draw binds carries the format, so the module decodes
    // dfmt/nfmt and DST_SEL at run time and the lowering needs no translation-time format.
    if (mem.kind != Ir::MemKind::BufferLoad || (mem.flags & Ir::MemTyped) != 0 ||
        (mem.flags & Ir::MemTfe) != 0) {
        return Fail("ready_typed", "formatted load outside the Ready subset");
    }
    if (mem.words > 4) {
        return Fail("ready_typed", "formatted load with " + std::to_string(mem.words) + " words");
    }
    const Sirit::Id decoded = ReadyFormattedLoad(inst, mem);
    if (decoded.value == 0) {
        return false;
    }
    const std::vector<u32> results = MemResults(inst.imm);
    for (u32 word = 0; word < mem.words && word < 4; ++word) {
        if (word < results.size() && results[word] != Ir::NoValue) {
            SetValue(results[word], module_.OpCompositeExtract(T(Basic::U32), decoded, word),
                     T(Basic::U32));
        }
    }
    return true;
}

bool Ps4SpirvContext::EmitFormattedBufferLoad(const Ir::Inst& inst, const Ir::MemInfo& mem,
                                      const Plan::BufferFormat& format) {
    if (format.data_format == Gcn::DataFormat::FormatInvalid) {
        // The old frontend's null-sharp branch: a typed read of the zero format gives zeros and
        // touches no memory, so the V# need not be bound. The result words are raw dwords.
        const std::vector<u32> results = MemResults(inst.imm);
        for (u32 word = 0; word < mem.words && word < 4; ++word) {
            if (word < results.size() && results[word] != Ir::NoValue) {
                SetValue(results[word], ConstU32(0), T(Basic::U32));
            }
        }
        return true;
    }
    const Layout layout = LayoutOf(format.data_format);
    if (layout.components == 0) {
        return Fail("buffer_form", "unsupported data format");
    }
    if (ready_ != nullptr) {
        // BB_V2_READY_TYPED: the module reads the element through the guest page table and
        // decodes the instruction's dfmt/nfmt at run time (spirv_ready_typed.cpp), so one
        // module serves every draw of the program. A BUFFER_*_FORMAT_* load would need the V#'s
        // draw-state format; the Ready gate keeps refusing it.
        if ((mem.flags & Ir::MemTyped) == 0) {
            return Fail("ready_typed", "formatted buffer load without an instruction format");
        }
        if (mem.words > 4) {
            return Fail("ready_typed", "typed load with " + std::to_string(mem.words) + " words");
        }
        const u32 last = layout.components - 1;
        const u32 element_bytes = (FieldOffset(layout, last) + layout.width[last] + 7) / 8;
        const Sirit::Id decoded = ReadyTypedLoad(inst, mem, format, element_bytes);
        if (decoded.value == 0) {
            return false;
        }
        const std::vector<u32> results = MemResults(inst.imm);
        for (u32 word = 0; word < mem.words && word < 4; ++word) {
            if (word < results.size() && results[word] != Ir::NoValue) {
                SetValue(results[word],
                         module_.OpCompositeExtract(T(Basic::U32), decoded, word),
                         T(Basic::U32));
            }
        }
        return true;
    }
    const Sirit::Id address = BufferAddress(inst, mem);
    const auto word_at = [&](u32 word) {
        return word == 0 ? address : AddU32(address, ConstU32(word * 4));
    };
    const auto field = [&](Sirit::Id word, u32 component, bool sign) {
        return module_.OpBitFieldUExtract(
            T(Basic::U32), word, ConstU32(FieldOffset(layout, component)),
            ConstU32(layout.width[component]));
    };
    const auto signed_field = [&](Sirit::Id word, u32 component) {
        return module_.OpBitFieldSExtract(
            T(Basic::U32), word, ConstU32(FieldOffset(layout, component)),
            ConstU32(layout.width[component]));
    };
    const auto unpack4x8 = [&](Sirit::Id word) {
        return module_.OpUnpackUnorm4x8(Vec(T(Basic::F32), 4), word);
    };
    const auto unpack4x8_snorm = [&](Sirit::Id word) {
        return module_.OpUnpackSnorm4x8(Vec(T(Basic::F32), 4), word);
    };
    const auto unpack2x16 = [&](Sirit::Id word) {
        return module_.OpUnpackUnorm2x16(Vec(T(Basic::F32), 2), word);
    };
    const auto unpack2x16_snorm = [&](Sirit::Id word) {
        return module_.OpUnpackSnorm2x16(Vec(T(Basic::F32), 2), word);
    };
    const auto unpack2x16_half = [&](Sirit::Id word) {
        return module_.OpUnpackHalf2x16(Vec(T(Basic::F32), 2), word);
    };
    const auto extract_f32 = [&](Sirit::Id vector, u32 index) {
        return NoteType(module_.OpCompositeExtract(T(Basic::F32), vector, index), T(Basic::F32));
    };
    const auto int_bits = [&](Sirit::Id bits) { return AsF32(bits); };

    std::array<Sirit::Id, 4> raw{ConstF32(0.0f), ConstF32(0.0f), ConstF32(0.0f),
                                 ConstF32(0.0f)};
    const auto num = format.num_format;
    switch (format.data_format) {
    case Gcn::DataFormat::Format8: {
        const Sirit::Id word = LoadSubDword(inst, mem, address, 1);
        if (IsUint(num) || IsSint(num)) {
            raw[0] = int_bits(IsSint(num) ? signed_field(word, 0) : field(word, 0, false));
        } else {
            raw[0] = extract_f32(IsSnorm(num) ? unpack4x8_snorm(word) : unpack4x8(word), 0);
        }
        break;
    }
    case Gcn::DataFormat::Format8_8: {
        const Sirit::Id word = LoadSubDword(inst, mem, address, 2);
        if (IsUint(num) || IsSint(num)) {
            raw[0] = int_bits(IsSint(num) ? signed_field(word, 0) : field(word, 0, false));
            raw[1] = int_bits(IsSint(num) ? signed_field(word, 1) : field(word, 1, false));
        } else {
            const Sirit::Id vec = IsSnorm(num) ? unpack4x8_snorm(word) : unpack4x8(word);
            raw[0] = extract_f32(vec, 0);
            raw[1] = extract_f32(vec, 1);
        }
        break;
    }
    case Gcn::DataFormat::Format8_8_8_8: {
        const Sirit::Id word = LoadSubDword(inst, mem, address, 4);
        if (IsUint(num) || IsSint(num)) {
            for (u32 i = 0; i < 4; ++i) {
                raw[i] = int_bits(IsSint(num) ? signed_field(word, i) : field(word, i, false));
            }
        } else {
            const Sirit::Id vec = IsSnorm(num) ? unpack4x8_snorm(word) : unpack4x8(word);
            for (u32 i = 0; i < 4; ++i) {
                raw[i] = extract_f32(vec, i);
            }
        }
        break;
    }
    case Gcn::DataFormat::Format16: {
        const Sirit::Id word = LoadSubDword(inst, mem, address, 2);
        if (IsUint(num) || IsSint(num)) {
            raw[0] = int_bits(IsSint(num) ? signed_field(word, 0) : field(word, 0, false));
        } else {
            const Sirit::Id vec = IsFloat16(num) ? unpack2x16_half(word)
                                                 : (IsSnorm(num) ? unpack2x16_snorm(word)
                                                                 : unpack2x16(word));
            raw[0] = extract_f32(vec, 0);
        }
        break;
    }
    case Gcn::DataFormat::Format16_16: {
        const Sirit::Id word = LoadSubDword(inst, mem, address, 4);
        if (IsUint(num) || IsSint(num)) {
            raw[0] = int_bits(IsSint(num) ? signed_field(word, 0) : field(word, 0, false));
            raw[1] = int_bits(IsSint(num) ? signed_field(word, 1) : field(word, 1, false));
        } else {
            const Sirit::Id vec = IsFloat16(num) ? unpack2x16_half(word)
                                                 : (IsSnorm(num) ? unpack2x16_snorm(word)
                                                                 : unpack2x16(word));
            raw[0] = extract_f32(vec, 0);
            raw[1] = extract_f32(vec, 1);
        }
        break;
    }
    case Gcn::DataFormat::Format16_16_16_16: {
        const Sirit::Id low = LoadWord(inst, mem, word_at(0));
        const Sirit::Id high = LoadWord(inst, mem, word_at(1));
        for (u32 half = 0; half < 2; ++half) {
            const Sirit::Id word = half == 0 ? low : high;
            if (IsUint(num) || IsSint(num)) {
                for (u32 i = 0; i < 2; ++i) {
                    raw[half * 2 + i] =
                        int_bits(IsSint(num) ? signed_field(word, i) : field(word, i, false));
                }
            } else {
                const Sirit::Id vec = IsFloat16(num)
                                          ? unpack2x16_half(word)
                                          : (IsSnorm(num) ? unpack2x16_snorm(word)
                                                          : unpack2x16(word));
                raw[half * 2] = extract_f32(vec, 0);
                raw[half * 2 + 1] = extract_f32(vec, 1);
            }
        }
        break;
    }
    case Gcn::DataFormat::Format10_11_11: {
        const Sirit::Id word = LoadWord(inst, mem, word_at(0));
        raw[0] = UfloatToF32(6, field(word, 0, false));
        raw[1] = UfloatToF32(6, field(word, 1, false));
        raw[2] = UfloatToF32(5, field(word, 2, false));
        break;
    }
    case Gcn::DataFormat::Format2_10_10_10: {
        const Sirit::Id word = LoadWord(inst, mem, word_at(0));
        static constexpr std::array<f32, 4> kUnormScale{1023.0f, 1023.0f, 1023.0f, 3.0f};
        static constexpr std::array<f32, 4> kSnormScale{511.0f, 511.0f, 511.0f, 1.0f};
        for (u32 i = 0; i < 4; ++i) {
            if (IsUint(num) || IsSint(num)) {
                raw[i] = int_bits(IsSint(num) ? signed_field(word, i) : field(word, i, false));
            } else if (IsUnorm(num)) {
                const Sirit::Id as_float =
                    module_.OpConvertUToF(T(Basic::F32), field(word, i, false));
                raw[i] = NoteType(
                    module_.OpFDiv(T(Basic::F32), as_float, ConstF32(kUnormScale[i])),
                    T(Basic::F32));
            } else {
                const Sirit::Id as_float =
                    module_.OpConvertSToF(T(Basic::F32), signed_field(word, i));
                raw[i] = NoteType(
                    module_.OpFDiv(T(Basic::F32), as_float, ConstF32(kSnormScale[i])),
                    T(Basic::F32));
            }
        }
        break;
    }
    case Gcn::DataFormat::Format32:
    case Gcn::DataFormat::Format32_32:
    case Gcn::DataFormat::Format32_32_32:
    case Gcn::DataFormat::Format32_32_32_32: {
        for (u32 i = 0; i < layout.components; ++i) {
            raw[i] = AsF32(LoadWord(inst, mem, word_at(i)));
        }
        break;
    }
    default:
        return Fail("buffer_form", "unsupported data format");
    }

    // The old path pads missing components with zero and applies the conversion to the format's
    // own components only, then the destination select.
    std::array<Sirit::Id, 4> converted{ConstU32(0), ConstU32(0), ConstU32(0), ConstU32(0)};
    for (u32 i = 0; i < layout.components; ++i) {
        converted[i] = ReadComponentConversion(raw[i], format.num_conversion);
    }
    std::array<Sirit::Id, 4> out{};
    for (u32 i = 0; i < 4; ++i) {
        const u32 select = u32(format.swizzle.array[i]);
        if (select >= u32(Gcn::CompSwizzle::Red)) {
            out[i] = converted[select - u32(Gcn::CompSwizzle::Red)];
        } else if (select == u32(Gcn::CompSwizzle::One)) {
            out[i] = ConstF32(1.0f);
        } else {
            out[i] = ConstU32(0);
        }
    }
    const std::vector<u32> results = MemResults(inst.imm);
    for (u32 word = 0; word < mem.words && word < 4; ++word) {
        if (word < results.size() && results[word] != Ir::NoValue) {
            // The IR result words are raw dwords; the lowered component may be a float, so
            // its bit pattern is what lands in the VGPR.
            SetValue(results[word], AsU32(out[word]), T(Basic::U32));
        }
    }
    return true;
}

bool Ps4SpirvContext::EmitFormattedBufferStore(const Ir::Inst& inst, const Ir::MemInfo& mem,
                                       const Plan::BufferFormat& format) {
    if (format.data_format == Gcn::DataFormat::FormatInvalid) {
        // A store through the zero format writes nothing (the old frontend invalidated it).
        return true;
    }
    const Layout layout = LayoutOf(format.data_format);
    if (layout.components == 0) {
        return Fail("buffer_form", "unsupported data format");
    }
    const Sirit::Id address = BufferAddress(inst, mem);
    const auto word_at = [&](u32 word) {
        return word == 0 ? address : AddU32(address, ConstU32(word * 4));
    };

    // The instruction's data words, padded with zero as the old path's vec4 is.
    std::array<Sirit::Id, 4> data{ConstF32(0.0f), ConstF32(0.0f), ConstF32(0.0f),
                                  ConstF32(0.0f)};
    const auto args = program_.Args(inst);
    for (u32 i = 0; i < 4 && i < mem.data_words; ++i) {
        data[i] = AsF32(Value(args[mem.data_arg + i]));
    }
    // Undo the destination select, then convert and pack the format's own components.
    const Gcn::CompMapping inverse = format.swizzle.Inverse();
    std::array<Sirit::Id, 4> components{ConstF32(0.0f), ConstF32(0.0f), ConstF32(0.0f),
                                        ConstF32(0.0f)};
    for (u32 i = 0; i < 4; ++i) {
        const u32 select = u32(inverse.array[i]);
        if (select >= u32(Gcn::CompSwizzle::Red)) {
            components[i] = data[select - u32(Gcn::CompSwizzle::Red)];
        } else if (select == u32(Gcn::CompSwizzle::One)) {
            components[i] = ConstF32(1.0f);
        } else {
            components[i] = ConstF32(0.0f);
        }
    }
    for (u32 i = 0; i < layout.components; ++i) {
        components[i] = WriteComponentConversion(components[i], format.num_conversion);
    }

    const auto insert_field = [&](Sirit::Id word, u32 component) {
        return module_.OpBitFieldInsert(
            T(Basic::U32), word, AsU32(components[component]),
            ConstU32(FieldOffset(layout, component)), ConstU32(layout.width[component]));
    };
    const auto pack4x8 = [&]() -> Sirit::Id {
        if (IsUint(format.num_format) || IsSint(format.num_format)) {
            Sirit::Id word = AsU32(components[0]);
            for (u32 i = 1; i < 4; ++i) {
                word = insert_field(word, i);
            }
            return word;
        }
        const std::vector<Sirit::Id> values{components[0], components[1], components[2],
                                            components[3]};
        const Sirit::Id vector =
            module_.OpCompositeConstruct(Vec(T(Basic::F32), 4), values);
        return IsSnorm(format.num_format)
                   ? module_.OpPackSnorm4x8(T(Basic::U32), vector)
                   : module_.OpPackUnorm4x8(T(Basic::U32), vector);
    };
    const auto pack2x16 = [&](Sirit::Id low, Sirit::Id high) -> Sirit::Id {
        if (IsUint(format.num_format) || IsSint(format.num_format)) {
            return module_.OpBitFieldInsert(T(Basic::U32), AsU32(low), AsU32(high),
                                            ConstU32(16), ConstU32(16));
        }
        const std::vector<Sirit::Id> values{low, high};
        const Sirit::Id vector =
            module_.OpCompositeConstruct(Vec(T(Basic::F32), 2), values);
        if (IsFloat16(format.num_format)) {
            return module_.OpPackHalf2x16(T(Basic::U32), vector);
        }
        return IsSnorm(format.num_format) ? module_.OpPackSnorm2x16(T(Basic::U32), vector)
                                          : module_.OpPackUnorm2x16(T(Basic::U32), vector);
    };

    switch (format.data_format) {
    case Gcn::DataFormat::Format8:
        return StoreSubDword(inst, mem, address, 1, pack4x8());
    case Gcn::DataFormat::Format8_8:
        return StoreSubDword(inst, mem, address, 2, pack4x8());
    case Gcn::DataFormat::Format8_8_8_8:
        return StoreBufferDword(inst, mem, address, pack4x8());
    case Gcn::DataFormat::Format16:
        return StoreSubDword(inst, mem, address, 2, pack2x16(components[0], components[1]));
    case Gcn::DataFormat::Format16_16:
        return StoreBufferDword(inst, mem, address, pack2x16(components[0], components[1]));
    case Gcn::DataFormat::Format16_16_16_16:
        return StoreBufferDword(inst, mem, word_at(0), pack2x16(components[0], components[1])) &&
               StoreBufferDword(inst, mem, word_at(1), pack2x16(components[2], components[3]));
    case Gcn::DataFormat::Format10_11_11: {
        Sirit::Id word = F32ToUfloat(6, components[0]);
        word = module_.OpBitFieldInsert(T(Basic::U32), word,
                                        F32ToUfloat(6, components[1]), ConstU32(11),
                                        ConstU32(11));
        word = module_.OpBitFieldInsert(T(Basic::U32), word,
                                        F32ToUfloat(5, components[2]), ConstU32(22),
                                        ConstU32(10));
        return StoreBufferDword(inst, mem, address, word);
    }
    case Gcn::DataFormat::Format2_10_10_10: {
        static constexpr std::array<f32, 4> kUnormScale{1023.0f, 1023.0f, 1023.0f, 3.0f};
        static constexpr std::array<f32, 4> kSnormScale{511.0f, 511.0f, 511.0f, 1.0f};
        Sirit::Id word = ConstU32(0);
        for (u32 i = 0; i < 4; ++i) {
            Sirit::Id packed{};
            if (IsUint(format.num_format) || IsSint(format.num_format)) {
                packed = AsU32(components[i]);
            } else if (IsUnorm(format.num_format)) {
                const Sirit::Id clamped = module_.OpFClamp(T(Basic::F32), components[i],
                                                           ConstF32(0.0f), ConstF32(1.0f));
                const Sirit::Id scaled =
                    module_.OpFMul(T(Basic::F32), clamped, ConstF32(kUnormScale[i]));
                packed = module_.OpConvertFToU(T(Basic::U32),
                                               module_.OpRoundEven(T(Basic::F32), scaled));
            } else {
                const Sirit::Id clamped = module_.OpFClamp(T(Basic::F32), components[i],
                                                           ConstF32(-1.0f), ConstF32(1.0f));
                const Sirit::Id scaled =
                    module_.OpFMul(T(Basic::F32), clamped, ConstF32(kSnormScale[i]));
                packed = module_.OpConvertFToS(T(Basic::U32),
                                               module_.OpRoundEven(T(Basic::F32), scaled));
            }
            word = module_.OpBitFieldInsert(T(Basic::U32), word, packed,
                                            ConstU32(FieldOffset(layout, i)),
                                            ConstU32(layout.width[i]));
        }
        return StoreBufferDword(inst, mem, address, word);
    }
    case Gcn::DataFormat::Format32:
    case Gcn::DataFormat::Format32_32:
    case Gcn::DataFormat::Format32_32_32:
    case Gcn::DataFormat::Format32_32_32_32:
        for (u32 i = 0; i < layout.components; ++i) {
            if (!StoreBufferDword(inst, mem, word_at(i), AsU32(components[i]))) {
                return false;
            }
        }
        return true;
    default:
        return Fail("buffer_form", "unsupported data format");
    }
    return true;
}

} // namespace GcnV2::Spirv
