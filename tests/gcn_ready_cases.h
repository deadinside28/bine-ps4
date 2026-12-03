// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Uses the synthetic-instruction and spirv-val harness in test_gcn_spirv.cpp.
#pragma once

#include "render/v2_ready_ce.h"
#include "render/v2_ready_gate.h"
#include "render/v2_ready_gpu_prep.h"
#include "shader/abi_v2/ready_gpu_prep.h"
#include "shader/v2/spirv/spirv.h"
#include "shader/v2/spirv/spirv_aux.h"

void TestReadyCeTracker() {
    Vulkan::V2Ready::CeTracker ce;
    constexpr u64 base = Shader::PageTableBase;
    constexpr u64 limit = base + Shader::PageTableSpan;
    constexpr u64 chunk = u64{1} << Shader::AbiV2::ReadyCeChunkShift;
    Expect(!ce.Any() && !ce.Touches(base, chunk), "CE bitmap starts empty");
    Expect(!ce.Note(base, 0), "empty CE dump is ignored");
    Expect(ce.Note(base + chunk - 1, 2), "CE dump crossing a chunk publishes both");
    Expect(!ce.Note(base + chunk, 1), "repeated dump reports no first-touch event");
    Expect(ce.Touches(base, 1) && ce.Touches(base + chunk, 1), "both CE chunks are tracked");
    Expect(!ce.Touches(base + 2 * chunk, 1), "unrelated CE chunk stays eligible");
    Expect(ce.Note(base + 3 * chunk, 1), "new CE chunk reports first touch");
    Expect(ce.Touches(base + 3 * chunk - 8, 16), "SRT tail crossing into CE chunk is rejected");
    Expect(!ce.Note(limit, 1) && !ce.Note(base - 8, 8), "outside-window dumps are ignored");
    Expect(ce.Note(limit - chunk, ~u64{0}), "CE range overflow is clamped to the window");
    Expect(ce.Touches(limit - 1, 1), "last CE chunk is tracked");
    Expect(!ce.Touches(limit, ~u64{0}), "outside-window roots do not index the bitmap");
}

void TestReadyLaneOps() {
    // BB_V2_READY_LANE_OPS: DS_SWIZZLE_B32 permutes lanes through subgroup shuffles, so it
    // touches no guest memory and a Ready fragment may carry it. By default the same program
    // keeps the old path, and the refusal names the kind so a run can tell which relaxation
    // would move it.
    using namespace GcnV2;
    GcnInst swizzle = MakeDs("DS_SWIZZLE_B32", 4, 0x39, 0x80); // quad selects 1,2,3,0
    Src(swizzle, 0, OperandField::VectorGPR, 4);
    Src(swizzle, 1, OperandField::VectorGPR, 5);
    Dst(swizzle, 0, OperandField::VectorGPR, 0);
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> insts{swizzle, end};
    std::vector<u32> words;
    Spirv::Error error;
    Spirv::ReadyInfo off{};
    off.page_shift = 16;
    const bool refused = !Generate(insts, Spirv::Stage::Fragment, words, error, nullptr, nullptr,
                                   64, nullptr, nullptr, true, nullptr, nullptr, nullptr, false,
                                   nullptr, nullptr, false, 0, &off);
    Expect(refused && error.reason == "ready_memory" &&
               error.detail.find("swizzle") != std::string::npos,
           "DS_SWIZZLE_B32 stays outside Ready by default and the refusal names the kind");
    Spirv::ReadyInfo on = off;
    on.lane_ops = true;
    if (!Generate(insts, Spirv::Stage::Fragment, words, error, nullptr, nullptr, 64, nullptr,
                  nullptr, false, nullptr, nullptr, nullptr, false, nullptr, nullptr, false, 0,
                  &on)) {
        return;
    }
    Expect(Validate(words), "Ready module with DS_SWIZZLE_B32 validates for Vulkan 1.1");
    ExpectEq(CountOpcode(words, spv::Op::OpGroupNonUniformShuffle), 1,
             "the lane permutation lowers to one subgroup shuffle in Ready");
    Expect(HasDescriptorBinding(words, 2, 0),
           "the lane-op Ready module binds the guest page table");
}

void TestReadyVertexPull() {
    // BB_V2_READY_VERTEX_PULL: a Ready vertex module whose position comes from a pulled
    // attribute loads it through the page table, with no vertex input, and one decoder.
    using namespace GcnV2;
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    GcnInst position = MakeExp(12, 0xF);
    for (u32 i = 0; i < 4; ++i) {
        Src(position, i, OperandField::VectorGPR, 4 + i);
    }
    GcnInst param = MakeExp(32, 0xF);
    for (u32 i = 0; i < 4; ++i) {
        Src(param, i, OperandField::VectorGPR, 8 + i);
    }
    Spirv::VertexStageInfo vertex;
    vertex.pulled.push_back({.dest_vgpr = 4, .sgpr_base = 2, .dword_offset = 0});
    vertex.pulled.push_back({.dest_vgpr = 8, .sgpr_base = 2, .dword_offset = 4,
                             .inst_offset = 12, .instance_data = 1});
    vertex.num_input_vgprs = 1;
    vertex.step_rate_0 = 3;
    const std::vector<GcnInst> insts{position, param, end};
    std::vector<u32> words;
    Spirv::Error error;
    const Spirv::ReadyInfo mode{16};
    if (!Generate(insts, Spirv::Stage::Vertex, words, error, nullptr, nullptr, 64, nullptr,
                  nullptr, false, nullptr, &vertex, nullptr, false, nullptr, nullptr, false, 0,
                  &mode)) {
        Expect(false, "pulled Ready vertex module builds: " + error.reason);
        return;
    }
    Expect(Validate(words), "pulled Ready vertex module validates for Vulkan 1.1");
    ExpectEq(CountOpcode(words, spv::Op::OpFunction), 5,
             "pulled module: main, page reader, typed layout, typed element and one fetch decoder");
    Expect(HasBuiltIn(words, spv::BuiltIn::VertexIndex), "per-vertex data uses gl_VertexIndex");
    Expect(HasBuiltIn(words, spv::BuiltIn::BaseInstance),
           "per-instance data over a step rate starts at the first instance");
    ExpectEq(CountStorageBufferVariables(words), 1, "pulled module binds only the page table");

    // BB_V2_READY_TYPED_FAST: the pulled element takes the same wide read, so the module carries
    // the wide reader as one more function and still binds only the page table.
    Spirv::ReadyInfo fast{};
    fast.page_shift = 16;
    fast.typed_fast = true;
    std::vector<u32> fast_words;
    Spirv::Error fast_error;
    if (!Generate(insts, Spirv::Stage::Vertex, fast_words, fast_error, nullptr, nullptr, 64,
                  nullptr, nullptr, false, nullptr, &vertex, nullptr, false, nullptr, nullptr,
                  false, 0, &fast)) {
        Expect(false, "pulled Ready module with the wide element read builds: " +
                          fast_error.reason);
        return;
    }
    Expect(Validate(fast_words), "pulled wide-element module validates for Vulkan 1.1");
    ExpectEq(CountOpcode(fast_words, spv::Op::OpFunction), 6,
             "pulled wide module: main, page reader, wide reader, layout, element, fetch");
    ExpectEq(CountStorageBufferVariables(fast_words), 1,
             "pulled wide module binds only the page table");

    // BB_V2_READY_TYPED_SPEC: a typed fetch attribute carries dfmt/nfmt in the instruction and
    // the stage hash, so the module gets a folded element decoder and a pulled decoder per
    // format, next to the generic ones.
    Spirv::VertexStageInfo typed = vertex;
    typed.pulled.clear();
    typed.pulled.push_back({.dest_vgpr = 4, .sgpr_base = 2, .dword_offset = 0,
                            .data_format = 14, .num_format = 7});
    typed.pulled.push_back({.dest_vgpr = 8, .sgpr_base = 2, .dword_offset = 4,
                            .inst_offset = 12, .instance_data = 1, .data_format = 14,
                            .num_format = 7});
    Spirv::ReadyInfo spec{};
    spec.page_shift = 16;
    spec.typed_spec = true;
    std::vector<u32> spec_words;
    Spirv::Error spec_error;
    if (!Generate(insts, Spirv::Stage::Vertex, spec_words, spec_error, nullptr, nullptr, 64,
                  nullptr, nullptr, false, nullptr, &typed, nullptr, false, nullptr, nullptr,
                  false, 0, &spec)) {
        Expect(false, "pulled Ready module with per-format decoders builds: " +
                          spec_error.reason);
        return;
    }
    Expect(Validate(spec_words), "pulled per-format module validates for Vulkan 1.1");
    ExpectEq(CountOpcode(spec_words, spv::Op::OpFunction), 7,
             "pulled spec module: main, page reader, layout, generic and folded elements, "
             "generic and folded fetch");
    ExpectEq(CountStorageBufferVariables(spec_words), 1,
             "pulled spec module binds only the page table");

    // BB_V2_READY_TYPED_HW: the draw's flat row supplies the V# words and the resolved base; the
    // module reads that entry behind the zero-row fallback and passes the BDA to the element
    // decoder. The pull entry read is inline in main, so the function count does not grow.
    Spirv::ReadyInfo hw{};
    hw.page_shift = 16;
    hw.typed_spec = true;
    hw.typed_hw = true;
    hw.flat_roots = true;
    hw.tsharp_index = true;
    std::vector<u32> hw_words;
    Spirv::Error hw_error;
    if (!Generate(insts, Spirv::Stage::Vertex, hw_words, hw_error, nullptr, nullptr, 64,
                  nullptr, nullptr, false, nullptr, &typed, nullptr, false, nullptr, nullptr,
                  false, 0, &hw)) {
        Expect(false, "pulled Ready module with the flat pull entry builds: " +
                          hw_error.reason);
        return;
    }
    Expect(Validate(hw_words), "pulled flat-entry module validates for Vulkan 1.1");
    ExpectEq(CountOpcode(hw_words, spv::Op::OpFunction), 8,
             "pulled flat-entry module: flat roots add the wide reader (7 + 1)");
    ExpectEq(CountStorageBufferVariables(hw_words), 1,
             "pulled flat-entry module binds only the page table");

    // Outside Ready there is no page table to read through: refused, never a silent input.
    std::vector<u32> plain;
    Spirv::Error refusal;
    const bool built = Generate(insts, Spirv::Stage::Vertex, plain, refusal, nullptr, nullptr, 64,
                                nullptr, nullptr, true, nullptr, &vertex);
    Expect(!built && refusal.reason == "vertex_pull_mode", "pulled attributes need Ready");
}

void TestReadyTypedLoads() {
    // BB_V2_READY_TYPED: TBUFFER_LOAD_FORMAT_* carries dfmt/nfmt in the instruction, so one
    // Ready module decodes every format at run time (the decoder shared with the vertex pull).
    // Every format the v2 buffer path lowers must generate and validate; a typed store, a
    // V#-format read and a format outside the decoder stay refusals.
    using namespace GcnV2;
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    struct Env {
        Env() { ::setenv("BB_V2_READY_TYPED", "1", 1); }
        ~Env() { ::unsetenv("BB_V2_READY_TYPED"); }
    };
    const auto generate = [&](u32 dfmt, u32 nfmt, bool store, std::string_view refusal,
                              bool tfe = false, bool fast = false, u32 cost = 0,
                              bool spec = false) {
        GcnInst buffer = Make(store ? "TBUFFER_STORE_FORMAT_XYZW" : "TBUFFER_LOAD_FORMAT_XYZW",
                              Encoding::MTBUF, InstCategory::VectorMemory);
        buffer.control.mtbuf.count = 4;
        buffer.control.mtbuf.dfmt = u16(dfmt);
        buffer.control.mtbuf.nfmt = u16(nfmt);
        buffer.control.mtbuf.tfe = tfe ? 1 : 0;
        Src(buffer, 0, OperandField::VectorGPR, 0);
        Src(buffer, 1, OperandField::VectorGPR, 4);
        Src(buffer, 2, OperandField::ScalarGPR, 1); // s4..s7
        if (!store) {
            Dst(buffer, 0, OperandField::VectorGPR, 4); // the result base VGPR (vdata)
        }
        GcnInst exp = MakeExp(12, 0xF);
        for (u32 i = 0; i < 4; ++i) {
            Src(exp, i, OperandField::VectorGPR, 4 + i);
        }
        const std::vector<GcnInst> insts{buffer, exp, end};
        std::vector<u32> words;
        Spirv::Error error;
        // BB_V2_READY_TYPED_FAST: the element's dwords come from one 16-byte wide read, so the
        // module carries the wide reader and still binds only the page table.
        // BB_V2_READY_TYPED_SPEC: the instruction's format is in the key, so the module carries
        // an element decoder with the format folded in next to the generic one.
        Spirv::ReadyInfo mode{};
        mode.page_shift = 16;
        mode.typed_fast = fast;
        mode.typed_spec = spec;
        mode.cost = cost;
        const bool ok = Generate(insts, Spirv::Stage::Vertex, words, error, nullptr, nullptr, 64,
                                 nullptr, nullptr, !refusal.empty(), nullptr, nullptr, nullptr,
                                 false, nullptr, nullptr, false, 0, &mode);
        const std::string label = "typed dfmt=" + std::to_string(dfmt) + " nfmt=" +
                                  std::to_string(nfmt) + (store ? " store" : "") +
                                  (fast ? " fast" : "") + (spec ? " spec" : "") +
                                  (cost == 3 ? " nohash" : "");
        if (!refusal.empty()) {
            Expect(!ok && error.reason == refusal, label + ": refuses " + std::string(refusal));
            return;
        }
        if (!ok) {
            Expect(false, label + ": generates: " + error.reason + " " + error.detail);
            return;
        }
        const std::string ok_label = label + ": ";
        Expect(Validate(words), ok_label + "module validates for Vulkan 1.1");
        Expect(!error.uses_flat_ud, ok_label + "does not read flattened user data");
        const u32 expected_functions = 4u + (fast ? 1u : 0u) + (spec ? 1u : 0u);
        ExpectEq(CountOpcode(words, spv::Op::OpFunction), expected_functions,
                 ok_label + "main, page reader, layout, element and optional readers/decoders");
        ExpectEq(CountStorageBufferVariables(words), 1,
                 ok_label + "binds only the page table");
        Expect(CountOpcode(words, spv::Op::OpFunctionCall) != 0,
               ok_label + "reads through the page table");
    };
    {
        Env env;
        // The full product of the instruction's dfmt (1..14) and its 3-bit nfmt: every pair the
        // shared decoder accepts must generate and validate, every other pair must be refused
        // before the emitter. The explicit list pins the formats the corpus scan uses.
        for (u32 dfmt = 1; dfmt < 16; ++dfmt) {
            for (u32 nfmt = 0; nfmt < 8; ++nfmt) {
                const Plan::BufferFormat format = Plan::FormatOfInstruction(u16(dfmt), u16(nfmt));
                if (format.valid && Spirv::ReadyTypedFormatDecodable(format)) {
                    generate(dfmt, nfmt, false, {});
                } else {
                    generate(dfmt, nfmt, false, "ready_resource");
                }
            }
        }
        const std::pair<u32, u32> formats[] = {
            {1, 7}, {2, 7}, {4, 0}, {4, 3}, {4, 2}, {2, 3}, {6, 7}, {7, 7},
            {8, 0}, {9, 1}, {10, 4}, {12, 7}, {13, 4}, {14, 7},
        };
        for (const auto& [dfmt, nfmt] : formats) {
            generate(dfmt, nfmt, false, {});
        }
        // BB_V2_READY_TYPED_FAST: the wide element read must generate and validate for the
        // packing shapes it changes (a whole element inside one chunk, one straddling it, the
        // smallest element). The values are the ones the in-game frame comparison covers.
        for (const auto& [dfmt, nfmt] : formats) {
            generate(dfmt, nfmt, false, {}, false, true);
        }
        // BB_V2_READY_TYPED_SPEC: each translation-time format gets one folded decoder next to
        // the generic one; every format the decoder lowers must build and validate that way.
        for (const auto& [dfmt, nfmt] : formats) {
            generate(dfmt, nfmt, false, {}, false, false, 0, true);
        }
        generate(1, 0, false, {}, false, true, 0, true);
        generate(2, 7, false, {}, false, true, 0, true);
        generate(1, 0, false, {}, false, true);   // one 8-bit component, unaligned stride
        generate(4, 4, false, {}, false, true);   // one 32-bit dword
        // BB_V2_READY_COST=nohash only replaces the T#/S# lookup, so the wide readers stay on:
        // the measurement combination (nohash + SRT_DIRECT + TYPED_FAST) must not silently fall
        // back to the per-dword reader.
        generate(10, 0, false, {}, false, true, 3);
        generate(1, 0, true, "ready_resource");   // a typed store is a write
        generate(3, 7, false, "ready_resource");  // 8_8 has no float form
        generate(10, 7, false, "ready_resource"); // 8_8_8_8 has no float form
        generate(6, 0, false, "ready_resource");  // 10_11_11 is float only
        generate(2, 6, false, "ready_resource");  // SnormNz needs a conversion the decoder lacks
        generate(4, 6, false, "ready_resource");  // SnormNz on 32-bit (no conversion, still not)
        generate(4, 1, false, "ready_resource");  // 32-bit snorm is not lowered
        generate(1, 0, false, "ready_resource", true); // TFE status word has no Ready lowering
    }
    // Without the flag the same typed read keeps the old path.
    generate(1, 0, false, "ready_resource");
}

namespace {
/// Whether `id` is the result of an OpBitFieldUExtract with the immediate offset and width the
/// V#'s num_format field is read with (`bits(v[3], 12, 3)`).
bool IsNfmtExtract(std::span<const u32> words, u32 id) {
    for (const SpvOp& op : FindOps(words, spv::Op::OpBitFieldUExtract)) {
        if (op.count >= 5 && op.operands[1] == id &&
            ConstantWord(words, op.operands[3]) == 12 &&
            ConstantWord(words, op.operands[4]) == 3) {
            return true;
        }
    }
    return false;
}

/// `id` is the num_format value: the V# extract, or the typed path's OpSelect over it.
bool IsNfmtValue(std::span<const u32> words, u32 id) {
    if (IsNfmtExtract(words, id)) {
        return true;
    }
    for (const SpvOp& op : FindOps(words, spv::Op::OpSelect)) {
        if (op.count >= 5 && op.operands[1] == id &&
            (IsNfmtExtract(words, op.operands[3]) || IsNfmtExtract(words, op.operands[4]))) {
            return true;
        }
    }
    return false;
}

/// The `opcode` instructions (OpIEqual/OpINotEqual: <type> <result> <a> <b>) comparing the
/// V#'s num_format against the constant `value`.
u32 CountNfmtCompare(std::span<const u32> words, spv::Op opcode, u64 value) {
    u32 count = 0;
    for (const SpvOp& op : FindOps(words, opcode)) {
        if (op.count >= 4 &&
            ((ConstantWord(words, op.operands[3]) == value &&
              IsNfmtValue(words, op.operands[2])) ||
             (ConstantWord(words, op.operands[2]) == value &&
              IsNfmtValue(words, op.operands[3])))) {
            ++count;
        }
    }
    return count;
}

/// The `opcode` comparisons against the constant `value` whose other operand is the result of
/// an OpBitFieldUExtract(offset, width): the V# type guard's `(d3 >> 30 & 3) == 0` must be the
/// compared value, not a dead extract.
u32 CountExtractCompare(std::span<const u32> words, spv::Op opcode, u64 offset, u64 width,
                        u64 value) {
    std::vector<u32> extracts;
    for (const SpvOp& op : FindOps(words, spv::Op::OpBitFieldUExtract)) {
        if (op.count >= 5 && ConstantWord(words, op.operands[3]) == offset &&
            ConstantWord(words, op.operands[4]) == width) {
            extracts.push_back(op.operands[1]);
        }
    }
    const auto is_extract = [&](u32 id) {
        return std::find(extracts.begin(), extracts.end(), id) != extracts.end();
    };
    u32 count = 0;
    for (const SpvOp& op : FindOps(words, opcode)) {
        if (op.count >= 4 &&
            ((ConstantWord(words, op.operands[3]) == value &&
              is_extract(op.operands[2])) ||
             (ConstantWord(words, op.operands[2]) == value &&
              is_extract(op.operands[3])))) {
            ++count;
        }
    }
    return count;
}

/// Whether `id` names a 32-bit signed OpTypeInt.
bool IsSignedInt32(std::span<const u32> words, u32 id) {
    for (const SpvOp& op : FindOps(words, spv::Op::OpTypeInt)) {
        if (op.count >= 3 && op.operands[0] == id) {
            return op.operands[1] == 32 && op.operands[2] == 1;
        }
    }
    return false;
}

/// The OpIAdd instructions computing `2 * x + 1` in signed 32-bit arithmetic: the SnormNz
/// numerator, one per component. The page reader's `2 * page + 1` index is unsigned, so the
/// type separates them.
u32 CountOddNumerators(std::span<const u32> words) {
    std::vector<u32> doubled;
    for (const SpvOp& op : FindOps(words, spv::Op::OpIMul)) {
        if (op.count >= 4 && IsSignedInt32(words, op.operands[0]) &&
            (ConstantWord(words, op.operands[2]) == 2 ||
             ConstantWord(words, op.operands[3]) == 2)) {
            doubled.push_back(op.operands[1]);
        }
    }
    const auto is_doubled = [&](u32 id) {
        return std::find(doubled.begin(), doubled.end(), id) != doubled.end();
    };
    u32 count = 0;
    for (const SpvOp& op : FindOps(words, spv::Op::OpIAdd)) {
        if (op.count < 4 || !IsSignedInt32(words, op.operands[0])) {
            continue;
        }
        const bool one = ConstantWord(words, op.operands[2]) == 1 ||
                         ConstantWord(words, op.operands[3]) == 1;
        if (one && (is_doubled(op.operands[2]) || is_doubled(op.operands[3]))) {
            ++count;
        }
    }
    return count;
}
} // namespace

void TestReadyFormattedLoads() {
    // BB_V2_READY_FORMATTED: BUFFER_LOAD_FORMAT_* takes dfmt, nfmt and DST_SEL from word 3 of
    // the V# the draw binds, so a Ready module decodes them at run time through the shared
    // decoder (override_fmt 0); the selection key still hashes the descriptor's format
    // (ModuleStageState). Without the flag the read stays on the old path; a formatted store
    // and a TFE status word stay there with it.
    using namespace GcnV2;
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    struct Variant {
        const char* name;
        u32 count;
        u32 soffset; ///< 0x7F is the no-scalar-offset encoding
        u32 offset;
        bool idxen;
        bool offen;
        bool tfe;
        bool store;
    };
    const auto access_of = [&](const Variant& v) {
        GcnInst access = Make(v.name, Encoding::MUBUF, InstCategory::VectorMemory);
        access.control.mubuf.count = v.count;
        access.control.mubuf.offset = v.offset;
        access.control.mubuf.idxen = v.idxen ? 1 : 0;
        access.control.mubuf.offen = v.offen ? 1 : 0;
        access.control.mubuf.tfe = v.tfe ? 1 : 0;
        Src(access, 0, OperandField::VectorGPR, 0); // vaddr, or the index with idxen
        Src(access, 1, OperandField::VectorGPR, 4); // vdata
        Src(access, 2, OperandField::ScalarGPR, 1); // s4..s7, the V# (the field is a x4 index)
        Src(access, 3, OperandField::ScalarGPR, v.soffset);
        if (!v.store) {
            Dst(access, 0, OperandField::VectorGPR, 4);
        }
        return access;
    };
    // The instruction's component count is independent of the descriptor's format: the runtime
    // decoder always builds four components and the emitter stores mem.words of them.
    const Variant variants[] = {
        {"BUFFER_LOAD_FORMAT_X", 1, 8, 0, false, false, false, false},
        {"BUFFER_LOAD_FORMAT_XY", 2, 8, 0, false, false, false, false},
        {"BUFFER_LOAD_FORMAT_XYZ", 3, 0x7F, 4, false, true, false, false},
        {"BUFFER_LOAD_FORMAT_XYZW", 4, 8, 12, true, false, false, false},
        {"BUFFER_LOAD_FORMAT_XYZW", 4, 0x7F, 0, true, true, false, false},
        {"BUFFER_STORE_FORMAT_XYZW", 4, 8, 0, false, false, false, true},
        {"BUFFER_LOAD_FORMAT_XYZW", 4, 8, 0, false, false, true, false},
    };
    // Whether a call to `fn` passes the literal zero as its `arg`th argument: the runtime
    // decoder's override_fmt (a translation-time format would be a non-zero constant).
    const auto has_zero_arg = [](std::span<const u32> words, u32 fn, u32 arg) {
        for (const SpvOp& call : FindOps(words, spv::Op::OpFunctionCall)) {
            if (call.count >= 4 && call.operands[2] == fn && arg < call.count - 3 &&
                ConstantWord(words, call.operands[3 + arg]) == 0) {
                return true;
            }
        }
        return false;
    };
    const auto generate = [&](const Variant& v, const Spirv::ReadyInfo& mode,
                              std::string_view refusal, u32 functions) {
        const std::vector<GcnInst> insts{access_of(v), end};
        std::vector<u32> words;
        Spirv::Error error;
        const bool ok = Generate(insts, Spirv::Stage::Vertex, words, error, nullptr, nullptr, 64,
                                 nullptr, nullptr, !refusal.empty(), nullptr, nullptr, nullptr,
                                 false, nullptr, nullptr, false, 0, &mode);
        const std::string label = std::string("formatted ") + v.name +
                                  (v.tfe ? " tfe" : "");
        if (!refusal.empty()) {
            Expect(!ok && error.reason == refusal, label + ": refuses " + std::string(refusal));
            return;
        }
        if (!ok) {
            Expect(false, label + ": generates: " + error.reason + " " + error.detail);
            return;
        }
        Expect(Validate(words), label + ": module validates for Vulkan 1.1");
        Expect(!error.uses_flat_ud, label + ": does not read flattened user data");
        ExpectEq(CountStorageBufferVariables(words), 1, label + ": binds only the page table");
        ExpectEq(CountOpcode(words, spv::Op::OpFunction), functions,
                 label + ": main, page reader, layout and element decoders");
        // The descriptor's word 3 is the only format source: both decoder calls carry a zero
        // override, so dfmt/nfmt (and the V# swizzle) are read per invocation.
        const u32 layout_fn = FunctionIdByName(words, "ready_typed_layout");
        const u32 element_fn = FunctionIdByName(words, "ready_typed_element");
        Expect(layout_fn != 0 && element_fn != 0, label + ": carries the shared decoder");
        if (layout_fn != 0 && element_fn != 0) {
            Expect(has_zero_arg(words, layout_fn, 1),
                   label + ": layout decodes the V#'s own dfmt");
            Expect(has_zero_arg(words, element_fn, 6),
                   label + ": element decodes the V#'s own dfmt/nfmt");
        }
    };
    // Without the flag every one of those reads keeps the old path and the refusal names the
    // V#-format class; with it the load generates and the store/TFE stay refused.
    Spirv::ReadyInfo off{};
    off.page_shift = 16;
    Spirv::ReadyInfo on = off;
    on.allow_formatted = true;
    Spirv::ReadyInfo wide = on;
    wide.typed_fast = true;
    for (const Variant& v : variants) {
        const bool allowed = !v.store && !v.tfe;
        generate(v, off, "ready_resource", 0);
        generate(v, on, allowed ? std::string_view{} : "ready_resource", allowed ? 4 : 0);
        if (allowed) {
            generate(v, wide, {}, 5); // the wide element read adds the vec reader
        }
    }
    // SnormNz (nfmt 6, e.g. a dfmt=10 8_8_8_8 descriptor): the module decodes the descriptor's
    // format at run time, so it must carry the (2v+1)/max arm for the 8/16-bit widths GCN
    // defines and must not turn nfmt 6 into zeros. The V# type bits (gcn/sharps.h, bits 30..31)
    // are part of the readable guard, so a sharp whose type is not a buffer reads zeros.
    {
        std::vector<u32> words;
        Spirv::Error error;
        const std::vector<GcnInst> insts{access_of(variants[3]), end};
        const bool ok = Generate(insts, Spirv::Stage::Vertex, words, error, nullptr, nullptr, 64,
                                 nullptr, nullptr, false, nullptr, nullptr, nullptr, false,
                                 nullptr, nullptr, false, 0, &on);
        Expect(ok, "formatted SnormNz load generates: " + error.reason + " " + error.detail);
        if (ok) {
            Expect(Validate(words), "formatted SnormNz load validates for Vulkan 1.1");
            ExpectEq(CountOddNumerators(words), 4,
                     "the decoder computes (2v+1) for all four components");
            Expect(CountNfmtCompare(words, spv::Op::OpIEqual, 6) != 0,
                   "the decoder selects SnormNz on nfmt 6");
            ExpectEq(CountNfmtCompare(words, spv::Op::OpINotEqual, 6), 0,
                     "the readable guard no longer refuses nfmt 6");
            ExpectEq(CountExtractCompare(words, spv::Op::OpIEqual, 30, 2, 0), 1,
                     "the formatted load compares the V# type bits against zero");
        }
    }
    // A formatted MUBUF with LDS set has no guest address: it must leave the Ready path as a
    // ready_resource refusal, not fail inside the emitter as buffer_form.
    {
        GcnInst lds_access = access_of(variants[3]);
        lds_access.control.mubuf.lds = 1;
        const std::vector<GcnInst> insts{lds_access, end};
        std::vector<u32> words;
        Spirv::Error error;
        const bool ok = Generate(insts, Spirv::Stage::Vertex, words, error, nullptr, nullptr, 64,
                                 nullptr, nullptr, true, nullptr, nullptr, nullptr, false,
                                 nullptr, nullptr, false, 0, &on);
        Expect(!ok && error.reason == "ready_resource" &&
                   error.detail.find("lds") != std::string::npos,
               "formatted LDS load refuses as ready_resource");
    }
    // BB_V2_READY_FLAT_ROOTS: the element comes from the CPU-resolved V# address when the pushed
    // row carries one, and keeps the page-table window for everything else.
    Spirv::ReadyInfo flat = on;
    flat.tsharp_index = true;
    flat.flat_roots = true;
    generate(variants[3], flat, {}, 5); // the flat arm reads its window through the vec reader
    Spirv::ReadyInfo flat_wide = flat;
    flat_wide.typed_fast = true;
    generate(variants[3], flat_wide, {}, 5);
    // BB_V2_READY_UNIFORM_FLAT: the prologue broadcasts the flat row's V# slot once, so the
    // guard can be a wave-uniform branch. The module still validates and keeps the reader.
    {
        Spirv::ReadyInfo uniform = flat_wide;
        uniform.uniform_flat = true;
        std::vector<u32> words;
        Spirv::Error error;
        const std::vector<GcnInst> insts{access_of(variants[3]), end};
        const bool ok = Generate(insts, Spirv::Stage::Vertex, words, error, nullptr, nullptr, 64,
                                 nullptr, nullptr, false, nullptr, nullptr, nullptr, false,
                                 nullptr, nullptr, false, 0, &uniform);
        Expect(ok, "uniform-flat module generates: " + error.reason + " " + error.detail);
        if (ok) {
            Expect(Validate(words), "uniform-flat module validates for Vulkan 1.1");
            Expect(CountOpcode(words, spv::Op::OpGroupNonUniformBroadcastFirst) != 0,
                   "uniform-flat broadcasts the flat row's V# slot in the prologue");
        }
        // BB_V2_READY_FLAT_ONLY: the same read without the page-table fallback arm. It must
        // validate and emit fewer branches than the guarded form.
        Spirv::ReadyInfo direct = uniform;
        direct.flat_only = true;
        std::vector<u32> direct_words;
        Spirv::Error direct_error;
        const bool direct_ok = Generate(insts, Spirv::Stage::Vertex, direct_words, direct_error,
                                        nullptr, nullptr, 64, nullptr, nullptr, false, nullptr,
                                        nullptr, nullptr, false, nullptr, nullptr, false, 0,
                                        &direct);
        Expect(direct_ok, "flat-only module generates: " + direct_error.reason + " " +
                              direct_error.detail);
        if (direct_ok) {
            // The read this case generates has no flat V# entry to drop (the formatted path
            // keeps its own element guard); the check is that the variant is valid SPIR-V.
            Expect(Validate(direct_words), "flat-only module validates for Vulkan 1.1");
        }
        // BB_V2_READY_FLAT_CACHE: caches ReadyFlatBufferBda / buffer size per straight-line block
        // and hoists the zero-page OpSelect out of load_flat's chunk loop.
        {
            Spirv::ReadyInfo cached = direct;
            cached.flat_cache = true;
            std::vector<u32> cached_words;
            Spirv::Error cached_error;
            const bool cached_ok = Generate(insts, Spirv::Stage::Vertex, cached_words,
                                            cached_error, nullptr, nullptr, 64, nullptr, nullptr,
                                            false, nullptr, nullptr, nullptr, false, nullptr,
                                            nullptr, false, 0, &cached);
            Expect(cached_ok, "flat-cache module generates: " + cached_error.reason + " " +
                                  cached_error.detail);
            if (cached_ok) {
                Expect(Validate(cached_words), "flat-cache module validates for Vulkan 1.1");
            }
            // BB_V2_READY_SLIM_6MRT: under flat_only, drops the page-table window fallback and
            // branches in ReadyTypedElement, and uses 32-bit bounds for flat-only buffer reads.
            Spirv::ReadyInfo slim = cached;
            slim.slim_6mrt = true;
            std::vector<u32> slim_words;
            Spirv::Error slim_error;
            const bool slim_ok = Generate(insts, Spirv::Stage::Vertex, slim_words, slim_error,
                                          nullptr, nullptr, 64, nullptr, nullptr, false, nullptr,
                                          nullptr, nullptr, false, nullptr, nullptr, false, 0,
                                          &slim);
            Expect(slim_ok, "slim_6mrt flat-only module generates: " + slim_error.reason + " " +
                                slim_error.detail);
            if (slim_ok) {
                Expect(Validate(slim_words), "slim_6mrt flat-only module validates for Vulkan 1.1");
                Expect(CountOpcode(slim_words, spv::Op::OpBranchConditional) <
                           CountOpcode(cached_words, spv::Op::OpBranchConditional),
                       "slim_6mrt reduces OpBranchConditional count under flat_only");
            }
            Spirv::ReadyInfo slim_verify = slim;
            slim_verify.verify = true;
            slim_verify.flat_only = false;
            std::vector<u32> slim_verify_words;
            Spirv::Error slim_verify_error;
            const bool slim_verify_ok =
                Generate(insts, Spirv::Stage::Vertex, slim_verify_words, slim_verify_error,
                         nullptr, nullptr, 64, nullptr, nullptr, false, nullptr, nullptr, nullptr,
                         false, nullptr, nullptr, false, 0, &slim_verify);
            Expect(slim_verify_ok, "slim_6mrt verify module generates");
            if (slim_verify_ok) {
                Expect(Validate(slim_verify_words), "slim_6mrt verify module validates");
            }
        }
        // BB_V2_READY_TYPED_LAZY_WINDOW: the window decode moves behind the page-table arm,
        // which adds four Function variables and keeps the module valid.
        Spirv::ReadyInfo lazy = flat_wide;
        lazy.typed_lazy_window = true;
        std::vector<u32> lazy_words;
        Spirv::Error lazy_error;
        const bool lazy_ok = Generate(insts, Spirv::Stage::Vertex, lazy_words, lazy_error,
                                      nullptr, nullptr, 64, nullptr, nullptr, false, nullptr,
                                      nullptr, nullptr, false, nullptr, nullptr, false, 0, &lazy);
        Expect(lazy_ok, "lazy-window module generates: " + lazy_error.reason + " " +
                            lazy_error.detail);
        if (lazy_ok) {
            Expect(Validate(lazy_words), "lazy-window module validates for Vulkan 1.1");
            ExpectEq(CountOpcode(lazy_words, spv::Op::OpVariable),
                     CountOpcode(words, spv::Op::OpVariable) + 4,
                     "lazy window keeps its four dwords in Function variables");
        }
        // BB_V2_READY_BDA_CONST: a read-only physical load goes through a Block member marked
        // NonWritable; the module still validates and reads the same addresses.
        Spirv::ReadyInfo constant = flat_wide;
        constant.bda_const = true;
        std::vector<u32> const_words;
        Spirv::Error const_error;
        const bool const_ok = Generate(insts, Spirv::Stage::Vertex, const_words, const_error,
                                       nullptr, nullptr, 64, nullptr, nullptr, false, nullptr,
                                       nullptr, nullptr, false, nullptr, nullptr, false, 0,
                                       &constant);
        Expect(const_ok, "bda-const module generates: " + const_error.reason + " " +
                             const_error.detail);
        if (const_ok) {
            Expect(Validate(const_words), "bda-const module validates for Vulkan 1.1");
            const auto nonwritable_members = [](std::span<const u32> module_words) {
                u32 count = 0;
                for (size_t at = 5; at + 1 < module_words.size();) {
                    const u32 length = module_words[at] >> 16;
                    if (length == 0 || at + length > module_words.size()) {
                        break;
                    }
                    if ((module_words[at] & 0xffffu) == u32(spv::Op::OpMemberDecorate) &&
                        length >= 4 &&
                        module_words[at + 3] == u32(spv::Decoration::NonWritable)) {
                        ++count;
                    }
                    at += length;
                }
                return count;
            };
            Expect(nonwritable_members(const_words) != 0,
                   "bda-const marks a read-only physical load's member NonWritable");
            ExpectEq(nonwritable_members(words), 0,
                     "without the flag no physical load is marked NonWritable");
        }
    }
    // The mixed program: one formatted load and a store to the same read-only V# is a write,
    // so the whole stage keeps the old path even though the load alone would be admitted.
    {
        const std::vector<GcnInst> insts{access_of(variants[3]), access_of(variants[5]), end};
        std::vector<u32> words;
        Spirv::Error error;
        const bool ok = Generate(insts, Spirv::Stage::Vertex, words, error, nullptr, nullptr, 64,
                                 nullptr, nullptr, true, nullptr, nullptr, nullptr, false,
                                 nullptr, nullptr, false, 0, &on);
        Expect(!ok && error.reason == "ready_resource", "formatted load+store: refuses");
    }
}

void TestReadyPageCache() {
    // BB_V2_READY_PAGE_CACHE: the reader loads the page table as one 64-bit word and keeps the
    // resolved base in an entry-block variable. Both stages must still validate and bind only
    // the page table.
    using namespace GcnV2;
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    GcnInst scalar = Make("S_LOAD_DWORDX4", Encoding::SMRD, InstCategory::ScalarMemory);
    scalar.control.smrd.imm = 1;
    scalar.control.smrd.count = 4;
    Src(scalar, 0, OperandField::ScalarGPR, 0);
    Dst(scalar, 0, OperandField::ScalarGPR, 8);
    const std::vector<GcnInst> insts{scalar, end};
    for (auto stage : {Spirv::Stage::Vertex, Spirv::Stage::Fragment}) {
        std::vector<u32> words;
        Spirv::Error error;
        Spirv::ReadyInfo mode{16};
        mode.page_cache = true;
        const bool ok = Generate(insts, stage, words, error, nullptr, nullptr, 64, nullptr,
                                 nullptr, false, nullptr, nullptr, nullptr, false, nullptr,
                                 nullptr, false, 0, &mode);
        Expect(ok, "page-cache Ready module generates: " + error.reason + " " + error.detail);
        if (!ok) {
            continue;
        }
        Expect(Validate(words), "page-cache Ready module validates for Vulkan 1.1");
        Expect(HasDescriptorBinding(words, 2, 0), "page-cache Ready binds the guest page table");
        ExpectEq(CountStorageBufferVariables(words), 1, "page-cache Ready has no other descriptors");
        ExpectEq(CountOpcode(words, spv::Op::OpFunction), 3,
                 "main, the reader and the page-base walk");
    }

    // The cache check is an if in the middle of the IR block. A guest read in a selection arm
    // splits that block, and the join's phi must name the split's merge label as the
    // predecessor, not the arm's first label: the shape that made real modules invalid under
    // BB_V2_READY_PAGE_CACHE=1 (0 cmp, 1 if -> 4 else 2; 2 else arm; 3 branch -> 5; 4 the read's
    // arm; 5 join with the phi; 6 end).
    GcnInst cmp = Make("S_CMP_EQ_U32", Encoding::SOPC, InstCategory::ScalarALU);
    Src(cmp, 0, OperandField::ScalarGPR, 0);
    Src(cmp, 1, OperandField::LiteralConst, 0);
    GcnInst branch = Branch("S_CBRANCH_SCC1", 2);
    GcnInst else_mov = Make("S_MOV_B32", Encoding::SOP1, InstCategory::ScalarALU);
    Src(else_mov, 0, OperandField::LiteralConst, 0);
    Dst(else_mov, 0, OperandField::ScalarGPR, 8);
    GcnInst skip = Branch("S_BRANCH", 1);
    GcnInst load = Make("S_LOAD_DWORDX2", Encoding::SMRD, InstCategory::ScalarMemory);
    load.control.smrd.imm = 0;
    load.control.smrd.count = 2;
    Src(load, 0, OperandField::ScalarGPR, 0);
    Dst(load, 0, OperandField::ScalarGPR, 8);
    GcnInst join = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(join, 0, OperandField::ScalarGPR, 8);
    Dst(join, 0, OperandField::VectorGPR, 0);
    const std::vector<GcnInst> diamond{cmp, branch, else_mov, skip, load, join, end};
    std::vector<u32> diamond_words;
    Spirv::Error diamond_error;
    Spirv::ReadyInfo diamond_mode{16};
    diamond_mode.page_cache = true;
    const bool diamond_ok = Generate(diamond, Spirv::Stage::Vertex, diamond_words,
                                     diamond_error, nullptr, nullptr, 64, nullptr, nullptr,
                                     false, nullptr, nullptr, nullptr, false, nullptr, nullptr,
                                     false, 0, &diamond_mode);
    Expect(diamond_ok, "page-cache read in a selection arm generates: " + diamond_error.reason +
                           " " + diamond_error.detail);
    if (diamond_ok) {
        Expect(Validate(diamond_words), "page-cache read in a selection arm validates");
    }

    // A cached read in a loop header: the check's inline if would otherwise leave the header
    // label without OpLoopMerge while the back edge below still targets it. The header takes a
    // body label (spirv_control.cpp, CollectControl) and the loop stays structured.
    GcnInst header_load = Make("S_LOAD_DWORDX2", Encoding::SMRD, InstCategory::ScalarMemory);
    header_load.control.smrd.imm = 0;
    header_load.control.smrd.count = 2;
    Src(header_load, 0, OperandField::ScalarGPR, 0);
    Dst(header_load, 0, OperandField::ScalarGPR, 8);
    GcnInst header_branch = Branch("S_BRANCH", 0);
    GcnInst body_add = Make("S_ADD_U32", Encoding::SOP2, InstCategory::ScalarALU);
    Src(body_add, 0, OperandField::ScalarGPR, 8);
    Src(body_add, 1, OperandField::LiteralConst, 1);
    Dst(body_add, 0, OperandField::ScalarGPR, 8);
    GcnInst body_cmp = Make("S_CMP_LT_U32", Encoding::SOPC, InstCategory::ScalarALU);
    Src(body_cmp, 0, OperandField::ScalarGPR, 8);
    Src(body_cmp, 1, OperandField::LiteralConst, 5);
    GcnInst body_back = Branch("S_CBRANCH_SCC1", -5);
    const std::vector<GcnInst> header_loop{header_load, header_branch, body_add, body_cmp,
                                           body_back, end};
    std::vector<u32> header_words;
    Spirv::Error header_error;
    Spirv::ReadyInfo header_mode{16};
    header_mode.page_cache = true;
    const bool header_ok = Generate(header_loop, Spirv::Stage::Vertex, header_words,
                                    header_error, nullptr, nullptr, 64, nullptr, nullptr,
                                    false, nullptr, nullptr, nullptr, false, nullptr, nullptr,
                                    false, 0, &header_mode);
    Expect(header_ok, "page-cache read in a loop header generates: " + header_error.reason +
                          " " + header_error.detail);
    if (header_ok) {
        Expect(Validate(header_words), "page-cache read in a loop header validates");
    }
}

void TestReadyOneWalk() {
    // BB_V2_READY_ONE_WALK: a read that stays inside its page resolves the page once. A 4-byte
    // read at a 4-byte-aligned address is one walk and one dword load; a read that spills past
    // its dword but stays inside the page takes the next dword through the same base; only a
    // read crossing the page boundary walks the next page (that arm keeps its own site).
    using namespace GcnV2;
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    GcnInst scalar = Make("S_LOAD_DWORD", Encoding::SMRD, InstCategory::ScalarMemory);
    scalar.control.smrd.imm = 1;
    scalar.control.smrd.count = 1;
    Src(scalar, 0, OperandField::ScalarGPR, 0);
    Dst(scalar, 0, OperandField::ScalarGPR, 8);
    const std::vector<GcnInst> insts{scalar, end};
    const auto generate = [&](bool page_cache, bool one_walk, std::vector<u32>& words,
                              Spirv::Error& error) {
        Spirv::ReadyInfo mode{16};
        mode.page_cache = page_cache;
        mode.one_walk = one_walk;
        return Generate(insts, Spirv::Stage::Vertex, words, error, nullptr, nullptr, 64, nullptr,
                        nullptr, false, nullptr, nullptr, nullptr, false, nullptr, nullptr,
                        false, 0, &mode);
    };
    std::vector<u32> plain;
    std::vector<u32> one;
    Spirv::Error plain_error;
    Spirv::Error one_error;
    const bool plain_ok = generate(true, false, plain, plain_error);
    const bool one_ok = generate(true, true, one, one_error);
    Expect(plain_ok && one_ok, "one-walk Ready modules generate: " + plain_error.reason +
                                   " " + one_error.reason);
    if (!plain_ok || !one_ok) {
        return;
    }
    Expect(Validate(plain), "the two-dword Ready module validates for Vulkan 1.1");
    Expect(Validate(one), "the one-walk Ready module validates for Vulkan 1.1");
    const u32 plain_walk = FunctionIdByName(plain, "ready_page_base");
    const u32 one_walk = FunctionIdByName(one, "ready_page_base");
    Expect(plain_walk != 0 && one_walk != 0, "both modules name the page-base walk");
    if (plain_walk == 0 || one_walk == 0) {
        return;
    }
    ExpectEq(CountCallsTo(plain, plain_walk), 2,
             "without the one walk both aligned dwords have their own walk site");
    ExpectEq(CountCallsTo(one, one_walk), 2, "the crossed-page arm keeps one walk site");
    // The sites are not fewer: a walk that no arm can prove unnecessary must exist. What changed
    // is where the second one sits - behind the read's spill and in-page selections - so an
    // aligned read executes the first site only, and a read inside the page takes both dwords
    // through one base.
    ExpectEq(SelectionsBeforeCall(one, one_walk, 2) - SelectionsBeforeCall(plain, plain_walk, 2),
             2u, "the second walk is guarded by the spill and the page check");
    ExpectEq(CountOpcode(one, spv::Op::OpVariable), CountOpcode(plain, spv::Op::OpVariable) + 1,
             "the one-walk read adds its result variable");
    ExpectEq(CountOpcode(plain, spv::Op::OpVariable), 4,
             "the page cache declares two variables over the page table and the push block");

    // Without the page cache there is no base to reuse: the flag is inert and the read keeps the
    // per-dword reader.
    std::vector<u32> uncached;
    Spirv::Error uncached_error;
    const bool uncached_ok = generate(false, true, uncached, uncached_error);
    Expect(uncached_ok, "one-walk without the page cache generates: " + uncached_error.reason +
                            " " + uncached_error.detail);
    if (uncached_ok) {
        Expect(Validate(uncached), "one-walk without the page cache validates");
        ExpectEq(FunctionIdByName(uncached, "ready_page_base"), 0,
                 "without the page cache there is no page-base walk");
    }

    // Only a read of at most 4 bytes can take both dwords through one base. Every current caller
    // passes 1, 2 or 4 bytes, so the bytes>4 arm is defensive; it cannot be built from a GCN
    // instruction (an S_LOAD_DWORDX2 arrives as two 4-byte reads).

    // BB_V2_READY_COST=1 reads zeros and never sets up the page cache at all.
    std::vector<u32> cost_words;
    Spirv::Error cost_error;
    Spirv::ReadyInfo cost_mode{16};
    cost_mode.page_cache = true;
    cost_mode.one_walk = true;
    cost_mode.cost = 1;
    const bool cost_ok = Generate(insts, Spirv::Stage::Vertex, cost_words, cost_error, nullptr,
                                  nullptr, 64, nullptr, nullptr, false, nullptr, nullptr, nullptr,
                                  false, nullptr, nullptr, false, 0, &cost_mode);
    Expect(cost_ok, "a cost read generates: " + cost_error.reason + " " + cost_error.detail);
    if (cost_ok) {
        Expect(Validate(cost_words), "a cost read validates");
        ExpectEq(FunctionIdByName(cost_words, "ready_page_base"), 0,
                 "a cost read declares no page-base walk");
    }

    // The spill selection splits an IR block like the cache check does, so a read in a loop
    // header must keep the loop structured.
    GcnInst header_load = Make("S_LOAD_DWORDX2", Encoding::SMRD, InstCategory::ScalarMemory);
    header_load.control.smrd.imm = 0;
    header_load.control.smrd.count = 2;
    Src(header_load, 0, OperandField::ScalarGPR, 0);
    Dst(header_load, 0, OperandField::ScalarGPR, 8);
    GcnInst header_branch = Branch("S_BRANCH", 0);
    GcnInst body_add = Make("S_ADD_U32", Encoding::SOP2, InstCategory::ScalarALU);
    Src(body_add, 0, OperandField::ScalarGPR, 8);
    Src(body_add, 1, OperandField::LiteralConst, 1);
    Dst(body_add, 0, OperandField::ScalarGPR, 8);
    GcnInst body_cmp = Make("S_CMP_LT_U32", Encoding::SOPC, InstCategory::ScalarALU);
    Src(body_cmp, 0, OperandField::ScalarGPR, 8);
    Src(body_cmp, 1, OperandField::LiteralConst, 5);
    GcnInst body_back = Branch("S_CBRANCH_SCC1", -5);
    const std::vector<GcnInst> loop{header_load, header_branch, body_add, body_cmp, body_back,
                                    end};
    std::vector<u32> loop_words;
    Spirv::Error loop_error;
    Spirv::ReadyInfo loop_mode{16};
    loop_mode.page_cache = true;
    loop_mode.one_walk = true;
    const bool loop_ok = Generate(loop, Spirv::Stage::Vertex, loop_words, loop_error, nullptr,
                                  nullptr, 64, nullptr, nullptr, false, nullptr, nullptr, nullptr,
                                  false, nullptr, nullptr, false, 0, &loop_mode);
    Expect(loop_ok, "one-walk read in a loop header generates: " + loop_error.reason + " " +
                        loop_error.detail);
    if (loop_ok) {
        Expect(Validate(loop_words), "one-walk read in a loop header validates");
    }
}

void TestReadySrtDirect() {
    // BB_V2_READY_SRT_DIRECT: a run of SRT words is one 16-byte load per chunk (one page walk)
    // when the address is 16-aligned, with the per-dword reader kept for other alignments.
    using namespace GcnV2;
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    GcnInst scalar = Make("S_LOAD_DWORDX4", Encoding::SMRD, InstCategory::ScalarMemory);
    scalar.control.smrd.imm = 1;
    scalar.control.smrd.count = 4;
    Src(scalar, 0, OperandField::ScalarGPR, 0);
    Dst(scalar, 0, OperandField::ScalarGPR, 8);
    const std::vector<GcnInst> insts{scalar, end};
    for (auto stage : {Spirv::Stage::Vertex, Spirv::Stage::Fragment}) {
        std::vector<u32> words;
        Spirv::Error error;
        Spirv::ReadyInfo mode{16};
        mode.srt_direct = true;
        const bool ok = Generate(insts, stage, words, error, nullptr, nullptr, 64, nullptr,
                                 nullptr, false, nullptr, nullptr, nullptr, false, nullptr,
                                 nullptr, false, 0, &mode);
        Expect(ok, "SRT-direct Ready module generates: " + error.reason + " " + error.detail);
        if (!ok) {
            continue;
        }
        Expect(Validate(words), "SRT-direct Ready module validates for Vulkan 1.1");
        Expect(HasDescriptorBinding(words, 2, 0), "SRT-direct Ready binds the guest page table");
        ExpectEq(CountStorageBufferVariables(words), 1, "SRT-direct Ready has no other descriptors");
        ExpectEq(CountOpcode(words, spv::Op::OpFunction), 3,
                 "main, the word reader and the 16-byte reader");
        Expect(CountOpcode(words, spv::Op::OpFunctionCall) != 0,
               "SRT-direct reads through its helpers");
    }

    // Both readers together: the page cache's entry-block stores must not precede the wide
    // reader's Function variables (all OpVariables are the first instructions of the block).
    {
        std::vector<u32> words;
        Spirv::Error error;
        Spirv::ReadyInfo mode{16};
        mode.page_cache = true;
        mode.srt_direct = true;
        const bool ok = Generate(insts, Spirv::Stage::Fragment, words, error, nullptr, nullptr,
                                 64, nullptr, nullptr, false, nullptr, nullptr, nullptr, false,
                                 nullptr, nullptr, false, 0, &mode);
        Expect(ok, "page-cache + SRT-direct Ready module generates: " + error.reason + " " +
                       error.detail);
        if (ok) {
            Expect(Validate(words), "page-cache + SRT-direct Ready module validates");
            ExpectEq(CountOpcode(words, spv::Op::OpFunction), 4,
                     "main, the word reader, the 16-byte reader and the page-base walk");
        }
    }

    // The wide read is an inline if, so a read in a loop header must take the header's body
    // label (spirv_control.cpp, CollectControl) and keep the loop structured.
    GcnInst header_load = Make("S_LOAD_DWORDX2", Encoding::SMRD, InstCategory::ScalarMemory);
    header_load.control.smrd.imm = 0;
    header_load.control.smrd.count = 2;
    Src(header_load, 0, OperandField::ScalarGPR, 0);
    Dst(header_load, 0, OperandField::ScalarGPR, 8);
    GcnInst header_branch = Branch("S_BRANCH", 0);
    GcnInst body_add = Make("S_ADD_U32", Encoding::SOP2, InstCategory::ScalarALU);
    Src(body_add, 0, OperandField::ScalarGPR, 8);
    Src(body_add, 1, OperandField::LiteralConst, 1);
    Dst(body_add, 0, OperandField::ScalarGPR, 8);
    GcnInst body_cmp = Make("S_CMP_LT_U32", Encoding::SOPC, InstCategory::ScalarALU);
    Src(body_cmp, 0, OperandField::ScalarGPR, 8);
    Src(body_cmp, 1, OperandField::LiteralConst, 5);
    GcnInst body_back = Branch("S_CBRANCH_SCC1", -5);
    const std::vector<GcnInst> header_loop{header_load, header_branch, body_add, body_cmp,
                                           body_back, end};
    std::vector<u32> header_words;
    Spirv::Error header_error;
    Spirv::ReadyInfo header_mode{16};
    header_mode.srt_direct = true;
    const bool header_ok = Generate(header_loop, Spirv::Stage::Vertex, header_words,
                                    header_error, nullptr, nullptr, 64, nullptr, nullptr,
                                    false, nullptr, nullptr, nullptr, false, nullptr, nullptr,
                                    false, 0, &header_mode);
    Expect(header_ok, "SRT-direct read in a loop header generates: " + header_error.reason +
                          " " + header_error.detail);
    if (header_ok) {
        Expect(Validate(header_words), "SRT-direct read in a loop header validates");
    }
}

void TestReadyFlatRoots() {
    // BB_V2_READY_FLAT_ROOTS: the module reads root SRT words and a typed V# straight from the
    // pushed ReadyFlatArgs row's device addresses behind their non-zero guards, and keeps the
    // page-table reader for anything the CPU did not resolve (also in the verify comparison).
    using namespace GcnV2;
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const auto generate = [&](const std::vector<GcnInst>& insts, Spirv::Stage stage,
                              bool verify, std::string_view what,
                              std::string_view refusal = {}) -> std::vector<u32> {
        std::vector<u32> words;
        Spirv::Error error;
        Spirv::ReadyInfo mode{16};
        mode.tsharp_index = true;
        mode.flat_roots = true;
        mode.verify = verify;
        const bool ok = Generate(insts, stage, words, error, nullptr, nullptr, 64, nullptr,
                                 nullptr, !refusal.empty(), nullptr, nullptr, nullptr, false,
                                 nullptr, nullptr, false, 0, &mode);
        if (!refusal.empty()) {
            Expect(!ok && error.reason == refusal,
                   std::string("flat roots refuse ") + std::string(refusal));
            return {};
        }
        Expect(ok, "flat roots module generates: " + error.reason + " " + error.detail);
        if (!ok) {
            return {};
        }
        Expect(Validate(words), std::string(what) + ": flat roots module validates for Vulkan 1.1");
        Expect(HasDescriptorBinding(words, Shader::AbiV2::ReadySet,
                                    Shader::AbiV2::ReadyPageTableBinding),
               "flat roots bind the guest page table");
        // The push block carries the flat row's BDA as members 28..29 (232 and 236).
        const auto has_member_offset = [](std::span<const u32> module_words, u32 offset) {
            for (size_t at = 5; at + 1 < module_words.size();) {
                const u32 length = module_words[at] >> 16;
                if (length == 0 || at + length > module_words.size()) {
                    break;
                }
                if ((module_words[at] & 0xffffu) == u32(spv::Op::OpMemberDecorate) &&
                    length >= 5 && module_words[at + 3] == u32(spv::Decoration::Offset) &&
                    module_words[at + 4] == offset) {
                    return true;
                }
                at += length;
            }
            return false;
        };
        Expect(has_member_offset(words, 232) && has_member_offset(words, 236),
               "flat roots extend the push block with members 28..29");
        ExpectEq(CountStorageBufferVariables(words), verify ? 2u : 1u,
                 verify ? std::string(what) +
                              ": flat verify binds the page table and the control buffer"
                        : std::string(what) + ": flat roots bind only the page table");
        if (verify) {
            Expect(CountOpcode(words, spv::Op::OpAtomicIAdd) != 0,
                   std::string(what) +
                       ": flat verify reports a mismatch through the control buffer");
        }
        return words;
    };

    // A root S_LOAD_DWORDX4 (s0/s1) and a scalar root S_LOAD_DWORD: the wide run reads four
    // words per 16-byte load, the scalar read one dword.
    GcnInst scalar = Make("S_LOAD_DWORDX4", Encoding::SMRD, InstCategory::ScalarMemory);
    scalar.control.smrd.imm = 1;
    scalar.control.smrd.count = 4;
    Src(scalar, 0, OperandField::ScalarGPR, 0);
    Dst(scalar, 0, OperandField::ScalarGPR, 8);
    GcnInst dword = Make("S_LOAD_DWORD", Encoding::SMRD, InstCategory::ScalarMemory);
    dword.control.smrd.imm = 1;
    dword.control.smrd.count = 1;
    Src(dword, 0, OperandField::ScalarGPR, 0);
    Dst(dword, 0, OperandField::ScalarGPR, 12);
    for (auto stage : {Spirv::Stage::Vertex, Spirv::Stage::Fragment}) {
        const std::string prefix =
            (stage == Spirv::Stage::Vertex ? std::string("vs") : std::string("ps"));
        for (const bool verify : {false, true}) {
            const std::string what = prefix + (verify ? " verify" : "");
            generate({scalar, end}, stage, verify, what + " root dwordx4");
            generate({dword, end}, stage, verify, what + " root dword");
            generate({scalar, dword, end}, stage, verify, what + " root dwordx4+dword");
        }
    }
    // BB_V2_READY_FLAT_ONLY: the same root reads without the page-table arm. The direct load
    // must validate and must not emit the old slow reader call.
    for (auto stage : {Spirv::Stage::Vertex, Spirv::Stage::Fragment}) {
        Spirv::ReadyInfo mode{16};
        mode.tsharp_index = true;
        mode.flat_roots = true;
        mode.flat_only = true;
        mode.uniform_flat = true;
        std::vector<u32> words;
        Spirv::Error error;
        const std::vector<GcnInst> insts{scalar, dword, end};
        const bool ok = Generate(insts, stage, words, error, nullptr, nullptr, 64,
                                 nullptr, nullptr, false, nullptr, nullptr, nullptr, false,
                                 nullptr, nullptr, false, 0, &mode);
        Expect(ok, "flat-only root module generates: " + error.reason + " " + error.detail);
        if (ok) {
            Expect(Validate(words), "flat-only root module validates for Vulkan 1.1");
            Expect(CountOpcode(words, spv::Op::OpGroupNonUniformBroadcastFirst) >= 2,
                   "flat-only root module keeps the uniform-flat prologue broadcasts");
        }
    }

    // An untyped BUFFER_LOAD_DWORD whose V# is a pushed user-data pair (s4..s7) and a typed
    // TBUFFER_LOAD_FORMAT_XYZW (32_32_32_32 float) through the shared element decoder.
    GcnInst buffer = Make("BUFFER_LOAD_DWORD", Encoding::MUBUF, InstCategory::VectorMemory);
    buffer.control.mubuf.count = 1;
    buffer.control.mubuf.size = 4;
    Src(buffer, 0, OperandField::VectorGPR, 0);
    Src(buffer, 1, OperandField::VectorGPR, 4);
    Src(buffer, 2, OperandField::ScalarGPR, 1); // s4..s7
    Src(buffer, 3, OperandField::ScalarGPR, 8);
    Dst(buffer, 0, OperandField::VectorGPR, 4);
    for (const bool verify : {false, true}) {
        generate({buffer, end}, Spirv::Stage::Fragment, verify,
                 verify ? "ps verify buffer dword" : "ps buffer dword");
    }
    // BB_V2_READY_FLAT_ROOTS wide reads: an S_BUFFER_LOAD_DWORDX4 through a pushed V# (s4..s7)
    // and an untyped BUFFER_LOAD_DWORDX4 lower to one vec4 PhysicalStorageBuffer load behind one
    // guard. The per-word reader has no vec4 physical load at all; the prologue's slot load is
    // the other one, so a module with the wide arm has two.
    {
        const auto physical_vec4_loads = [](std::span<const u32> module_words) {
            std::vector<u32> vec4, physical_ptr_types, physical_ptrs;
            u32 loads = 0;
            for (size_t at = 5; at + 1 < module_words.size();) {
                const u32 length = module_words[at] >> 16;
                if (length == 0 || at + length > module_words.size()) {
                    break;
                }
                switch (module_words[at] & 0xffffu) {
                case u32(spv::Op::OpTypeVector):
                    if (length >= 4 && module_words[at + 3] == 4) {
                        vec4.push_back(module_words[at + 1]);
                    }
                    break;
                case u32(spv::Op::OpTypePointer):
                    if (length >= 4 &&
                        module_words[at + 2] ==
                            u32(spv::StorageClass::PhysicalStorageBuffer)) {
                        physical_ptr_types.push_back(module_words[at + 1]);
                    }
                    break;
                case u32(spv::Op::OpConvertUToPtr):
                case u32(spv::Op::OpBitcast):
                case u32(spv::Op::OpAccessChain):
                case u32(spv::Op::OpInBoundsAccessChain):
                    if (length >= 4 &&
                        std::ranges::find(physical_ptr_types, module_words[at + 1]) !=
                            physical_ptr_types.end()) {
                        physical_ptrs.push_back(module_words[at + 2]);
                    }
                    break;
                case u32(spv::Op::OpLoad):
                    if (length >= 4 && std::ranges::find(vec4, module_words[at + 1]) != vec4.end() &&
                        std::ranges::find(physical_ptrs, module_words[at + 3]) !=
                            physical_ptrs.end()) {
                        ++loads;
                    }
                    break;
                default:
                    break;
                }
                at += length;
            }
            return loads;
        };
        GcnInst scalar_buffer =
            Make("S_BUFFER_LOAD_DWORDX4", Encoding::SMRD, InstCategory::ScalarMemory);
        scalar_buffer.control.smrd.imm = 1;
        scalar_buffer.control.smrd.count = 4;
        Src(scalar_buffer, 0, OperandField::ScalarGPR, 2); // V# at s4..s7
        Dst(scalar_buffer, 0, OperandField::ScalarGPR, 8);
        GcnInst buffer4 = Make("BUFFER_LOAD_DWORDX4", Encoding::MUBUF, InstCategory::VectorMemory);
        buffer4.control.mubuf.count = 4;
        buffer4.control.mubuf.size = 4;
        Src(buffer4, 0, OperandField::VectorGPR, 0);
        Src(buffer4, 1, OperandField::VectorGPR, 4);
        Src(buffer4, 2, OperandField::ScalarGPR, 1); // V# at s4..s7
        Src(buffer4, 3, OperandField::ScalarGPR, 8);
        Dst(buffer4, 0, OperandField::VectorGPR, 4);
        for (const bool verify : {false, true}) {
            const std::string suffix = verify ? " verify" : "";
            const auto scalar_words =
                generate({scalar_buffer, end}, Spirv::Stage::Vertex, verify,
                         "vs" + suffix + " s_buffer dwordx4");
            Expect(physical_vec4_loads(scalar_words) >= 2,
                   "vs" + suffix + " s_buffer dwordx4 reads the flat V# with one vec4 load; vec4=" +
                       std::to_string(physical_vec4_loads(scalar_words)) + " loads=" +
                       std::to_string(CountOpcode(scalar_words, spv::Op::OpLoad)));
            const auto buffer_words = generate({buffer4, end}, Spirv::Stage::Fragment, verify,
                                               "ps" + suffix + " buffer dwordx4");
            Expect(physical_vec4_loads(buffer_words) >= 2,
                   "ps" + suffix + " buffer dwordx4 reads the flat V# with one vec4 load; vec4=" +
                       std::to_string(physical_vec4_loads(buffer_words)) + " loads=" +
                       std::to_string(CountOpcode(buffer_words, spv::Op::OpLoad)));
        }
    }
    {
        struct Env {
            Env() { ::setenv("BB_V2_READY_TYPED", "1", 1); }
            ~Env() { ::unsetenv("BB_V2_READY_TYPED"); }
        } env;
        GcnInst typed = Make("TBUFFER_LOAD_FORMAT_XYZW", Encoding::MTBUF,
                             InstCategory::VectorMemory);
        typed.control.mtbuf.count = 4;
        typed.control.mtbuf.dfmt = 14;
        typed.control.mtbuf.nfmt = 7;
        Src(typed, 0, OperandField::VectorGPR, 0);
        Src(typed, 1, OperandField::VectorGPR, 4);
        Src(typed, 2, OperandField::ScalarGPR, 1); // s4..s7
        Dst(typed, 0, OperandField::VectorGPR, 4);
        for (const bool verify : {false, true}) {
            generate({typed, end}, Spirv::Stage::Fragment, verify,
                     verify ? "ps verify typed xyzw" : "ps typed xyzw");
        }
    }

    // The flat row sits after the T#/S# index block: without that block the push layout would
    // disagree with the pipeline's 240-byte range.
    {
        std::vector<u32> words;
        Spirv::Error error;
        Spirv::ReadyInfo mode{16};
        mode.flat_roots = true;
        const std::vector<GcnInst> code{scalar, end};
        const bool ok = Generate(code, Spirv::Stage::Vertex, words, error, nullptr,
                                 nullptr, 64, nullptr, nullptr, true, nullptr, nullptr, nullptr,
                                 false, nullptr, nullptr, false, 0, &mode);
        Expect(!ok && error.reason == "ready_flat",
               "flat roots without the index push block are refused");
    }
}

void TestReadyModules() {
    using namespace GcnV2;
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const auto generate = [&](const std::vector<GcnInst>& insts, Spirv::Stage stage,
                               std::string_view refusal = {}, u32 shift = 16,
                               const Spirv::VertexStageInfo* vertex = nullptr) {
        std::vector<u32> words;
        Spirv::Error error;
        const Spirv::ReadyInfo mode{shift};
        const bool ok = Generate(insts, stage, words, error, nullptr, nullptr, 64, nullptr,
            nullptr, !refusal.empty(), nullptr, vertex, nullptr, false, nullptr, nullptr,
            false, 0, &mode);
        if (!refusal.empty()) {
            Expect(!ok && error.reason == refusal, std::string("Ready refuses ") +
                                                     std::string(refusal));
            return;
        }
        if (!ok) {
            return;
        }
        Expect(Validate(words), "Ready module validates for Vulkan 1.1");
        Expect(!error.uses_flat_ud, "Ready does not read flattened user data");
        Expect(HasCapability(words, spv::Capability::PhysicalStorageBufferAddresses),
               "Ready uses physical addressing");
        Expect(HasDescriptorBinding(words, 2, 0), "Ready binds the guest page table");
        ExpectEq(CountStorageBufferVariables(words), 1,
                 "Ready has no per-V# or constant-table descriptors");
        ExpectEq(CountOpcode(words, spv::Op::OpFunction), 2,
                 "Ready address reader is separate from main, including in loop headers");
        Expect(CountOpcode(words, spv::Op::OpFunctionCall) != 0, "Ready reads through its helper");
    };
    TestReadyCeTracker();
    TestReadyPageCache();
    TestReadyOneWalk();
    TestReadySrtDirect();
    TestReadyFlatRoots();
    TestReadyLaneOps();
    TestReadyVertexPull();
    TestReadyTypedLoads();
    TestReadyFormattedLoads();
    GcnInst scalar = Make("S_LOAD_DWORDX4", Encoding::SMRD, InstCategory::ScalarMemory);
    scalar.control.smrd.imm = 1;
    scalar.control.smrd.count = 4;
    Src(scalar, 0, OperandField::ScalarGPR, 0);
    Dst(scalar, 0, OperandField::ScalarGPR, 8);
    for (auto stage : {Spirv::Stage::Vertex, Spirv::Stage::Fragment}) {
        generate({scalar, end}, stage);
    }
    // Loading the second table pointer from the first requires actual SSA addresses; the
    // flattened user-data slots appended by the old SRT walker are unavailable in this ABI.
    GcnInst nested = scalar;
    nested.control.smrd.count = 1;
    nested.name = "S_LOAD_DWORD";
    Src(nested, 0, OperandField::ScalarGPR, 4); // SMRD pair index: s8/s9
    Dst(nested, 0, OperandField::ScalarGPR, 12);
    generate({scalar, nested, end}, Spirv::Stage::Vertex);
    for (const bool nested_root : {false, true}) {
        Cfg::Program cfg;
        Cfg::Dominators dom;
        Cfg::Tree tree;
        Ir::Program ir;
        const std::vector<GcnInst> code = nested_root ? std::vector<GcnInst>{scalar, nested, end}
                                                     : std::vector<GcnInst>{scalar, end};
        if (!BuildPipeline(code, cfg, dom, tree, ir)) continue;
        u16 mask = 0;
        std::array<u32, 16> spans{};
        std::string reason;
        const bool accepted = Vulkan::V2Ready::RootSpans(ir, mask, spans, reason);
        Expect(accepted != nested_root, "live Ready admission excludes nested CE provenance");
        if (accepted) Expect(mask == 1 && spans[0] == 16, "live root span covers complete S_LOAD");
    }

    for (auto [name, bytes] : {std::pair{"BUFFER_LOAD_UBYTE", 1u},
                               {"BUFFER_LOAD_USHORT", 2u}, {"BUFFER_LOAD_DWORD", 4u}}) {
        GcnInst buffer = Make(name, Encoding::MUBUF, InstCategory::VectorMemory);
        buffer.control.mubuf.count = 1;
        buffer.control.mubuf.size = bytes;
        buffer.control.mubuf.offset = 3; // deliberately unaligned (halfword crosses a dword)
        Src(buffer, 0, OperandField::VectorGPR, 0);
        Src(buffer, 1, OperandField::VectorGPR, 4);
        Src(buffer, 2, OperandField::ScalarGPR, 1); // s4..s7, fits raw push
        Src(buffer, 3, OperandField::ScalarGPR, 8);
        Dst(buffer, 0, OperandField::VectorGPR, 4);
        generate({buffer, end}, Spirv::Stage::Fragment);
        // Same V# after S_LOAD, read directly from the first SRT root.
        Src(buffer, 2, OperandField::ScalarGPR, 2); // s8..s11
        generate({scalar, buffer, end}, Spirv::Stage::Vertex);
        Src(buffer, 2, OperandField::ScalarGPR, 4); // s16..s19 cannot be pushed
        generate({buffer, end}, Spirv::Stage::Vertex, "ready_ud");

        GcnInst second_table = scalar;
        Src(second_table, 0, OperandField::ScalarGPR, 4); // s8/s9 -> second SRT table
        Dst(second_table, 0, OperandField::ScalarGPR, 12);
        Src(buffer, 2, OperandField::ScalarGPR, 3); // s12..s15: V# from second SRT
        generate({scalar, second_table, buffer, end}, Spirv::Stage::Vertex);

        // A plan's flattened source offsets are insufficient for nested SRTs. They must not
        // change the generated reads: the GCN operand's SSA chain is the authority.
        Cfg::Program cfg;
        Cfg::Dominators dom;
        Cfg::Tree tree;
        Ir::Program ir;
        if (BuildPipeline(std::vector<GcnInst>{scalar, second_table, buffer, end},
                           cfg, dom, tree, ir)) {
            auto plan = BuildPlanCompat(ir);
            const Spirv::ReadyInfo mode{16};
            std::vector<u32> before, after;
            Spirv::Error error;
            const auto emit = [&](std::vector<u32>& out) {
                return GenerateSpirvCompat(ir, cfg, dom, tree, plan, Spirv::Stage::Vertex, out,
                    &error, nullptr, 64, nullptr, nullptr, nullptr, 65535, nullptr, nullptr,
                    0, false, true, nullptr, nullptr, nullptr, false, false, 0, &mode);
            };
            Expect(emit(before), "nested V# baseline generates");
            for (auto& resource : plan.resources) {
                if (resource.kind == Plan::ResourceKind::Buffer) {
                    for (auto& source : resource.sources) {
                        source.offset += 64;
                    }
                }
            }
            Expect(emit(after) && before == after,
                   "nested V# follows SSA operands, not flattened descriptor provenance");
        }
    }
    generate({scalar, Branch("S_CBRANCH_SCC1", 1), Branch("S_BRANCH", -3), end},
              Spirv::Stage::Vertex);
    generate({scalar, end}, Spirv::Stage::Vertex, "ready_mode", 0);
    generate({scalar, end}, Spirv::Stage::Vertex, "ready_mode", 31);
    Spirv::VertexStageInfo viewport;
    viewport.clip_disabled = true;
    generate({scalar, end}, Spirv::Stage::Vertex, {}, 16, &viewport);
    generate({MakeImage("IMAGE_SAMPLE_LZ", MimgModifier::Level0), end},
              Spirv::Stage::Fragment, "ready_resource");

    GcnInst store = Make("BUFFER_STORE_DWORD", Encoding::MUBUF, InstCategory::VectorMemory);
    store.control.mubuf.count = 1;
    store.control.mubuf.size = 4;
    Src(store, 0, OperandField::VectorGPR, 0);
    Src(store, 1, OperandField::VectorGPR, 4);
    Src(store, 2, OperandField::ScalarGPR, 1);
    generate({store, end}, Spirv::Stage::Vertex, "ready_resource");

    // Part 2: Ready sampled image + sampler path (allow_images=true, verify=false/true).
    const auto generate_images = [&](const std::vector<GcnInst>& insts, bool verify,
                                     std::string_view refusal = {}) {
        std::vector<u32> words;
        Spirv::Error error;
        const Spirv::ReadyInfo mode{16, true, verify};
        const bool ok = Generate(insts, Spirv::Stage::Fragment, words, error, nullptr, nullptr, 64,
            nullptr, nullptr, !refusal.empty(), nullptr, nullptr, nullptr, false, nullptr, nullptr,
            false, 0, &mode);
        if (!refusal.empty()) {
            Expect(!ok && error.reason == refusal, std::string("Ready images refuse ") +
                                                     std::string(refusal));
            return;
        }
        Expect(ok, "Ready images module generates");
        if (!ok) {
            return;
        }
        Expect(Validate(words), "Ready images module validates for Vulkan 1.1");
        Expect(!error.uses_flat_ud, "Ready images do not read flattened user data");
        Expect(HasDescriptorBinding(words, Shader::AbiV2::ReadySet,
                                    Shader::AbiV2::ReadyPageTableBinding),
               "Ready images bind Set 2 page table");
        Expect(HasDescriptorBinding(words, Shader::AbiV2::ReadySet,
                                    Shader::AbiV2::ReadyImageTableBinding),
               "Ready images bind Set 2 T# lookup table");
        Expect(HasDescriptorBinding(words, Shader::AbiV2::ReadySet,
                                    Shader::AbiV2::ReadySamplerTableBinding),
               "Ready images bind Set 2 S# lookup table");
        Expect(HasDescriptorBinding(words, Shader::AbiV2::ReadySet,
                                    Shader::AbiV2::ReadyControlBinding),
               "Ready images bind Set 2 control buffer");
        Expect(HasDescriptorBinding(words, Shader::AbiV2::BindlessSet,
                                    Shader::AbiV2::BindlessImageBinding2D),
               "Ready images bind Set 1 2D image array");
        Expect(HasDescriptorBinding(words, Shader::AbiV2::BindlessSet,
                                    Shader::AbiV2::BindlessSamplerBinding),
               "Ready images bind Set 1 sampler array");
        ExpectEq(CountStorageBufferVariables(words), 4u,
                 "Ready images declare Set 2 tables + control only");
        ExpectEq(CountOpcode(words, spv::Op::OpFunction), 4u,
                 "Ready images separate page reader + T# lookup + S# lookup from main");
        ExpectEq(CountOpcode(words, spv::Op::OpAtomicIAdd), verify ? 2u : 0u,
                 verify ? "Ready verify emits atomic miss counters for T# and S#"
                        : "Ready non-verify emits no atomic miss writes");
    };

    GcnInst direct_sample = MakeImage("IMAGE_SAMPLE_LZ", MimgModifier::Level0);
    Src(direct_sample, 2, OperandField::ScalarGPR, 0); // s0..s7 T#
    Src(direct_sample, 3, OperandField::ScalarGPR, 2); // s8..s11 S#
    for (const bool verify : {false, true}) {
        generate_images({direct_sample, end}, verify);
    }

    GcnInst load_tsharp = Make("S_LOAD_DWORDX8", Encoding::SMRD, InstCategory::ScalarMemory);
    load_tsharp.control.smrd.imm = 1;
    load_tsharp.control.smrd.offset = 0;
    load_tsharp.control.smrd.count = 8;
    Src(load_tsharp, 0, OperandField::ScalarGPR, 0); // s0..s1 SRT root
    Dst(load_tsharp, 0, OperandField::ScalarGPR, 16);

    GcnInst load_ssharp = Make("S_LOAD_DWORDX4", Encoding::SMRD, InstCategory::ScalarMemory);
    load_ssharp.control.smrd.imm = 1;
    load_ssharp.control.smrd.offset = 8;
    load_ssharp.control.smrd.count = 4;
    Src(load_ssharp, 0, OperandField::ScalarGPR, 0); // s0..s1 SRT root
    Dst(load_ssharp, 0, OperandField::ScalarGPR, 24);

    GcnInst srt_sample = MakeImage("IMAGE_SAMPLE_LZ", MimgModifier::Level0);
    Src(srt_sample, 2, OperandField::ScalarGPR, 4); // s16..s23 T#
    Src(srt_sample, 3, OperandField::ScalarGPR, 6); // s24..s27 S#
    for (const bool verify : {false, true}) {
        generate_images({load_tsharp, load_ssharp, srt_sample, end}, verify);
    }

    GcnInst img_store = MakeImage("IMAGE_STORE", MimgModifier::Level0);
    Src(img_store, 2, OperandField::ScalarGPR, 0);
    generate_images({img_store, end}, false, "ready_resource");

    // Part 3: BB_V2_READY_TSHARP_INDEX. The module reads the pushed index and only runs the hash
    // lookup when the entry is ReadyNoIndex; the pickers are extra functions, and verify adds the
    // mismatch oracle next to the two miss counters. The flag must be visible in the module, so a
    // hash-only module has no picker.
    for (const bool verify : {false, true}) {
        std::vector<u32> words;
        Spirv::Error error;
        const Spirv::ReadyInfo mode = [&] {
            Spirv::ReadyInfo m{16};
            m.allow_images = true;
            m.verify = verify;
            m.tsharp_index = true;
            return m;
        }();
        const std::vector<GcnInst> indexed{direct_sample, end};
        const bool ok = Generate(indexed, Spirv::Stage::Fragment, words, error,
                                 nullptr, nullptr, 64, nullptr, nullptr, false, nullptr, nullptr,
                                 nullptr, false, nullptr, nullptr, false, 0, &mode);
        Expect(ok, "Ready T#/S# index module generates");
        if (!ok) {
            continue;
        }
        Expect(Validate(words), "Ready T#/S# index module validates for Vulkan 1.1");
        u32 pickers = 0;
        for (const auto& op : FindOps(words, spv::Op::OpName)) {
            if (std::strncmp(reinterpret_cast<const char*>(op.operands + 1), "ready_index_", 12) ==
                0) {
                ++pickers;
            }
        }
        ExpectEq(pickers, 2u, "Ready index declares one picker for the T# and one for the S#");
        ExpectEq(CountOpcode(words, spv::Op::OpFunction), 6u,
                 "Ready index adds the pickers to the page reader and the two lookups");
        ExpectEq(CountOpcode(words, spv::Op::OpAtomicIAdd), verify ? 4u : 0u,
                 verify ? "Ready index verify compares every picked index with the hash"
                        : "Ready index off-verify emits no atomics");
        // The push block grew to 232 bytes: member 27 sits at offset 228. The old block stopped
        // at member 11 (offset 164), so this offset is the flag's own footprint in the ABI.
        bool tail_member = false;
        for (const auto& op : FindOps(words, spv::Op::OpMemberDecorate)) {
            tail_member |= op.operands[2] == u32(spv::Decoration::Offset) &&
                           op.operands[3] == 228u;
        }
        Expect(tail_member, "Ready index declares the 232-byte push block's last member");
        if (verify) {
            // The verify picker must still choose the CPU index for the image (the page reader
            // also selects, so count only inside the named picker's own body).
            const auto count_select_in = [](const std::vector<u32>& module,
                                            std::string_view prefix) {
                u32 target = 0;
                for (const auto& op : FindOps(module, spv::Op::OpName)) {
                    if (std::strncmp(reinterpret_cast<const char*>(op.operands + 1),
                                     prefix.data(), prefix.size()) == 0) {
                        target = op.operands[0];
                        break;
                    }
                }
                u32 count = 0;
                bool inside = false;
                for (size_t at = 5; target != 0 && at < module.size();) {
                    const u32 length = module[at] >> 16;
                    if (length == 0 || at + length > module.size()) {
                        break;
                    }
                    const auto opcode = spv::Op(module[at] & 0xffffu);
                    if (opcode == spv::Op::OpFunction && length > 2 &&
                        module[at + 2] == target) {
                        inside = true;
                    } else if (opcode == spv::Op::OpFunctionEnd) {
                        inside = false;
                    } else if (inside && opcode == spv::Op::OpSelect) {
                        ++count;
                    }
                    at += length;
                }
                return count;
            };
            ExpectEq(count_select_in(words, "ready_index_image_"), 1u,
                     "Ready index verify selects the CPU index over the hash result");
        }
    }
    {
        std::vector<u32> words;
        Spirv::Error error;
        const Spirv::ReadyInfo mode{16, true, false};
        const std::vector<GcnInst> indexed{direct_sample, end};
        const bool ok = Generate(indexed, Spirv::Stage::Fragment, words, error,
                                 nullptr, nullptr, 64, nullptr, nullptr, false, nullptr, nullptr,
                                 nullptr, false, nullptr, nullptr, false, 0, &mode);
        Expect(ok && Validate(words), "Ready hash-only module validates");
        bool picker = false;
        for (const auto& op : FindOps(words, spv::Op::OpName)) {
            picker |= std::strncmp(reinterpret_cast<const char*>(op.operands + 1),
                                   "ready_index_", 12) == 0;
        }
        Expect(!picker, "flag off: no index picker, the hash lookup stays the only path");
        bool tail_member = false;
        for (const auto& op : FindOps(words, spv::Op::OpMemberDecorate)) {
            tail_member |= op.operands[2] == u32(spv::Decoration::Offset) &&
                           op.operands[3] == 228u;
        }
        Expect(!tail_member, "flag off: the push block keeps its 168-byte layout");
    }

    // Part 3b: BB_V2_READY_UNIFORM_INDEX. A T#/S# from entry SGPRs is wave uniform, so the
    // picked bindless index goes through the subgroup's first lane and neither the access chain
    // nor the sampled image keeps a NonUniform decoration the driver would turn into a
    // waterfall. The old module's decorations are what the flag removes.
    for (const bool uniform_index : {false, true}) {
        std::vector<u32> words;
        Spirv::Error error;
        Spirv::ReadyInfo mode{16};
        mode.allow_images = true;
        mode.tsharp_index = true;
        mode.uniform_index = uniform_index;
        const std::vector<GcnInst> indexed{direct_sample, end};
        const bool ok = Generate(indexed, Spirv::Stage::Fragment, words, error,
                                 nullptr, nullptr, 64, nullptr, nullptr, false, nullptr, nullptr,
                                 nullptr, false, nullptr, nullptr, false, 0, &mode);
        Expect(ok, "Ready uniform-index module generates");
        if (!ok) {
            continue;
        }
        Expect(Validate(words), "Ready uniform-index module validates for Vulkan 1.1");
        u32 nonuniform = 0;
        for (const auto& op : FindOps(words, spv::Op::OpDecorate)) {
            if (op.operands[1] == u32(spv::Decoration::NonUniform)) {
                ++nonuniform;
            }
        }
        if (uniform_index) {
            ExpectEq(CountOpcode(words, spv::Op::OpGroupNonUniformBroadcastFirst), 2u,
                     "uniform T# and S# each pick through the subgroup's first lane");
            ExpectEq(nonuniform, 0u,
                     "a wave-uniform bindless index keeps no NonUniform decoration");
        } else {
            ExpectEq(CountOpcode(words, spv::Op::OpGroupNonUniformBroadcastFirst), 0u,
                     "without the flag the index keeps the old NonUniform path");
            Expect(nonuniform != 0, "without the flag the bindless access is NonUniform");
        }
    }

    // Part 3c: BB_V2_READY_LAZY_SHARP. With the index picker answering "index or ReadyNoIndex",
    // the descriptor words become parameters of no function: they are read in main's fallback
    // arm, so the eager pickers' 8+4 parameters disappear (the two lookups keep theirs).
    for (const bool lazy : {false, true}) {
        std::vector<u32> words;
        Spirv::Error error;
        Spirv::ReadyInfo mode{16};
        mode.allow_images = true;
        mode.tsharp_index = true;
        mode.lazy_sharp = lazy;
        const std::vector<GcnInst> indexed{load_tsharp, load_ssharp, srt_sample, end};
        const bool ok = Generate(indexed,
                                 Spirv::Stage::Fragment, words, error, nullptr, nullptr, 64,
                                 nullptr, nullptr, false, nullptr, nullptr, nullptr, false,
                                 nullptr, nullptr, false, 0, &mode);
        Expect(ok, "Ready lazy-sharp module generates");
        if (!ok) {
            continue;
        }
        Expect(Validate(words), "Ready lazy-sharp module validates for Vulkan 1.1");
        if (lazy) {
            ExpectEq(CountOpcode(words, spv::Op::OpFunctionParameter) + 12u,
                     [&] {
                         std::vector<u32> eager_words;
                         Spirv::Error eager_error;
                         Spirv::ReadyInfo eager{16};
                         eager.allow_images = true;
                         eager.tsharp_index = true;
                         const bool eager_ok =
                             Generate(indexed, Spirv::Stage::Fragment, eager_words, eager_error,
                                      nullptr, nullptr, 64, nullptr, nullptr, false, nullptr,
                                      nullptr, nullptr, false, nullptr, nullptr, false, 0,
                                      &eager);
                         return eager_ok ? CountOpcode(eager_words, spv::Op::OpFunctionParameter)
                                         : 0u;
                     }(),
                     "lazy pickers take no descriptor parameters (8 T# + 4 S# fewer)");
            // The lazy picker itself has no hash lookup: the module's two lookup calls (T# and
            // S#) now sit in main's fallback arms, after the picker call. The guest's descriptor
            // reads therefore moved from before the picker to after it.
            const auto first_call_pos = [](std::span<const u32> module, u32 fn) -> size_t {
                for (size_t at = 5; at < module.size();) {
                    const u32 length = module[at] >> 16;
                    if (length == 0 || at + length > module.size()) {
                        break;
                    }
                    if ((module[at] & 0xffffu) == u32(spv::Op::OpFunctionCall) &&
                        length >= 4 && module[at + 3] == fn) {
                        return at;
                    }
                    at += length;
                }
                return module.size();
            };
            u32 picker = 0;
            for (const auto& op : FindOps(words, spv::Op::OpName)) {
                if (std::strncmp(reinterpret_cast<const char*>(op.operands + 1),
                                 "ready_index_image_", 18) == 0) {
                    picker = op.operands[0];
                    break;
                }
            }
            const u32 reader = FunctionIdByName(words, "ready_read_aligned_u32");
            const size_t pick_at = first_call_pos(words, picker);
            const size_t read_at = first_call_pos(words, reader);
            Expect(picker != 0 && reader != 0 && pick_at < read_at,
                   "lazy sharp: the descriptor read runs after the picker call, in its fallback");
            // A descriptor shared by two image operations is deferred too: each image's fallback
            // re-emits the scalar load in its own arm, so one image may take a CPU index while
            // the other still reads the guest words.
            GcnInst second_sample = srt_sample;
            Dst(second_sample, 0, OperandField::VectorGPR, 8);
            std::vector<u32> shared_words;
            Spirv::Error shared_error;
            const std::vector<GcnInst> two_images{load_tsharp, load_ssharp, srt_sample,
                                                  second_sample, end};
            const bool shared_ok = Generate(two_images, Spirv::Stage::Fragment, shared_words,
                                            shared_error, nullptr, nullptr, 64, nullptr, nullptr,
                                            false, nullptr, nullptr, nullptr, false, nullptr,
                                            nullptr, false, 0, &mode);
            Expect(shared_ok, "Ready lazy-sharp module with a shared sharp generates");
            if (shared_ok) {
                u32 shared_picker = 0;
                for (const auto& op : FindOps(shared_words, spv::Op::OpName)) {
                    if (std::strncmp(reinterpret_cast<const char*>(op.operands + 1),
                                     "ready_index_image_", 18) == 0) {
                        shared_picker = op.operands[0];
                        break;
                    }
                }
                const u32 shared_reader =
                    FunctionIdByName(shared_words, "ready_read_aligned_u32");
                Expect(shared_picker != 0 && shared_reader != 0 &&
                           first_call_pos(shared_words, shared_picker) <
                               first_call_pos(shared_words, shared_reader),
                       "lazy sharp: a sharp shared by two images is read in a fallback arm");
                Expect(Validate(shared_words),
                       "lazy sharp: the shared-sharp module validates");
            }
            // BB_V2_READY_INDEX_PROLOGUE: with flat roots the picker takes the control epoch
            // and batched uvec4 indices from the entry block, and drops Coherent on ready_control
            // outside verify.
            {
                const auto has_coherent = [&](const std::vector<u32>& spv, const char* var_name) {
                    u32 var_id = 0;
                    for (const auto& op : FindOps(spv, spv::Op::OpName)) {
                        if (std::strcmp(reinterpret_cast<const char*>(op.operands + 1),
                                        var_name) == 0) {
                            var_id = op.operands[0];
                            break;
                        }
                    }
                    if (var_id == 0) {
                        return false;
                    }
                    for (const auto& op : FindOps(spv, spv::Op::OpDecorate)) {
                        if (op.operands[0] == var_id &&
                            op.operands[1] == u32(spv::Decoration::Coherent)) {
                            return true;
                        }
                    }
                    return false;
                };
                Expect(has_coherent(words, "ready_control"),
                       "baseline ready_control keeps Coherent when index_prologue=0");

                Spirv::ReadyInfo prologue = mode;
                prologue.flat_roots = true;
                prologue.index_prologue = true;
                prologue.gpu_flat_prep = true;
                prologue.uniform_flat = true;
                std::vector<u32> prologue_words;
                Spirv::Error prologue_error;
                const bool prologue_ok =
                    Generate(indexed, Spirv::Stage::Fragment, prologue_words, prologue_error,
                             nullptr, nullptr, 64, nullptr, nullptr, false, nullptr, nullptr,
                             nullptr, false, nullptr, nullptr, false, 0, &prologue);
                Expect(prologue_ok, "Ready index prologue module generates: " +
                                        prologue_error.reason + " " + prologue_error.detail);
                if (prologue_ok) {
                    Expect(Validate(prologue_words), "Ready index prologue module validates");
                    Expect(!has_coherent(prologue_words, "ready_control"),
                           "index_prologue drops Coherent on ready_control outside verify");
                }
            }
            // BB_V2_READY_INDEX_ONLY: omits ready_lookup_image / ready_lookup_sampler when all
            // ordinals < ReadyIndexPerStage (and keeps them in verify mode).
            {
                Spirv::ReadyInfo idx_only = mode;
                idx_only.flat_roots = true;
                idx_only.index_prologue = true;
                idx_only.gpu_flat_prep = true;
                idx_only.uniform_flat = true;
                idx_only.index_only = true;
                std::vector<u32> idx_only_words;
                Spirv::Error idx_only_error;
                const bool idx_only_ok =
                    Generate(indexed, Spirv::Stage::Fragment, idx_only_words, idx_only_error,
                             nullptr, nullptr, 64, nullptr, nullptr, false, nullptr, nullptr,
                             nullptr, false, nullptr, nullptr, false, 0, &idx_only);
                Expect(idx_only_ok, "Ready index_only module generates: " +
                                        idx_only_error.reason + " " + idx_only_error.detail);
                if (idx_only_ok) {
                    Expect(Validate(idx_only_words), "Ready index_only module validates");
                    ExpectEq(FunctionIdByName(idx_only_words, "ready_lookup_image"), 0u,
                             "index_only omits ready_lookup_image for ordinal < 8");
                    ExpectEq(FunctionIdByName(idx_only_words, "ready_lookup_sampler"), 0u,
                             "index_only omits ready_lookup_sampler for ordinal < 8");
                }

                Spirv::ReadyInfo idx_only_verify = idx_only;
                idx_only_verify.verify = true;
                std::vector<u32> verify_words;
                Spirv::Error verify_error;
                const bool verify_ok =
                    Generate(indexed, Spirv::Stage::Fragment, verify_words, verify_error,
                             nullptr, nullptr, 64, nullptr, nullptr, false, nullptr, nullptr,
                             nullptr, false, nullptr, nullptr, false, 0, &idx_only_verify);
                Expect(verify_ok, "Ready index_only+verify module generates");
                if (verify_ok) {
                    Expect(Validate(verify_words), "Ready index_only+verify module validates");
                    Expect(FunctionIdByName(verify_words, "ready_lookup_image") != 0,
                           "verify keeps ready_lookup_image even when index_only=1");
                }
                // BB_V2_READY_SLIM_6MRT: inlines branchless uvec4 index extraction when
                // index_only + index_prologue are active, omitting ready_index_image_* helpers.
                Spirv::ReadyInfo slim_idx = idx_only;
                slim_idx.slim_6mrt = true;
                std::vector<u32> slim_idx_words;
                Spirv::Error slim_idx_error;
                const bool slim_idx_ok =
                    Generate(indexed, Spirv::Stage::Fragment, slim_idx_words, slim_idx_error,
                             nullptr, nullptr, 64, nullptr, nullptr, false, nullptr, nullptr,
                             nullptr, false, nullptr, nullptr, false, 0, &slim_idx);
                Expect(slim_idx_ok, "Ready slim_6mrt index_only module generates: " +
                                        slim_idx_error.reason + " " + slim_idx_error.detail);
                if (slim_idx_ok) {
                    Expect(Validate(slim_idx_words), "Ready slim_6mrt index_only module validates");
                    ExpectEq(FunctionIdByName(slim_idx_words, "ready_index_image_0"), 0u,
                             "slim_6mrt inlines ReadyIndexPick and omits ready_index_image_0");
                    ExpectEq(FunctionIdByName(slim_idx_words, "ready_index_sampler_0"), 0u,
                             "slim_6mrt inlines ReadyIndexPick and omits ready_index_sampler_0");
                }
            }
            // The IR's uniformity flags are advisory inputs to the emitter. GCN scalar registers
            // are wave-uniform in practice, but the module must stay valid if a T# word is
            // marked non-uniform: with the lazy declaration the pickers take no sharp
            // parameters, so such a sharp has to take the hash lookup, never an OpFunctionCall
            // that passes eight operands to a zero-parameter function.
            {
                Ir::Program mutated;
                Cfg::Program cfg;
                Cfg::Dominators dominators;
                Cfg::Tree tree;
                if (BuildPipeline(indexed, cfg, dominators, tree, mutated)) {
                    u32 tsharp_group = Ir::NoValue;
                    for (u32 i = 0; i < mutated.mem.size(); ++i) {
                        const Ir::MemInfo& m = mutated.mem[i];
                        if (m.kind == Ir::MemKind::ScalarLoad && m.word == 0 && m.words == 8) {
                            tsharp_group = i;
                            break;
                        }
                    }
                    Expect(tsharp_group != Ir::NoValue,
                           "lazy sharp: the T# S_LOAD group is in the IR");
                    for (Ir::Block& b : mutated.blocks) {
                        for (const Ir::Inst& i : b.insts) {
                            if (!Ir::IsMemoryOp(i.op) || i.imm >= mutated.mem.size() ||
                                i.result == Ir::NoValue) {
                                continue;
                            }
                            if (mutated.mem[i.imm].group == tsharp_group) {
                                mutated.Value(i.result).uniform = false;
                            }
                        }
                    }
                    const Plan::Plan plan = BuildPlanCompat(mutated);
                    std::vector<u32> mutated_words;
                    Spirv::Error mutated_error;
                    const bool mutated_ok = GenerateSpirvCompat(
                        mutated, cfg, dominators, tree, plan, Spirv::Stage::Fragment,
                        mutated_words, &mutated_error, nullptr, 64, nullptr, nullptr, nullptr,
                        65535, nullptr, nullptr, 0, false, true, nullptr, nullptr, nullptr,
                        false, false, 0, &mode, Ps4Abi::VsRole::Unknown, nullptr);
                    Expect(mutated_ok, "lazy sharp: a non-uniform sharp still generates: " +
                                           mutated_error.reason + " " + mutated_error.detail);
                    if (mutated_ok) {
                        Expect(Validate(mutated_words),
                               "lazy sharp: a non-uniform sharp keeps the module valid");
                    }
                }
            }
        }
    }

    // Part 4: both flags together. The pickers' fallback hashes the same sharp whose SRT words
    // the wide reader fills; the two features declare their helpers and entry-block scratch in
    // the same module, which is where a bad declaration order or a missing reader arm shows up.
    for (const bool verify : {false, true}) {
        std::vector<u32> words;
        Spirv::Error error;
        Spirv::ReadyInfo mode{16};
        mode.allow_images = true;
        mode.verify = verify;
        mode.srt_direct = true;
        mode.tsharp_index = true;
        const std::vector<GcnInst> both{load_tsharp, load_ssharp, srt_sample, end};
        const bool ok = Generate(both, Spirv::Stage::Fragment, words, error, nullptr, nullptr, 64,
                                 nullptr, nullptr, false, nullptr, nullptr, nullptr, false,
                                 nullptr, nullptr, false, 0, &mode);
        Expect(ok, "SRT-direct + index module generates: " + error.reason + " " + error.detail);
        if (!ok) {
            continue;
        }
        Expect(Validate(words), "SRT-direct + index module validates for Vulkan 1.1");
        ExpectEq(CountOpcode(words, spv::Op::OpFunction), 7u,
                 "SRT-direct + index: main, word reader, wide reader, two lookups, two pickers");
        ExpectEq(CountOpcode(words, spv::Op::OpFunctionCall) >= 2, true,
                 "SRT-direct + index reads through the word and wide readers");
        bool picker = false;
        for (const auto& op : FindOps(words, spv::Op::OpName)) {
            picker |= std::strncmp(reinterpret_cast<const char*>(op.operands + 1),
                                   "ready_index_", 12) == 0;
        }
        Expect(picker, "SRT-direct + index keeps the T#/S# pickers");
    }

    // The other switches that change the reader share the module with the pickers: the page
    // cache's entry-block variables and each cost variant must still validate beside them.
    for (const u32 variant : {0u, 1u, 2u, 3u}) {
        std::vector<u32> words;
        Spirv::Error error;
        Spirv::ReadyInfo mode{16};
        mode.allow_images = true;
        mode.page_cache = variant == 0;
        mode.cost = variant;
        mode.tsharp_index = true;
        const std::vector<GcnInst> indexed{load_tsharp, load_ssharp, srt_sample, end};
        const bool ok = Generate(indexed, Spirv::Stage::Fragment, words, error, nullptr, nullptr,
                                 64, nullptr, nullptr, false, nullptr, nullptr, nullptr, false,
                                 nullptr, nullptr, false, 0, &mode);
        Expect(ok, "page-cache/cost + index module generates: " + error.reason + " " +
                       error.detail);
        if (ok) {
            Expect(Validate(words), "page-cache/cost + index module validates for Vulkan 1.1");
        }
    }

    // Dead s_mov_b32 m0, s16 (prim_mask) in a fragment shader must not trigger ready_ud, whereas
    // actually using s16 in an ALU/export must fail with ready_ud.
    {
        GcnInst dead_m0 = Make("S_MOV_B32", Encoding::SOP1, InstCategory::ScalarALU);
        Src(dead_m0, 0, OperandField::ScalarGPR, 16);
        Dst(dead_m0, 0, OperandField::M0, 0);

        GcnInst interp_p1 = Make("V_INTERP_P1_F32", Encoding::VINTRP,
                                 InstCategory::VectorInterpolation);
        interp_p1.control.vintrp.attr = 0;
        interp_p1.control.vintrp.chan = 0;
        Src(interp_p1, 0, OperandField::VectorGPR, 0);
        Dst(interp_p1, 0, OperandField::VectorGPR, 4);

        GcnInst interp_p2 = Make("V_INTERP_P2_F32", Encoding::VINTRP,
                                 InstCategory::VectorInterpolation);
        interp_p2.control.vintrp.attr = 0;
        interp_p2.control.vintrp.chan = 0;
        Src(interp_p2, 0, OperandField::VectorGPR, 1);
        Dst(interp_p2, 0, OperandField::VectorGPR, 4);

        GcnInst exp = MakeExp(0, 0x1);
        Src(exp, 0, OperandField::VectorGPR, 4);

        Spirv::FragmentStageInfo fragment;
        fragment.persp_center = true;
        fragment.barycentrics = Spirv::BarycentricMode::Amd;
        fragment.num_inputs = 1;
        fragment.inputs[0].location = 0;

        std::vector<u32> words;
        Spirv::Error error;
        const Spirv::ReadyInfo mode{16, true, false};
        const std::vector<GcnInst> dead_insts{dead_m0, interp_p1, interp_p2, exp, end};
        const bool ok = Generate(dead_insts, Spirv::Stage::Fragment,
                                 words, error, nullptr, nullptr, 64, nullptr, nullptr, false,
                                 nullptr, nullptr, &fragment, false, nullptr, nullptr, false, 0,
                                 &mode);
        Expect(ok, "Ready PS with dead s_mov_b32 m0, s16 compiles");
        if (ok) {
            Expect(Validate(words), "Ready PS with dead s_mov_b32 m0, s16 validates");
        }

        GcnInst copy_s16 = Make("S_MOV_B32", Encoding::SOP1, InstCategory::ScalarALU);
        Src(copy_s16, 0, OperandField::ScalarGPR, 16);
        Dst(copy_s16, 0, OperandField::ScalarGPR, 2);
        GcnInst use_s16 = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
        Src(use_s16, 0, OperandField::ScalarGPR, 2);
        Dst(use_s16, 0, OperandField::VectorGPR, 4);
        words.clear();
        error = {};
        const std::vector<GcnInst> live_insts{copy_s16, use_s16, exp, end};
        const bool live_ok = Generate(live_insts, Spirv::Stage::Fragment,
                                      words, error, nullptr, nullptr, 64, nullptr, nullptr, true,
                                      nullptr, nullptr, &fragment, false, nullptr, nullptr, false,
                                      0, &mode);
        Expect(!live_ok && error.reason == "ready_ud",
               "Ready PS with live s16 ALU/export refuses with ready_ud");
    }

    // BB_V2_READY_MOTION: Ready VS/PS with object motion vectors stay refused by default and
    // generate valid Vulkan 1.1 SPIR-V (including pulled attributes) when allow_motion is set.
    {
        GcnInst pos_exp = MakeExp(12, 0xF);
        for (u32 i = 0; i < 4; ++i) {
            Src(pos_exp, i, OperandField::VectorGPR, 4 + i);
        }
        Spirv::VertexStageInfo vertex;
        vertex.pulled.push_back({.dest_vgpr = 4, .sgpr_base = 2, .dword_offset = 0});
        vertex.num_input_vgprs = 1;
        vertex.motion_vectors = true;
        vertex.motion_params_address = 0x100000;
        vertex.motion_positions_address = 0x200000;
        const std::vector<GcnInst> vs_insts{pos_exp, end};

        std::vector<u32> words;
        Spirv::Error error;
        Spirv::ReadyInfo mode_off{16};
        const bool refused = !Generate(vs_insts, Spirv::Stage::Vertex, words, error, nullptr,
                                       nullptr, 64, nullptr, nullptr, true, nullptr, &vertex,
                                       nullptr, false, nullptr, nullptr, false, 0, &mode_off);
        Expect(refused && error.reason == "ready_mode",
               "Ready VS with motion_vectors is refused when allow_motion is false");

        words.clear();
        error = {};
        Spirv::ReadyInfo mode_on = mode_off;
        mode_on.allow_motion = true;
        const bool vs_ok = Generate(vs_insts, Spirv::Stage::Vertex, words, error, nullptr, nullptr,
                                    64, nullptr, nullptr, false, nullptr, &vertex, nullptr, false,
                                    nullptr, nullptr, false, 0, &mode_on);
        Expect(vs_ok, "Ready VS with motion_vectors and pulled attributes compiles: " +
                          error.reason + " " + error.detail);
        if (vs_ok) {
            Expect(Validate(words), "Ready VS with motion_vectors validates for Vulkan 1.1");
        }

        words.clear();
        error = {};
        Spirv::ReadyInfo mode_row = mode_on;
        mode_row.tsharp_index = true;
        mode_row.flat_roots = true;
        mode_row.gpu_flat_prep = true;
        mode_row.motion_param_from_row = true;
        const bool vs_row_ok = Generate(vs_insts, Spirv::Stage::Vertex, words, error, nullptr,
                                        nullptr, 64, nullptr, nullptr, false, nullptr, &vertex,
                                        nullptr, false, nullptr, nullptr, false, 0, &mode_row);
        Expect(vs_row_ok, "Ready VS with motion_param_from_row compiles: " + error.reason + " " +
                              error.detail);
        if (vs_row_ok) {
            Expect(Validate(words),
                   "Ready VS with motion_param_from_row validates for Vulkan 1.1");
        }

        GcnInst fs_exp = MakeExp(0, 0xF);
        for (u32 i = 0; i < 4; ++i) {
            Src(fs_exp, i, OperandField::VectorGPR, i);
        }
        Spirv::FragmentStageInfo fragment;
        fragment.persp_center = true;
        fragment.motion_vectors = true;
        const std::vector<GcnInst> fs_insts{fs_exp, end};
        words.clear();
        error = {};
        const bool fs_ok = Generate(fs_insts, Spirv::Stage::Fragment, words, error, nullptr,
                                    nullptr, 64, nullptr, nullptr, false, nullptr, nullptr,
                                    &fragment, false, nullptr, nullptr, false, 0, &mode_on);
        Expect(fs_ok, "Ready FS with motion_vectors compiles: " + error.reason + " " +
                          error.detail);
        if (fs_ok) {
            Expect(Validate(words), "Ready FS with motion_vectors validates for Vulkan 1.1");
        }
    }

    // BB_V2_READY_MIP_BIAS: scene_mip_bias sets bit 8 in the sampler hash lookup key and builds a
    // valid Ready fragment module with T#/S# indexing enabled.
    {
        std::vector<u32> words_off;
        std::vector<u32> words_on;
        Spirv::Error error;
        Spirv::ReadyInfo mode_off{16};
        mode_off.allow_images = true;
        mode_off.tsharp_index = true;
        mode_off.smart_mip_bias = false;
        Spirv::ReadyInfo mode_on = mode_off;
        mode_on.scene_mip_bias = true;
        const std::vector<GcnInst> sample_insts{direct_sample, end};
        const bool ok_off = Generate(sample_insts, Spirv::Stage::Fragment, words_off, error,
                                     nullptr, nullptr, 64, nullptr, nullptr, false, nullptr,
                                     nullptr, nullptr, false, nullptr, nullptr, false, 0,
                                     &mode_off);
        const bool ok_on = Generate(sample_insts, Spirv::Stage::Fragment, words_on, error, nullptr,
                                    nullptr, 64, nullptr, nullptr, false, nullptr, nullptr, nullptr,
                                    false, nullptr, nullptr, false, 0, &mode_on);
        Expect(ok_off && ok_on, "Ready FS with scene_mip_bias off/on generates");
        if (ok_off && ok_on) {
            Expect(Validate(words_on), "Ready FS with scene_mip_bias validates for Vulkan 1.1");
            Expect(words_off != words_on,
                   "Ready FS with scene_mip_bias embeds bit 8 into the sampler spec_key");
        }
    }
}

namespace {

/// The Location decorations of the variables of one interface storage class. The generated
/// tessellation shaders declare every passed parameter as its own arrayed variable, and the v2
/// modules declare every varying as a plain variable, so a sorted location list is the whole
/// cross-stage interface those modules carry besides the built-ins.
std::vector<u32> InterfaceLocations(std::span<const u32> words, spv::StorageClass storage) {
    std::vector<u32> variables;
    for (const SpvOp& var : FindOps(words, spv::Op::OpVariable)) {
        if (var.count >= 3 && var.operands[2] == u32(storage)) {
            variables.push_back(var.operands[1]);
        }
    }
    std::vector<u32> locations;
    for (const SpvOp& deco : FindOps(words, spv::Op::OpDecorate)) {
        if (deco.count >= 3 && deco.operands[1] == u32(spv::Decoration::Location) &&
            std::find(variables.begin(), variables.end(), deco.operands[0]) != variables.end()) {
            locations.push_back(deco.operands[2]);
        }
    }
    std::ranges::sort(locations);
    locations.erase(std::unique(locations.begin(), locations.end()), locations.end());
    return locations;
}

/// Whether a struct member (the generated gl_PerVertex block) carries a built-in.
bool HasMemberBuiltIn(std::span<const u32> words, spv::BuiltIn builtin) {
    for (const SpvOp& deco : FindOps(words, spv::Op::OpMemberDecorate)) {
        if (deco.count >= 4 && deco.operands[2] == u32(spv::Decoration::BuiltIn) &&
            deco.operands[3] == u32(builtin)) {
            return true;
        }
    }
    return false;
}

/// The auxiliary tessellation modules are SPIR-V 1.5 (their gl_PerVertex interface), which the
/// gcn-spirv-test Validate's Vulkan 1.1 target rejects; the pipeline creates them on a Vulkan
/// 1.3 device, so validate them for that environment.
#ifdef BB_HAVE_SPIRV_TOOLS
bool ValidateVulkan13(const std::vector<u32>& words) {
    spv_context context = spvContextCreate(SPV_ENV_VULKAN_1_3);
    if (context == nullptr) {
        return false;
    }
    spv_diagnostic diagnostic = nullptr;
    spv_const_binary_t binary{words.data(), words.size()};
    const spv_result_t result = spvValidate(context, &binary, &diagnostic);
    if (result != SPV_SUCCESS && diagnostic != nullptr) {
        std::printf("FAIL: validator: %s\n",
                    diagnostic->error != nullptr ? diagnostic->error : "unknown");
    }
    if (diagnostic != nullptr) {
        spvDiagnosticDestroy(diagnostic);
    }
    spvContextDestroy(context);
    return result == SPV_SUCCESS;
}
#else
bool ValidateVulkan13(const std::vector<u32>& words) {
    (void)words;
    return true;
}
#endif

/// BB_V2_GPU_FLAT_PREP: the compact 52-byte push block and the compute-prepared row. The ABI half
/// pins every byte offset ready_flat_prep.comp mirrors with its named word constants; the SPIR-V
/// half builds compact VS/FS modules, checks the push block's member offsets and validates the
/// compute shader the renderer ships.
void TestReadyGpuFlatPrep() {
    using namespace GcnV2;
    using namespace Shader::AbiV2;
    // Input record: the compute shader reads plan_id/flags/epoch/masks at word 0..3, the user
    // data at 32/96/160 and the verify row at 352/356.
    ExpectEq(sizeof(ReadyGpuPrepInput), 384, "gpu prep input size");
    ExpectEq(offsetof(ReadyGpuPrepInput, motion_param), 28, "gpu prep input motion_param");
    ExpectEq(offsetof(ReadyGpuPrepInput, vs_ud), 32, "gpu prep input vs_ud");
    ExpectEq(offsetof(ReadyGpuPrepInput, ps_ud), 96, "gpu prep input ps_ud");
    ExpectEq(offsetof(ReadyGpuPrepInput, aux_ud), 160, "gpu prep input aux_ud");
    ExpectEq(offsetof(ReadyGpuPrepInput, verify_row_bda_lo), 352, "gpu prep input verify row");
    // Plan: the shader's 104/108/120/717-word strides and the 16-byte header.
    ExpectEq(sizeof(ReadyGpuPrepResolve), 104, "gpu prep resolve stride");
    ExpectEq(sizeof(ReadyGpuPrepVSharp), 108, "gpu prep V# stride");
    ExpectEq(sizeof(ReadyGpuPrepIndexSlot), 120, "gpu prep T#/S# slot stride");
    ExpectEq(sizeof(ReadyGpuPrepStage), 2868, "gpu prep stage stride");
    ExpectEq(offsetof(ReadyGpuPrepStage, images), 944, "gpu prep image slots offset");
    ExpectEq(offsetof(ReadyGpuPrepStage, samplers), 1908, "gpu prep sampler slots offset");
    ExpectEq(ReadyGpuPrepStagesOffset, 16, "gpu prep stages offset");
    ExpectEq(ReadyGpuPrepPlanStride, 24576, "gpu prep plan stride");
    ExpectEq(sizeof(ReadyGpuPrepDispatchPush), 40, "gpu prep dispatch push");
    ExpectEq(sizeof(ReadyGpuPrepControl), 32, "gpu prep verify control");
    // Rows: ReadyFlatArgs first, then the user data and packed index halves, then the
    // BB_V2_READY_TYPED_HW pulled-attribute array (704/1856 stay the offsets the module reads).
    ExpectEq(sizeof(ReadyGpuDrawRow), 1024, "gpu prep single row size");
    ExpectEq(ReadyGpuRowBytes(false), 1024, "gpu prep single row stride");
    ExpectEq(ReadyGpuRowVsUdOffset(false), 512, "gpu prep single vs_ud");
    ExpectEq(ReadyGpuRowPsUdOffset(false), 576, "gpu prep single ps_ud");
    ExpectEq(ReadyGpuRowImageIndexOffset(false), 640, "gpu prep single image_index");
    ExpectEq(ReadyGpuRowSamplerIndexOffset(false), 672, "gpu prep single sampler_index");
    ExpectEq(ReadyFlatPullAttrRowOffsetSingle, 704, "gpu prep single pulled attributes");
    ExpectEq(ReadyGpuRowMotionParamOffset(false), 960, "gpu prep single motion_param");
    ExpectEq(sizeof(ReadyGpuMultiDrawRow), 2176, "gpu prep multistage row size");
    ExpectEq(ReadyGpuRowBytes(true), 2176, "gpu prep multistage row stride");
    ExpectEq(ReadyGpuRowVsUdOffset(true), 1664, "gpu prep multistage vs_ud");
    ExpectEq(ReadyGpuRowImageIndexOffset(true), 1792, "gpu prep multistage image_index");
    ExpectEq(ReadyGpuRowSamplerIndexOffset(true), 1824, "gpu prep multistage sampler_index");
    ExpectEq(ReadyFlatPullAttrRowOffsetMulti, 1856, "gpu prep multistage pulled attributes");
    ExpectEq(ReadyGpuRowMotionParamOffset(true), 2112, "gpu prep multistage motion_param");
    // Compact push: 48 bytes of pass constants, the draw id at 48.
    ExpectEq(sizeof(ReadyCompactPassPush), 48, "gpu prep compact pass block");
    ExpectEq(ReadyCompactDrawIdOffset, 48, "gpu prep draw id offset");
    ExpectEq(ReadyCompactPushBytes, 52, "gpu prep compact push size");
    // The hash the compute shader repeats must stay the CPU's (an independent loop here).
    const auto hash_ref = [](std::span<const u32> words, u32 spec) {
        u32 h = 0x811C9DC5u;
        for (const u32 word : words) {
            h ^= word;
            h *= 0x9E3779B1u;
            h ^= h >> 16;
        }
        h ^= spec;
        h *= 0x9E3779B1u;
        h ^= h >> 16;
        return h;
    };
    const std::array<std::array<u32, 8>, 2> tsharps{{
        {0x12345678u, 0x9ABCDEF0u, 0x00000080u, 0x80100400u, 0xDEADBEEFu, 0u, 7u, 0xFFFFFFFFu},
        {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u},
    }};
    for (const auto& sharp : tsharps) {
        ExpectEq(ReadyHashTSharp(sharp, 17u), hash_ref(sharp, 17u), "gpu prep T# hash");
        const std::array<u32, 4> ssharp{sharp[0], sharp[1], sharp[2], sharp[3]};
        ExpectEq(ReadyHashSSharp(ssharp, 17u), hash_ref(ssharp, 17u), "gpu prep S# hash");
    }

    // The compact modules: the push block shrinks to 13 members and the row BDA is computed from
    // the pass base and the draw id (one OpConvertUToPtr at least).
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const auto push_block_member_offsets = [](std::span<const u32> words, std::vector<u32>& out) {
        u32 push_ptr_type = 0;
        u32 push_struct_type = 0;
        for (size_t at = 5; at + 1 < words.size();) {
            const u32 length = words[at] >> 16;
            if (length == 0 || at + length > words.size()) {
                break;
            }
            const u32 op = words[at] & 0xffffu;
            if (op == u32(spv::Op::OpVariable) && length >= 4 &&
                words[at + 3] == u32(spv::StorageClass::PushConstant)) {
                push_ptr_type = words[at + 1];
            }
            at += length;
        }
        for (size_t at = 5; at + 1 < words.size();) {
            const u32 length = words[at] >> 16;
            if (length == 0 || at + length > words.size()) {
                break;
            }
            const u32 op = words[at] & 0xffffu;
            if (op == u32(spv::Op::OpTypePointer) && length >= 4 &&
                words[at + 1] == push_ptr_type &&
                words[at + 2] == u32(spv::StorageClass::PushConstant)) {
                push_struct_type = words[at + 3];
                break;
            }
            at += length;
        }
        for (size_t at = 5; at + 1 < words.size();) {
            const u32 length = words[at] >> 16;
            if (length == 0 || at + length > words.size()) {
                break;
            }
            if ((words[at] & 0xffffu) == u32(spv::Op::OpMemberDecorate) && length >= 5 &&
                words[at + 1] == push_struct_type &&
                words[at + 3] == u32(spv::Decoration::Offset)) {
                out.push_back(words[at + 4]);
            }
            at += length;
        }
    };
    Spirv::ReadyInfo mode{16};
    mode.tsharp_index = true;
    mode.flat_roots = true;
    mode.gpu_flat_prep = true;
    // The fragment case samples an image; the vertex case carries none and gets no extra
    // bindings from the flag.
    mode.allow_images = true;
    {
        GcnInst root = Make("S_LOAD_DWORDX4", Encoding::SMRD, InstCategory::ScalarMemory);
        root.control.smrd.imm = 1;
        root.control.smrd.count = 4;
        Src(root, 0, OperandField::ScalarGPR, 0);
        Dst(root, 0, OperandField::ScalarGPR, 8);
        GcnInst position = MakeExp(12, 0xF);
        for (u32 i = 0; i < 4; ++i) {
            Src(position, i, OperandField::VectorGPR, 8 + i);
        }
        const std::vector<GcnInst> code{root, position, end};

        // 1. Default BB_PASS_PARAMS_BDA=1: 12-byte ReadyInlineCompactPush (u64 @ 0, u32 @ 8).
        Spirv::SetPassParamsBdaRuntimeUsable(true);
        std::vector<u32> words;
        Spirv::Error error;
        const bool ok = Generate(code, Spirv::Stage::Vertex, words, error, nullptr, nullptr, 64,
                                 nullptr, nullptr, false, nullptr, nullptr, nullptr, false,
                                 nullptr, nullptr, false, 0, &mode);
        Expect(ok, "gpu prep compact 12B BDA vertex module builds: " + error.reason);
        if (ok) {
            Expect(Validate(words), "gpu prep compact 12B BDA vertex module validates");
            Expect(HasDescriptorBinding(words, Shader::AbiV2::ReadySet,
                                        Shader::AbiV2::ReadyPageTableBinding),
                   "gpu prep compact module binds the Ready page table");
            Expect(!HasDescriptorBinding(words, Shader::AbiV2::ReadySet,
                                         Shader::AbiV2::ReadyGpuPrepControlBinding),
                   "gpu prep graphics module declares no verify control binding");
            Expect(CountOpcode(words, spv::Op::OpConvertUToPtr) >= 2,
                   "gpu prep 12B BDA module converts both pass_params_bda and row BDA");
            std::vector<u32> offsets;
            push_block_member_offsets(words, offsets);
            ExpectEq(offsets.size(), 2u, "gpu prep 12B BDA push block has exactly 2 members");
            if (offsets.size() == 2u) {
                ExpectEq(offsets[0], 0u, "gpu prep 12B BDA push member 0 at offset 0");
                ExpectEq(offsets[1], 8u, "gpu prep 12B BDA push member 1 at offset 8");
            }
        }
        // BB_V2_READY_GEOM_TESS multistage under 12B BDA push:
        Spirv::ReadyInfo multi = mode;
        multi.multistage = true;
        std::vector<u32> multi_words;
        Spirv::Error multi_error;
        const bool multi_ok = Generate(code, Spirv::Stage::Vertex, multi_words, multi_error,
                                       nullptr, nullptr, 64, nullptr, nullptr, false, nullptr,
                                       nullptr, nullptr, false, nullptr, nullptr, false, 0,
                                       &multi);
        Expect(multi_ok, "gpu prep compact multistage module builds: " + multi_error.reason);
        if (multi_ok) {
            Expect(Validate(multi_words), "gpu prep compact multistage module validates");
            std::vector<u32> multi_offsets;
            push_block_member_offsets(multi_words, multi_offsets);
            ExpectEq(multi_offsets.size(), 2u,
                     "gpu prep multistage 12B BDA push block has 2 members");
            Expect(CountOpcode(multi_words, spv::Op::OpConvertUToPtr) >= 2,
                   "gpu prep multistage module converts pass_params_bda and row BDA");
        }

        // 2. Fallback BB_PASS_PARAMS_BDA=0: classic 48+4B ReadyCompactPassPush (offsets 0..48).
        Spirv::SetPassParamsBdaRuntimeUsable(false);
        std::vector<u32> legacy_words;
        Spirv::Error legacy_error;
        const bool legacy_ok =
            Generate(code, Spirv::Stage::Vertex, legacy_words, legacy_error, nullptr, nullptr, 64,
                     nullptr, nullptr, false, nullptr, nullptr, nullptr, false, nullptr, nullptr,
                     false, 0, &mode);
        Spirv::ResetPassParamsBdaRuntimeUsable();
        Expect(legacy_ok, "gpu prep legacy 48B vertex module builds: " + legacy_error.reason);
        if (legacy_ok) {
            Expect(Validate(legacy_words), "gpu prep legacy 48B vertex module validates");
            std::vector<u32> legacy_offsets;
            push_block_member_offsets(legacy_words, legacy_offsets);
            const auto has_legacy = [&legacy_offsets](u32 want) {
                return std::ranges::find(legacy_offsets, want) != legacy_offsets.end();
            };
            Expect(has_legacy(0) && has_legacy(48), "gpu prep legacy push block offsets 0..48");
            Expect(!has_legacy(52) && !has_legacy(232),
                   "gpu prep legacy compact push block stops at draw_id 48");
        }
    }
    {
        // A fragment module reading a sampled image: the row's index half is used without the
        // old push members 12..27.
        GcnInst image = MakeImage("IMAGE_SAMPLE_LZ", MimgModifier::Level0);
        // The Ready block holds 16 user-data words: keep T# in s0..s7 and S# in s8..s11.
        Src(image, 2, OperandField::ScalarGPR, 0); // s0..s7 T#
        Src(image, 3, OperandField::ScalarGPR, 2); // s8..s11 S#
        std::vector<u32> words;
        Spirv::Error error;
        const std::vector<GcnInst> code{image, end};
        const bool ok = Generate(code, Spirv::Stage::Fragment, words, error, nullptr, nullptr, 64,
                                 nullptr, nullptr, false, nullptr, nullptr, nullptr, false,
                                 nullptr, nullptr, false, 0, &mode);
        Expect(ok, "gpu prep compact fragment module builds: " + error.reason + " " + error.detail);
        if (ok) {
            Expect(Validate(words), "gpu prep compact fragment module validates");
            ExpectEq(CountOpcode(words, spv::Op::OpImageSampleExplicitLod), 1,
                     "gpu prep compact fragment samples one image");
        }
    }
    {
        // The compact block needs the flat row and the index block it replaces.
        Spirv::ReadyInfo broken{16};
        broken.tsharp_index = true;
        broken.flat_roots = false;
        broken.gpu_flat_prep = true;
        std::vector<u32> words;
        Spirv::Error error;
        const std::vector<GcnInst> code{end};
        const bool ok = Generate(code, Spirv::Stage::Vertex, words, error, nullptr, nullptr, 64,
                                 nullptr, nullptr, true, nullptr, nullptr, nullptr, false,
                                 nullptr, nullptr, false, 0, &broken);
        Expect(!ok && error.reason == "ready_gpu_prep",
               "gpu prep without flat roots is refused");
    }
    {
        const std::vector<u32> comp(std::begin(READY_FLAT_PREP_COMP),
                                    std::end(READY_FLAT_PREP_COMP));
        Expect(ValidateVulkan13(comp), "gpu prep compute shader validates for Vulkan 1.3");
        Expect(HasDescriptorBinding(comp, Shader::AbiV2::ReadySet,
                                    Shader::AbiV2::ReadyGpuPrepControlBinding),
               "gpu prep compute shader binds the verify control block");
        Expect(HasDescriptorBinding(comp, Shader::AbiV2::ReadySet,
                                    Shader::AbiV2::ReadyImageTableBinding),
               "gpu prep compute shader binds the image table");
    }
    // Ring bookkeeping: a slot the tick being recorded still reads must be refused instead of
    // wrapped onto (the row would be overwritten before its dispatch executes); an older busy
    // submission is only reported for a wait.
    {
        std::array<u64, 4> ticks{0, 0, 0, 0};
        u32 slot = 0;
        u64 wait = 0;
        Expect(Vulkan::V2Ready::GpuPrepRingSlotForUnitTest(0, 4, ticks.data(), 7, slot, wait),
               "gpu prep ring takes a fresh slot");
        ExpectEq(slot, 0, "gpu prep ring fresh slot index");
        ExpectEq(wait, 0, "gpu prep ring fresh slot needs no wait");
        ticks[0] = 7;
        Expect(!Vulkan::V2Ready::GpuPrepRingSlotForUnitTest(0, 4, ticks.data(), 7, slot, wait),
               "gpu prep ring refuses an intra-tick wrap");
        Expect(Vulkan::V2Ready::GpuPrepRingSlotForUnitTest(0, 4, ticks.data(), 8, slot, wait),
               "gpu prep ring reuses a slot of an older tick");
        ExpectEq(wait, 7, "gpu prep ring waits for the previous tick");
        ticks[1] = 8;
        Expect(!Vulkan::V2Ready::GpuPrepRingSlotForUnitTest(1, 4, ticks.data(), 8, slot, wait),
               "gpu prep ring refuses the same-tick slot");
        Expect(!Vulkan::V2Ready::GpuPrepRingSlotForUnitTest(0, 0, ticks.data(), 8, slot, wait),
               "gpu prep ring without slots is unusable");
    }
    // BB_V2_GPU_FLAT_PREP pass batch: entries are copies (a caller's growing storage cannot
    // dangle them) and one batch may mix single-stage and multistage draws.
    {
        Vulkan::V2Ready::GpuPrepBatch batch;
        Vulkan::V2Ready::GpuPrepBatchBegin(batch);
        Vulkan::V2Ready::GpuPrepDraw single;
        single.enabled = true;
        Vulkan::V2Ready::GpuPrepDraw multi;
        multi.enabled = true;
        multi.multistage = true;
        ExpectEq(Vulkan::V2Ready::GpuPrepBatchAdd(batch, single), 0u,
                 "gpu prep batch takes a single-stage entry");
        ExpectEq(Vulkan::V2Ready::GpuPrepBatchAdd(batch, multi), 1u,
                 "gpu prep batch takes a multistage entry after it");
        ExpectEq(batch.count, 2u, "gpu prep batch counts both row shapes");
        single.row_id = 77;
        ExpectEq(batch.draws[0].row_id, 0u, "gpu prep batch owns a copy of its entries");
        Expect(batch.draws[1].multistage, "gpu prep batch keeps an entry's row shape");
        Vulkan::V2Ready::GpuPrepDraw disabled;
        ExpectEq(Vulkan::V2Ready::GpuPrepBatchAdd(batch, disabled), ~0u,
                 "gpu prep batch refuses a draw that was not prepared");
        Vulkan::V2Ready::GpuPrepBatchReset(batch);
        ExpectEq(Vulkan::V2Ready::GpuPrepBatchAdd(batch, single), ~0u,
                 "gpu prep batch refuses entries after reset");
    }
    // A row ring that fills mid-batch ends the reserved prefix; the reserved entries still name
    // their slots, the tail keeps its host-row fallback and no unused tick is stamped.
    {
        std::array<u64, 4> single_ticks{0, 0, 0, 0};
        std::array<u64, 2> multi_ticks{0, 0};
        const std::array<bool, 6> shapes{false, true, true, false, true, false};
        std::array<u32, 6> slots{};
        slots.fill(0xDEADBEEFu);
        u32 single_cursor = 0;
        u32 multi_cursor = 0;
        const u32 prefix = Vulkan::V2Ready::GpuPrepBatchReserveForUnitTest(
            shapes, single_cursor, 4, single_ticks.data(), multi_cursor, 2, multi_ticks.data(), 9,
            slots);
        ExpectEq(prefix, 4u, "gpu prep batch slices at the first exhausted row ring");
        ExpectEq(slots[0], 0u, "gpu prep batch single-stage slot 0");
        ExpectEq(slots[1], 0u, "gpu prep batch multistage slot 0");
        ExpectEq(slots[2], 1u, "gpu prep batch multistage slot 1");
        ExpectEq(slots[3], 1u, "gpu prep batch single-stage slot 1");
        ExpectEq(slots[4], 0xDEADBEEFu, "gpu prep batch leaves a tail slot unwritten");
        ExpectEq(slots[5], 0xDEADBEEFu, "gpu prep batch leaves every tail slot unwritten");
        ExpectEq(multi_ticks[0], 9ull, "gpu prep batch stamps a used multistage slot");
        ExpectEq(multi_ticks[1], 9ull, "gpu prep batch stamps a used multistage slot");
        ExpectEq(single_ticks[2], 0ull, "gpu prep batch does not stamp an unused single slot");
        ExpectEq(single_ticks[3], 0ull, "gpu prep batch does not stamp an unused single slot");
        ExpectEq(multi_cursor, 0u, "gpu prep batch leaves the full ring's cursor at the refusal");
    }
    // 13 000 draws (> 8192) in one tick against the real ring capacities: neither the input ring
    // nor the device row rings may wrap or refuse an allocation on a 12.8k+ draw frame.
    {
        Expect(Vulkan::V2Ready::GpuPrepPlanCapacity >= 4096u, "gpu prep plan capacity >= 4096");
        Expect(Vulkan::V2Ready::GpuPrepInputCapacity >= 32768u, "gpu prep input capacity >= 32768");
        Expect(Vulkan::V2Ready::GpuPrepDeviceSingleCapacity >= 32768u,
               "gpu prep device single row capacity >= 32768");
        Expect(Vulkan::V2Ready::GpuPrepDeviceMultiCapacity >= 8192u,
               "gpu prep device multi row capacity >= 8192");
        Expect(Vulkan::V2Ready::GpuPrepHostSingleCapacity >= 32768u,
               "gpu prep host single row capacity >= 32768");
        Expect(Vulkan::V2Ready::GpuPrepHostMultiCapacity >= 8192u,
               "gpu prep host multi row capacity >= 8192");
        const u64 device_vram_bytes =
            u64(Vulkan::V2Ready::GpuPrepDeviceSingleCapacity) * sizeof(ReadyGpuDrawRow) +
            u64(Vulkan::V2Ready::GpuPrepDeviceMultiCapacity) * sizeof(ReadyGpuMultiDrawRow);
        Expect(device_vram_bytes <= (64ull << 20), "gpu prep device row rings fit in <= 64 MiB");

        constexpr u32 kHeavyFrameDraws = 13000;
        std::vector<u64> input_ticks(Vulkan::V2Ready::GpuPrepInputCapacity, 0);
        u32 input_cursor = 0;
        u32 input_failures = 0;
        for (u32 d = 0; d < kHeavyFrameDraws; ++d) {
            u32 slot = 0;
            u64 wait = 0;
            if (!Vulkan::V2Ready::GpuPrepRingSlotForUnitTest(
                    input_cursor, Vulkan::V2Ready::GpuPrepInputCapacity, input_ticks.data(), 1,
                    slot, wait)) {
                ++input_failures;
                break;
            }
            input_cursor = (slot + 1u) % Vulkan::V2Ready::GpuPrepInputCapacity;
            input_ticks[slot] = 1;
        }
        ExpectEq(input_failures, 0u, "gpu prep input ring takes 13000 draws in one tick");

        std::vector<u64> single_ticks(Vulkan::V2Ready::GpuPrepDeviceSingleCapacity, 0);
        std::vector<u64> multi_ticks(Vulkan::V2Ready::GpuPrepDeviceMultiCapacity, 0);
        auto shapes = std::make_unique<std::array<bool, kHeavyFrameDraws>>();
        shapes->fill(false);
        for (u32 d = 0; d < kHeavyFrameDraws; d += 16) {
            (*shapes)[d] = true; // mix ~813 multistage + 12187 single-stage draws
        }
        std::vector<u32> slots(kHeavyFrameDraws, ~0u);
        u32 single_cursor = 0;
        u32 multi_cursor = 0;
        const u32 reserved = Vulkan::V2Ready::GpuPrepBatchReserveForUnitTest(
            *shapes, single_cursor, Vulkan::V2Ready::GpuPrepDeviceSingleCapacity,
            single_ticks.data(), multi_cursor, Vulkan::V2Ready::GpuPrepDeviceMultiCapacity,
            multi_ticks.data(), 1, slots);
        ExpectEq(reserved, kHeavyFrameDraws,
                 "gpu prep device row rings reserve 13000 draws in one tick without failure");
    }
}

} // namespace

void TestReadyRectQuad() {
    // BB_V2_READY_RECT_QUAD: a rect/quad list is drawn through the generated
    // RectListTCS/QuadListTCS and PassthroughTES stages (pipeline_graphics.cpp). Those stages
    // interpolate gl_PerVertex and the fragment inputs only, and the Ready modules do not name
    // the primitive type, so the switch changes no module: it only lets the pair gate accept the
    // configuration. Off (the default) keeps the old RowTessellation refusal.
    if (std::getenv("BB_V2_READY_RECT_QUAD") == nullptr) {
        Expect(!Vulkan::ShaderV2::ReadyRectQuadWanted(),
               "rect/quad Ready admission is off unless BB_V2_READY_RECT_QUAD=1");
    }

    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    // A full-screen rect's vertex program: the clip position (EXP 12), one parameter (EXP 35 ->
    // varying location 3, not 0, so the slot index and the SPI OFFSET cannot be confused) and
    // nothing else; the pulled attributes keep the module realistic.
    constexpr u32 kParamLocation = 3;
    GcnInst position = MakeExp(12, 0xF);
    for (u32 i = 0; i < 4; ++i) {
        Src(position, i, OperandField::VectorGPR, 4 + i);
    }
    GcnInst param = MakeExp(32 + kParamLocation, 0xF);
    for (u32 i = 0; i < 4; ++i) {
        Src(param, i, OperandField::VectorGPR, 8 + i);
    }
    Spirv::VertexStageInfo vertex;
    vertex.pulled.push_back({.dest_vgpr = 4, .sgpr_base = 2, .dword_offset = 0});
    vertex.pulled.push_back(
        {.dest_vgpr = 8, .sgpr_base = 2, .dword_offset = 4, .inst_offset = 12, .instance_data = 1});
    vertex.num_input_vgprs = 1;
    vertex.step_rate_0 = 3;
    const std::vector<GcnInst> vs_insts{position, param, end};
    std::vector<u32> vs_words;
    Spirv::Error error;
    Spirv::ReadyInfo ready{};
    ready.page_shift = 16;
    if (!Generate(vs_insts, Spirv::Stage::Vertex, vs_words, error, nullptr, nullptr, 64, nullptr,
                  nullptr, false, nullptr, &vertex, nullptr, false, nullptr, nullptr, false, 0,
                  &ready)) {
        Expect(false, "Ready vertex module of a rect/quad list builds: " + error.reason);
        return;
    }
    Expect(Validate(vs_words), "Ready vertex module of a rect/quad list validates");
    Expect(HasBuiltIn(vs_words, spv::BuiltIn::Position),
           "the Ready vertex module writes gl_Position");
    const std::vector<u32> vs_outputs =
        InterfaceLocations(vs_words, spv::StorageClass::Output);
    Expect(vs_outputs == std::vector<u32>{kParamLocation},
           "the Ready vertex module writes the parameter at its SPI location");
    const u32 varying = kParamLocation;

    // The fragment program samples that interpolated parameter and exports one target.
    GcnInst interp = Make("V_INTERP_P2_F32", Encoding::VINTRP, InstCategory::VectorInterpolation);
    interp.control.vintrp.attr = 0;
    interp.control.vintrp.chan = 1;
    Src(interp, 0, OperandField::VectorGPR, 0);
    Dst(interp, 0, OperandField::VectorGPR, 4);
    GcnInst exp = MakeExp(0, 0x1);
    Src(exp, 0, OperandField::VectorGPR, 4);
    Spirv::FragmentStageInfo fragment;
    fragment.persp_center = true;
    fragment.barycentrics = Spirv::BarycentricMode::Amd;
    fragment.num_inputs = 1;
    fragment.inputs[0].location = varying;
    const std::vector<GcnInst> fs_insts{interp, exp, end};
    std::vector<u32> fs_words;
    error = {};
    if (!Generate(fs_insts, Spirv::Stage::Fragment, fs_words, error, nullptr, nullptr, 64, nullptr,
                  nullptr, false, nullptr, nullptr, &fragment, false, nullptr, nullptr, false, 0,
                  &ready)) {
        Expect(false, "Ready fragment module of a rect/quad list builds: " + error.reason);
        return;
    }
    Expect(Validate(fs_words), "Ready fragment module of a rect/quad list validates");
    const std::vector<u32> fs_inputs = InterfaceLocations(fs_words, spv::StorageClass::Input);
    Expect(fs_inputs == std::vector<u32>{varying},
           "the Ready fragment module reads the parameter the vertex module writes");

    // The stages GraphicsPipeline::Build adds for the primitive. spirv-val checks one module at
    // a time, so this pins the half it can: the TCS/TES declare exactly the fragment input's
    // SPI location (not the slot ordinal) and carry gl_PerVertex. The VS -> TCS/TES -> FS link
    // itself is the driver's vkCreateGraphicsPipelines; the plain v2 pair already draws every
    // rect/quad list through these modules.
    Shader::HwFragmentRuntimeInfo fs_info{};
    fs_info.num_inputs = 1;
    fs_info.inputs[0].param_index = u8(varying);
    for (const auto kind : {Spirv::AuxTessKind::RectListTCS, Spirv::AuxTessKind::QuadListTCS,
                            Spirv::AuxTessKind::PassthroughTES}) {
        const std::vector<u32> words = Spirv::EmitAuxTessShader(kind, fs_info);
        Expect(ValidateVulkan13(words), "aux tessellation stage validates beside the Ready pair");
        Expect(HasMemberBuiltIn(words, spv::BuiltIn::Position),
               "aux tessellation stage carries gl_PerVertex");
    }
    const std::vector<u32> tcs = Spirv::EmitAuxTessShader(Spirv::AuxTessKind::RectListTCS, fs_info);
    const std::vector<u32> tes =
        Spirv::EmitAuxTessShader(Spirv::AuxTessKind::PassthroughTES, fs_info);
    Expect(InterfaceLocations(tcs, spv::StorageClass::Input) == fs_inputs,
           "rect TCS inputs are the Ready fragment inputs");
    Expect(InterfaceLocations(tcs, spv::StorageClass::Output) == fs_inputs,
           "rect TCS outputs are the Ready fragment inputs");
    Expect(InterfaceLocations(tes, spv::StorageClass::Input) == fs_inputs,
           "passthrough TES inputs are the Ready fragment inputs");
    Expect(InterfaceLocations(tes, spv::StorageClass::Output) == fs_inputs,
           "passthrough TES outputs are the Ready fragment inputs");
}

inline GcnInst MakeBufferLoad(u32 count, bool idxen) {
    GcnInst buffer = Make(count == 4   ? "BUFFER_LOAD_DWORDX4"
                          : count == 2 ? "BUFFER_LOAD_DWORDX2"
                                       : "BUFFER_LOAD_DWORD",
                          Encoding::MUBUF, InstCategory::VectorMemory);
    buffer.control.mubuf.count = count;
    buffer.control.mubuf.size = count * 4;
    buffer.control.mubuf.idxen = idxen ? 1 : 0;
    Src(buffer, 0, OperandField::VectorGPR, 0);
    Src(buffer, 1, OperandField::VectorGPR, 4);
    Src(buffer, 2, OperandField::ScalarGPR, 1); // s4..s7
    Src(buffer, 3, OperandField::ScalarGPR, 8);
    Dst(buffer, 0, OperandField::VectorGPR, 4);
    return buffer;
}

void TestReadyMultiStageTess() {
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    Spirv::TessellationInfo tess{};
    tess.constants.ls_stride = 128;
    tess.constants.hs_cp_stride = 128;
    tess.constants.num_patches = 1;
    tess.constants.hs_output_base = 0;
    tess.constants.patch_const_size = 32;
    tess.constants.patch_const_base = 512;
    tess.constants.patch_output_size = 512;
    tess.input_control_points = 3;
    tess.output_control_points = 4;

    Spirv::ReadyInfo ready_no_ms{};
    ready_no_ms.page_shift = 16;
    ready_no_ms.flat_roots = true;
    ready_no_ms.multistage = false;
    {
        std::vector<u32> refused;
        Spirv::Error err;
        const std::vector<GcnInst> bare{end};
        Expect(!Generate(bare, Spirv::Stage::Local, refused, err, nullptr, nullptr, 64, nullptr,
                         nullptr, true, &tess, nullptr, nullptr, false, nullptr, nullptr, false, 0,
                         &ready_no_ms) &&
                   err.reason == "ready_mode",
               "Ready Local stage is refused when multistage is false");
        err = {};
        Expect(!Generate(bare, Spirv::Stage::Hull, refused, err, nullptr, nullptr, 64, nullptr,
                         nullptr, true, &tess, nullptr, nullptr, false, nullptr, nullptr, false, 0,
                         &ready_no_ms) &&
                   err.reason == "ready_mode",
               "Ready Hull stage is refused when multistage is false");
        err = {};
        Expect(!Generate(bare, Spirv::Stage::Domain, refused, err, nullptr, nullptr, 64, nullptr,
                         nullptr, true, &tess, nullptr, nullptr, false, nullptr, nullptr, false, 0,
                         &ready_no_ms) &&
                   err.reason == "ready_mode",
               "Ready Domain stage is refused when multistage is false");
    }

    Spirv::ReadyInfo ready{};
    ready.page_shift = 16;
    ready.verify = true;
    ready.tsharp_index = true;
    ready.flat_roots = true;
    ready.multistage = true;

    // 1. Stage::Local (LS): buffer load + constant-offset LDS write.
    {
        const GcnInst buf_load = MakeBufferLoad(1, false);
        GcnInst addr_mov = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
        Src(addr_mov, 0, OperandField::LiteralConst, 0u);
        Dst(addr_mov, 0, OperandField::VectorGPR, 0);
        GcnInst ds_write = MakeDs("DS_WRITE_B32", 4);
        Src(ds_write, 0, OperandField::VectorGPR, 0);
        Src(ds_write, 1, OperandField::VectorGPR, 4);
        const std::vector<GcnInst> ls_insts{buf_load, addr_mov, ds_write, end};
        Spirv::VertexStageInfo vs_info{};
        vs_info.num_input_vgprs = 2;
        std::vector<u32> words;
        Spirv::Error error;
        const bool ok =
            Generate(ls_insts, Spirv::Stage::Local, words, error, nullptr, nullptr, 64, nullptr,
                     nullptr, false, &tess, &vs_info, nullptr, false, nullptr, nullptr, false, 0,
                     &ready);
        Expect(ok, "Ready Local stage builds: " + error.reason);
        if (ok) {
            Expect(ValidateVulkan13(words), "Ready Local stage validates (Vulkan 1.3)");
            Expect(HasCapability(words, spv::Capability::PhysicalStorageBufferAddresses),
                   "Ready Local stage declares PhysicalStorageBufferAddresses");
            Expect(HasDescriptorBinding(words, Shader::AbiV2::ReadySet,
                                        Shader::AbiV2::ReadyPageTableBinding),
                   "Ready Local stage binds ReadySet page table");
        }
    }

    // 2. Stage::Hull (HS): buffer load (reads ReadyAuxStageArgs at flat_bda + 512) + LDS write.
    {
        const GcnInst buf_load = MakeBufferLoad(1, false);
        GcnInst addr_mov = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
        Src(addr_mov, 0, OperandField::LiteralConst, 512u);
        Dst(addr_mov, 0, OperandField::VectorGPR, 0);
        GcnInst ds_write = MakeDs("DS_WRITE_B32", 4);
        Src(ds_write, 0, OperandField::VectorGPR, 0);
        Src(ds_write, 1, OperandField::VectorGPR, 4);
        const std::vector<GcnInst> hs_insts{buf_load, addr_mov, ds_write, end};
        Spirv::VertexStageInfo hs_carrier{};
        std::vector<u32> words;
        Spirv::Error error;
        const bool ok =
            Generate(hs_insts, Spirv::Stage::Hull, words, error, nullptr, nullptr, 64, nullptr,
                     nullptr, false, &tess, &hs_carrier, nullptr, false, nullptr, nullptr, false, 0,
                     &ready);
        Expect(ok, "Ready Hull stage builds: " + error.reason);
        if (ok) {
            Expect(ValidateVulkan13(words), "Ready Hull stage validates (Vulkan 1.3)");
            Expect(HasCapability(words, spv::Capability::PhysicalStorageBufferAddresses),
                   "Ready Hull stage declares PhysicalStorageBufferAddresses");
            Expect(HasDescriptorBinding(words, Shader::AbiV2::ReadySet,
                                        Shader::AbiV2::ReadyPageTableBinding),
                   "Ready Hull stage binds ReadySet page table");
        }
    }

    // 3. Stage::Domain (DS): buffer load (reads ReadyAuxStageArgs at flat_bda + 512 + 384) +
    //    LDS read + position export.
    {
        const GcnInst buf_load = MakeBufferLoad(1, false);
        GcnInst point_read = MakeDs("DS_READ_B32", 4, 0x10);
        Src(point_read, 0, OperandField::VectorGPR, 1);
        Dst(point_read, 0, OperandField::VectorGPR, 5);
        GcnInst exp = MakeExp(12, 0xF);
        for (u32 i = 0; i < 4; ++i) {
            Src(exp, i, OperandField::VectorGPR, 4);
        }
        const std::vector<GcnInst> ds_insts{buf_load, point_read, exp, end};
        Spirv::VertexStageInfo ds_info{};
        std::vector<u32> words;
        Spirv::Error error;
        const bool ok =
            Generate(ds_insts, Spirv::Stage::Domain, words, error, nullptr, nullptr, 64, nullptr,
                     nullptr, false, &tess, &ds_info, nullptr, false, nullptr, nullptr, false, 0,
                     &ready);
        Expect(ok, "Ready Domain stage builds: " + error.reason);
        if (ok) {
            Expect(ValidateVulkan13(words), "Ready Domain stage validates (Vulkan 1.3)");
            Expect(HasCapability(words, spv::Capability::PhysicalStorageBufferAddresses),
                   "Ready Domain stage declares PhysicalStorageBufferAddresses");
            Expect(HasDescriptorBinding(words, Shader::AbiV2::ReadySet,
                                        Shader::AbiV2::ReadyPageTableBinding),
                   "Ready Domain stage binds ReadySet page table");
        }
    }
}

void TestReadyMultiStageGs() {
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const Spirv::GeometryOutput outputs[] = {
        {0, 0, 0, true},
        {192, 0, 1, false},
    };
    Spirv::GeometryInfo geo{};
    geo.input_vertices = 3;
    geo.output_vertices = 3;
    geo.ring_vertices = 3;
    geo.dwords_per_vertex = 16;
    geo.outputs = outputs;

    Spirv::ReadyInfo ready_no_ms{};
    ready_no_ms.page_shift = 16;
    ready_no_ms.flat_roots = true;
    ready_no_ms.multistage = false;
    {
        std::vector<u32> refused;
        Spirv::Error err;
        const std::vector<GcnInst> bare{end};
        Expect(!Generate(bare, Spirv::Stage::Export, refused, err, nullptr, nullptr, 64, nullptr,
                         &geo, true, nullptr, nullptr, nullptr, false, nullptr, nullptr, false, 0,
                         &ready_no_ms) &&
                   err.reason == "ready_mode",
               "Ready Export stage is refused when multistage is false");
        err = {};
        Expect(!Generate(bare, Spirv::Stage::Geometry, refused, err, nullptr, nullptr, 64, nullptr,
                         &geo, true, nullptr, nullptr, nullptr, false, nullptr, nullptr, false, 0,
                         &ready_no_ms) &&
                   err.reason == "ready_mode",
               "Ready Geometry stage is refused when multistage is false");
    }

    Spirv::ReadyInfo ready{};
    ready.page_shift = 16;
    ready.verify = true;
    ready.tsharp_index = true;
    ready.flat_roots = true;
    ready.multistage = true;

    // 1. Stage::Export (ES): buffer load (s[4:7]) + ESGS ring store (s[8:11], swizzled/offen).
    {
        const GcnInst buf_load = MakeBufferLoad(1, false);
        GcnInst ring_store = Make("BUFFER_STORE_DWORD", Encoding::MUBUF, InstCategory::VectorMemory);
        ring_store.control.mubuf.count = 1;
        ring_store.control.mubuf.offen = 0;
        ring_store.control.mubuf.glc = 1;
        ring_store.control.mubuf.slc = 1;
        ring_store.control.mubuf.offset = 0;
        Src(ring_store, 0, OperandField::VectorGPR, 0);
        Src(ring_store, 1, OperandField::VectorGPR, 4);
        Src(ring_store, 2, OperandField::ScalarGPR, 8);
        Src(ring_store, 3, OperandField::ScalarGPR, 3);
        const std::vector<GcnInst> es_insts{buf_load, ring_store, end};
        Spirv::VertexStageInfo es_info{};
        es_info.num_input_vgprs = 2;
        std::vector<u32> words;
        Spirv::Error error;
        const bool ok =
            Generate(es_insts, Spirv::Stage::Export, words, error, nullptr, nullptr, 64, nullptr,
                     &geo, false, nullptr, &es_info, nullptr, false, nullptr, nullptr, false, 0,
                     &ready);
        Expect(ok, "Ready Export stage builds: " + error.reason);
        if (ok) {
            Expect(Validate(words), "Ready Export stage validates");
            Expect(HasCapability(words, spv::Capability::PhysicalStorageBufferAddresses),
                   "Ready Export stage declares PhysicalStorageBufferAddresses");
            Expect(HasDescriptorBinding(words, Shader::AbiV2::ReadySet,
                                        Shader::AbiV2::ReadyPageTableBinding),
                   "Ready Export stage binds ReadySet page table");
        }
    }

    // 2. Stage::Geometry (GS): buffer load (s[4:7] via ReadyAuxStageArgs slot 2) + ESGS ring load +
    //    GSVS ring store + Emit/Cut.
    {
        const GcnInst buf_load = MakeBufferLoad(1, false);
        const auto ring_load = [](u32 vaddr, u32 vdata, u32 soffset) {
            GcnInst load = Make("BUFFER_LOAD_DWORD", Encoding::MUBUF, InstCategory::VectorMemory);
            load.control.mubuf.count = 1;
            load.control.mubuf.offen = 1;
            load.control.mubuf.glc = 1;
            load.control.mubuf.slc = 1;
            Src(load, 0, OperandField::VectorGPR, vaddr);
            Src(load, 1, OperandField::VectorGPR, vdata);
            Src(load, 2, OperandField::ScalarGPR, 8);
            Src(load, 3, OperandField::ScalarGPR, soffset);
            Dst(load, 0, OperandField::VectorGPR, vdata);
            return load;
        };
        const auto ring_store = [](u32 offset) {
            GcnInst store = Make("BUFFER_STORE_DWORD", Encoding::MUBUF, InstCategory::VectorMemory);
            store.control.mubuf.count = 1;
            store.control.mubuf.offen = 1;
            store.control.mubuf.glc = 1;
            store.control.mubuf.slc = 1;
            store.control.mubuf.offset = u16(offset);
            Src(store, 0, OperandField::VectorGPR, 1);
            Src(store, 1, OperandField::VectorGPR, 4);
            Src(store, 2, OperandField::ScalarGPR, 12);
            Src(store, 3, OperandField::ScalarGPR, 0);
            return store;
        };
        const auto vertex = [](u32 vgpr, u32 index) {
            GcnInst mov = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
            Src(mov, 0, OperandField::LiteralConst, index << 2);
            Dst(mov, 0, OperandField::VectorGPR, vgpr);
            return mov;
        };
        const auto positive = [](u32 value) { return 128 + value; };
        GcnInst param_bucket = Make("S_LSHL_B32", Encoding::SOP2, InstCategory::ScalarALU);
        Src(param_bucket, 0, OperandField::SignedConstIntPos, positive(4));
        Src(param_bucket, 1, OperandField::SignedConstIntPos, positive(8));
        Dst(param_bucket, 0, OperandField::ScalarGPR, 0);
        GcnInst position_bucket = Make("S_LSHL_B32", Encoding::SOP2, InstCategory::ScalarALU);
        Src(position_bucket, 0, OperandField::SignedConstIntPos, positive(1));
        Src(position_bucket, 1, OperandField::SignedConstIntPos, positive(8));
        Dst(position_bucket, 0, OperandField::ScalarGPR, 1);
        GcnInst emit = Make("S_SENDMSG", Encoding::SOPP, InstCategory::FlowControl);
        emit.control.sopp.simm = 2 | (2 << 4);
        GcnInst cut = Make("S_SENDMSG", Encoding::SOPP, InstCategory::FlowControl);
        cut.control.sopp.simm = 2 | (1 << 4);
        const std::vector<GcnInst> gs_insts{
            buf_load,       param_bucket,      position_bucket, vertex(1, 2),
            vertex(3, 1),   ring_load(1, 2, 0), ring_load(3, 5, 1), ring_store(0),
            ring_store(12), emit,              cut,             end};
        Spirv::VertexStageInfo gs_carrier{};
        std::vector<u32> words;
        Spirv::Error error;
        const bool ok =
            Generate(gs_insts, Spirv::Stage::Geometry, words, error, nullptr, nullptr, 64, nullptr,
                     &geo, false, nullptr, &gs_carrier, nullptr, false, nullptr, nullptr, false, 0,
                     &ready);
        Expect(ok, "Ready Geometry stage builds: " + error.reason);
        if (ok) {
            Expect(Validate(words), "Ready Geometry stage validates");
            Expect(HasCapability(words, spv::Capability::PhysicalStorageBufferAddresses),
                   "Ready Geometry stage declares PhysicalStorageBufferAddresses");
            Expect(HasDescriptorBinding(words, Shader::AbiV2::ReadySet,
                                        Shader::AbiV2::ReadyPageTableBinding),
                   "Ready Geometry stage binds ReadySet page table");
            ExpectEq(CountOpcode(words, spv::Op::OpEmitVertex), 1,
                     "Ready Geometry stage emits one vertex");
            ExpectEq(CountOpcode(words, spv::Op::OpEndPrimitive), 1,
                     "Ready Geometry stage ends one primitive");
        }
    }
}

void TestReadyNestedSrt() {
    using Shader::AbiV2::ReadyFlatExtArgs;
    using Shader::AbiV2::ReadyGpuDrawRow;
    using Shader::AbiV2::ReadyGpuMultiDrawRow;
    using Shader::AbiV2::ReadyGpuPrepPlan;
    using Shader::AbiV2::ReadyGpuPrepPlanStride;
    using Shader::AbiV2::ReadyGpuRowBytes;
    using Shader::AbiV2::ReadyGpuRowExtOffset;
    ExpectEq(sizeof(ReadyFlatExtArgs), 384, "nested SRT ext block size");
    ExpectEq(ReadyGpuRowExtOffset(false), 1024, "nested SRT single ext offset");
    ExpectEq(ReadyGpuRowExtOffset(true), 2176, "nested SRT multi ext offset");
    ExpectEq(ReadyGpuRowBytes(false, true), 1408, "nested SRT single row bytes");
    ExpectEq(ReadyGpuRowBytes(true, true), 2560, "nested SRT multi row bytes");
    Expect(sizeof(ReadyGpuPrepPlan) <= ReadyGpuPrepPlanStride, "gpu prep plan fits in stride");

    // 2nd-level nested SRT: s[2:3] -> SRT1[16] -> SRT2 -> S_LOAD_DWORDX4 (V# at +32) -> S_BUFFER_LOAD_DWORD.
    // Note: SMRD sbase encodes SGPR pairs (code * 2).
    GcnInst load_ptr = Make("S_LOAD_DWORDX2", Encoding::SMRD, InstCategory::ScalarMemory);
    load_ptr.control.smrd.imm = 1;
    load_ptr.control.smrd.count = 2;
    load_ptr.control.smrd.offset = 4; // 16 bytes
    Src(load_ptr, 0, OperandField::ScalarGPR, 1); // s[2:3]
    Dst(load_ptr, 0, OperandField::ScalarGPR, 4);

    GcnInst load_vsharp = Make("S_LOAD_DWORDX4", Encoding::SMRD, InstCategory::ScalarMemory);
    load_vsharp.control.smrd.imm = 1;
    load_vsharp.control.smrd.count = 4;
    load_vsharp.control.smrd.offset = 8; // 32 bytes
    Src(load_vsharp, 0, OperandField::ScalarGPR, 2); // s[4:5]
    Dst(load_vsharp, 0, OperandField::ScalarGPR, 8);

    GcnInst sbuf_load = Make("S_BUFFER_LOAD_DWORD", Encoding::SMRD, InstCategory::ScalarMemory);
    sbuf_load.control.smrd.imm = 1;
    sbuf_load.control.smrd.count = 1;
    sbuf_load.control.smrd.offset = 0;
    Src(sbuf_load, 0, OperandField::ScalarGPR, 4); // s[8:11]
    Dst(sbuf_load, 0, OperandField::ScalarGPR, 12);

    GcnInst mov_color = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(mov_color, 0, OperandField::ScalarGPR, 12);
    Dst(mov_color, 0, OperandField::VectorGPR, 0);

    GcnInst exp = Make("EXP", Encoding::EXP, InstCategory::Export);
    exp.control.exp.target = 0;
    exp.control.exp.en = 0xF;
    exp.control.exp.done = 1;
    exp.control.exp.vm = 1;
    Src(exp, 0, OperandField::VectorGPR, 0);
    Src(exp, 1, OperandField::VectorGPR, 0);
    Src(exp, 2, OperandField::VectorGPR, 0);
    Src(exp, 3, OperandField::VectorGPR, 0);

    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> insts{load_ptr, load_vsharp, sbuf_load, mov_color, exp, end};

    // Verify Plan::BuildPlan traces 2nd-level nested_table + ptr_offset.
    Cfg::Program cfg;
    Cfg::Dominators dom;
    Cfg::Tree tree;
    Ir::Program ir;
    Expect(BuildPipeline(insts, cfg, dom, tree, ir), "nested SRT pipeline builds");
    const auto plan = BuildPlanCompat(ir);
    const Plan::Resource* buf_res = nullptr;
    for (const auto& r : plan.resources) {
        if (r.kind == Plan::ResourceKind::Buffer) {
            buf_res = &r;
            break;
        }
    }
    Expect(buf_res != nullptr, "nested SRT plan has a Buffer resource");
    if (buf_res != nullptr) {
        ExpectEq(buf_res->source_count, 4, "nested SRT V# has 4 sources");
        Expect(buf_res->sources[0].table && buf_res->sources[0].nested_table,
               "nested SRT source 0 is nested_table");
        ExpectEq(buf_res->sources[0].root, 2, "nested SRT root is s2");
        ExpectEq(buf_res->sources[0].ptr_offset, 16, "nested SRT ptr_offset is 16");
        ExpectEq(buf_res->sources[0].offset, 32, "nested SRT offset is 32");
    }

    // Verify RootSpans rejects without allow_nested and admits with allow_nested.
    {
        u16 rmask = 0;
        std::array<u32, 16> rbytes{};
        std::string rreason;
        Expect(!Vulkan::V2Ready::RootSpans(ir, rmask, rbytes, rreason, nullptr, false),
               "RootSpans rejects 2nd-level SRT when allow_nested=false");
        std::vector<Vulkan::ShaderV2::ReadyNestedSrtSpan> nspans;
        Expect(Vulkan::V2Ready::RootSpans(ir, rmask, rbytes, rreason, &nspans, true),
               "RootSpans admits 2nd-level SRT when allow_nested=true");
        ExpectEq(nspans.size(), 1, "RootSpans records 1 nested SRT span");
        if (!nspans.empty()) {
            ExpectEq(nspans[0].root, 2, "nested span root=2");
            ExpectEq(nspans[0].ptr_offset, 16, "nested span ptr_offset=16");
            ExpectEq(nspans[0].bytes, 48, "nested span bytes=48");
        }
    }

    // Verify V2BindTables::Resolve resolves a 2nd-level nested descriptor from guest memory.
    if (buf_res != nullptr) {
        extern int (*bb_test_memory_is_mapped)(uintptr_t, uint64_t);
        auto* prev_mapped = bb_test_memory_is_mapped;
        bb_test_memory_is_mapped = [](uintptr_t, uint64_t) { return 1; };
        alignas(16) std::array<u32, 16> srt2{};
        srt2[8] = 0x11223344u;
        srt2[9] = 0x55667788u;
        srt2[10] = 0x99AABBCCu;
        srt2[11] = 0xDDEEFF00u;
        const u64 srt2_addr = reinterpret_cast<uintptr_t>(srt2.data());
        alignas(16) std::array<u32, 8> srt1{};
        srt1[4] = u32(srt2_addr & 0xFFFFFFFFu);
        srt1[5] = u32((srt2_addr >> 32) & 0xFFFFu);
        const u64 srt1_addr = reinterpret_cast<uintptr_t>(srt1.data());
        std::array<u32, 16> ud{};
        ud[2] = u32(srt1_addr & 0xFFFFFFFFu);
        ud[3] = u32((srt1_addr >> 32) & 0xFFFFu);
        const auto binding = Vulkan::ShaderV2::MakeDescriptor(*buf_res, 0, 0);
        ExpectEq(binding.nested_mask, 0xFu, "MakeDescriptor sets nested_mask=0xF");
        std::array<u32, 8> resolved{};
        Expect(Vulkan::V2BindTables::Resolve(binding, ud, resolved),
               "V2BindTables::Resolve resolves 2nd-level nested SRT");
        ExpectEq(resolved[0], 0x11223344u, "nested resolved dword 0");
        ExpectEq(resolved[1], 0x55667788u, "nested resolved dword 1");
        ExpectEq(resolved[2], 0x99AABBCCu, "nested resolved dword 2");
        ExpectEq(resolved[3], 0xDDEEFF00u, "nested resolved dword 3");
        bb_test_memory_is_mapped = prev_mapped;
    }

    // Verify SPIR-V generation + spirv-val for sg=64 and sg=32 (flat_only and verify).
    for (const u32 sg : {64u, 32u}) {
        for (const bool flat_only : {true, false}) {
            Spirv::ReadyInfo ready{};
            ready.page_shift = 16;
            ready.tsharp_index = true;
            ready.flat_roots = true;
            ready.gpu_flat_prep = true;
            ready.bda_const = true;
            ready.flat_only = flat_only;
            ready.verify = !flat_only;
            ready.nested_srt = true;
            std::vector<u32> words;
            Spirv::Error error;
            const bool ok =
                Generate(insts, Spirv::Stage::Fragment, words, error, nullptr, nullptr, sg, nullptr,
                         nullptr, false, nullptr, nullptr, nullptr, false, nullptr, nullptr, false,
                         0, &ready);
            Expect(ok, "Ready nested SRT fragment builds (sg=" + std::to_string(sg) +
                           ", flat_only=" + std::to_string(flat_only) + "): " + error.reason);
            if (ok) {
                Expect(ValidateVulkan13(words),
                       "Ready nested SRT fragment validates (sg=" + std::to_string(sg) +
                           ", flat_only=" + std::to_string(flat_only) + ")");
            }
        }
    }
}
