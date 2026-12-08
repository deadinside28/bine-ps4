// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2, step 5: the SPIR-V generator on synthetic programs. These tests build
// the whole pipeline (CFG, dominance, structured tree, SSA IR, resource plan) so the emitter is
// exercised through its real inputs: a multi-word scalar load (the regression that produced
// forward_reference for every result word but the first), a selection with phis, a loop, and the
// typed-buffer and unsupported-memory gates. Vulkan validation runs when SPIRV-Tools is linked.
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gcn/regs_raster.h"
#include "gcn/sharps.h"
#include "games/game_profile.h"
#include "render/shader_v2.h"
#include "render/v2_bind_tables.h"
#include "shader/v2/decode/gcn_register_model.h"
#include "render/v2_ready_gate.h"
#include "bbgpu/shaders/ready_flat_prep_comp.h"
// RuntimeInfo::Initialize memsets a struct with non-trivial members (stage unions with NSDMIs);
// the project's own TUs do not use -Wclass-memaccess, only this -Werror test does.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wclass-memaccess"
#endif
#include "shader/runtime_info.h"
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
#include "shader/core/shader_c_abi.h"
#include "shader/abi_v2/bindings.h"
#include "shader/v2/cfg/cfg.h"
#include "shader/v2/cfg/dominators.h"
#include "shader/v2/cfg/exec.h"
#include "shader/v2/cfg/exec_lift.h"
#include "shader/v2/cfg/loops.h"
#include "shader/v2/cfg/structure.h"
#include "shader/v2/decode/gcn_cfg_adapter.h"
#include "shader/v2/decode/isa.h"
#include "shader/v2/inject.h"
#include "shader/v2/decode/mimg_modifiers.h"
#include "shader/v2/ir/build.h"
#include "shader/v2/ir/dump.h"
#include "shader/v2/ir/local_predicate.h"
#include "shader/v2/pipeline.h"
#include "render/pipeline_store.h"
#include "shader/v2/plan/plan.h"
#include "shader/v2/plan/upscale_hints.h"
#include "shader/v2/spirv/spirv.h"

#include <spirv/unified1/GLSL.std.450.h>
#include <spirv/unified1/spirv.hpp11>

#ifdef BB_HAVE_SPIRV_TOOLS
#include <spirv-tools/libspirv.h>
#endif

namespace {

using namespace GcnV2;
using GcnInst = GcnV2::Inst;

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

GcnInst Make(std::string_view name, Encoding encoding, InstCategory category) {
    GcnInst inst;
    inst.name = name.data();
    inst.encoding = encoding;
    inst.length = 4;
    inst.format.inst_category = category;
    return inst;
}

GcnInst Branch(std::string_view name, s32 simm) {
    GcnInst inst = Make(name, Encoding::SOPP, InstCategory::FlowControl);
    inst.control.sopp.simm = simm;
    return inst;
}

void Src(GcnInst& inst, u32 index, OperandField field, u32 code,
         ScalarType type = ScalarType::Uint32) {
    inst.src[index].field = field;
    inst.src[index].code = code;
    inst.src[index].type = type;
    inst.src_count = std::max(inst.src_count, index + 1);
}

void Dst(GcnInst& inst, u32 index, OperandField field, u32 code,
         ScalarType type = ScalarType::Uint32) {
    inst.dst[index].field = field;
    inst.dst[index].code = code;
    inst.dst[index].type = type;
    inst.dst_count = std::max(inst.dst_count, index + 1);
}

Plan::Plan BuildPlanCompat(Ir::Program& program) {
    auto wrapped = CoreAbi::WrapExternalIr(program);
    const Ps4Abi::IrProgram abi = Ps4Abi::IrProgram::NonOwning(wrapped.get());
    return GcnV2::Plan::BuildPlan(abi);
}

Ps4Abi::UpscaleHints AnalyzeUpscaleCompat(Ir::Program& program, const Plan::Plan& plan,
                                          Spirv::Stage stage,
                                          const Spirv::VertexStageInfo* vertex,
                                          const Spirv::FragmentStageInfo* fragment) {
    auto wrapped = CoreAbi::WrapExternalIr(program);
    const Ps4Abi::IrProgram abi = Ps4Abi::IrProgram::NonOwning(wrapped.get());
    return GcnV2::Plan::AnalyzeUpscale(abi, plan, stage, vertex, fragment);
}

bool GenerateSpirvCompat(
    Ir::Program& program, const Cfg::Program& cfg, const Cfg::Dominators& dominators,
    const Cfg::Tree& tree, const Plan::Plan& plan, Spirv::Stage stage, std::vector<u32>& out,
    Spirv::Error* error = nullptr, const Spirv::VertexExportMap* exports = nullptr,
    u32 subgroup_size = 0, const Spirv::ComputeInfo* compute = nullptr,
    const Spirv::GeometryInfo* geometry = nullptr,
    const Spirv::TessellationInfo* tess = nullptr, u32 user_data_binding = 65535,
    const Spirv::VertexStageInfo* vertex = nullptr,
    const Spirv::FragmentStageInfo* fragment = nullptr, u32 user_data_mask = 0,
    bool user_data_vertex = false, bool buffer_offsets = true,
    const Spirv::FloatModes* float_modes = nullptr, const Inject::Program* injection = nullptr,
    const Spirv::BindlessInfo* bindless = nullptr, bool table = false, bool table_draw_id = false,
    u64 program_hash = 0, const Spirv::ReadyInfo* ready = nullptr,
    Ps4Abi::VsRole vs_role = Ps4Abi::VsRole::Unknown,
    const Ps4Abi::UpscaleHints* upscale = nullptr) {
    auto wrapped_ir = CoreAbi::WrapExternalIr(program);
    const Ps4Abi::IrProgram abi_ir = Ps4Abi::IrProgram::NonOwning(wrapped_ir.get());
    const Ps4Abi::CfgState abi_cfg{CoreAbi::WrapCfgCopy(cfg, dominators, tree)};
    return GcnV2::Spirv::Generate(
        abi_ir, abi_cfg, plan, stage, out, error, exports, subgroup_size, compute, geometry, tess,
        user_data_binding, vertex, fragment, user_data_mask, user_data_vertex, buffer_offsets,
        float_modes, injection, bindless, table, table_draw_id, program_hash, ready, vs_role,
        upscale);
}

bool RequiresWave64Compat(Ir::Program& program, const Plan::Plan& plan, Spirv::Stage stage) {
    auto wrapped = CoreAbi::WrapExternalIr(program);
    const Ps4Abi::IrProgram abi = Ps4Abi::IrProgram::NonOwning(wrapped.get());
    return GcnV2::RequiresWave64(abi, plan, stage);
}

bool Generate(std::span<const GcnInst> insts, Spirv::Stage stage, std::vector<u32>& words,
              Spirv::Error& error, Ir::Program* ir_out = nullptr,
              const Spirv::VertexExportMap* exports = nullptr, u32 subgroup_size = 64,
              const Spirv::ComputeInfo* compute = nullptr,
              const Spirv::GeometryInfo* geometry = nullptr, bool refusal_expected = false,
              const Spirv::TessellationInfo* tess = nullptr,
              const Spirv::VertexStageInfo* vertex = nullptr,
              const Spirv::FragmentStageInfo* fragment = nullptr, bool table = false,
              const Inject::Program* injection = nullptr,
              const Spirv::BindlessInfo* bindless = nullptr, bool table_draw_id = false,
              u64 program_hash = 0, const Spirv::ReadyInfo* ready = nullptr) {
    const auto flow_insts = CoreAbi::ToCfgFlowInsts(BuildGcnFlowInsts(insts));
    Cfg::Program cfg;
    Cfg::BuildError cfg_error;
    if (!Cfg::Build(flow_insts, cfg, &cfg_error)) {
        std::printf("FAIL: CFG: %s\n", cfg_error.message.c_str());
        ++failures;
        return false;
    }
    Cfg::AnalyzeExec(flow_insts, cfg);
    Cfg::Dominators dominators;
    Cfg::DomError dom_error;
    if (!Cfg::ComputeDominators(cfg, dominators, &dom_error)) {
        std::printf("FAIL: dominators: %s\n", dom_error.message.c_str());
        ++failures;
        return false;
    }
    Cfg::LoopInfo loops;
    Cfg::LoopError loop_error;
    if (!Cfg::FindLoops(cfg, dominators, loops, &loop_error)) {
        std::printf("FAIL: loops: %s\n", loop_error.message.c_str());
        ++failures;
        return false;
    }
    Cfg::Tree tree;
    Cfg::StructureError structure_error;
    if (!Cfg::Structure(cfg, dominators, loops, tree, &structure_error)) {
        std::printf("FAIL: structure: %s\n", structure_error.message.c_str());
        ++failures;
        return false;
    }
    Ir::Program ir;
    Ir::BuildError ir_error;
    {
        const Ps4Abi::CfgState abi_cfg{CoreAbi::WrapCfgCopy(cfg, dominators, tree)};
        Ps4Abi::IrProgram abi_ir;
        if (!Ir::BuildIr(insts, abi_cfg, abi_ir, &ir_error)) {
            std::printf("FAIL: IR: %s\n", ir_error.message.c_str());
            ++failures;
            return false;
        }
        ir = CoreAbi::UnwrapIr(abi_ir.Handle());
    }
    if (ir_out != nullptr) {
        *ir_out = ir;
    }
    const Plan::Plan plan = BuildPlanCompat(ir);
    const Ps4Abi::UpscaleHints upscale =
        stage == Spirv::Stage::Vertex
            ? AnalyzeUpscaleCompat(ir, plan, stage, vertex, fragment)
            : Ps4Abi::UpscaleHints{};
    if (!GenerateSpirvCompat(ir, cfg, dominators, tree, plan, stage, words, &error, exports,
                             subgroup_size, compute, geometry, tess, 65535, vertex, fragment, 0,
                             false, true, nullptr, injection, bindless, table, table_draw_id,
                             program_hash, ready, upscale.vs_role)) {
        if (refusal_expected) {
            return false;
        }
        std::printf("FAIL: SPIR-V refusal %s: %s\n", error.reason.c_str(),
                    error.detail.c_str());
        ++failures;
        return false;
    }
    if (refusal_expected) {
        std::printf("FAIL: expected a %s refusal, module generated\n", "geometry_state");
        ++failures;
        return false;
    }
    return true;
}

u32 CountOpcode(std::span<const u32> words, spv::Op opcode) {
    u32 count = 0;
    for (size_t at = 5; at < words.size();) {
        const u32 length = words[at] >> 16;
        if (length == 0 || at + length > words.size()) {
            break;
        }
        if ((words[at] & 0xffffu) == u32(opcode)) {
            ++count;
        }
        at += length;
    }
    return count;
}

/// The id of the OpFunction named `name` (via OpName), or 0.
u32 FunctionIdByName(std::span<const u32> words, std::string_view name) {
    for (size_t at = 5; at < words.size();) {
        const u32 length = words[at] >> 16;
        if (length == 0 || at + length > words.size()) {
            break;
        }
        if ((words[at] & 0xffffu) == u32(spv::Op::OpName) && length >= 3) {
            const auto* text = reinterpret_cast<const char*>(&words[at + 2]);
            if (std::string_view(text) == name) {
                return words[at + 1];
            }
        }
        at += length;
    }
    return 0;
}

/// OpFunctionCall instructions to `fn`.
u32 CountCallsTo(std::span<const u32> words, u32 fn) {
    u32 count = 0;
    for (size_t at = 5; at < words.size();) {
        const u32 length = words[at] >> 16;
        if (length == 0 || at + length > words.size()) {
            break;
        }
        if ((words[at] & 0xffffu) == u32(spv::Op::OpFunctionCall) && length >= 4 &&
            words[at + 3] == fn) {
            ++count;
        }
        at += length;
    }
    return count;
}

/// OpSelectionMerge instructions before the `nth` (1-based) OpFunctionCall to `fn`: how deep a
/// selection the call sits in, since each selection's merge instruction precedes its arms.
u32 SelectionsBeforeCall(std::span<const u32> words, u32 fn, u32 nth) {
    u32 selections = 0;
    u32 calls = 0;
    for (size_t at = 5; at < words.size();) {
        const u32 length = words[at] >> 16;
        if (length == 0 || at + length > words.size()) {
            break;
        }
        const u32 opcode = words[at] & 0xffffu;
        if (opcode == u32(spv::Op::OpSelectionMerge)) {
            ++selections;
        }
        if (opcode == u32(spv::Op::OpFunctionCall) && length >= 4 && words[at + 3] == fn &&
            ++calls == nth) {
            return selections;
        }
        at += length;
    }
    return selections;
}

/// Storage-buffer variables the module declares: the user-data record plus one per bound V#.
u32 CountStorageBufferVariables(std::span<const u32> words) {
    u32 count = 0;
    for (size_t at = 5; at < words.size();) {
        const u32 length = words[at] >> 16;
        if (length == 0 || at + length > words.size()) {
            break;
        }
        if ((words[at] & 0xffffu) == u32(spv::Op::OpVariable) && length >= 4 &&
            words[at + 3] == u32(spv::StorageClass::StorageBuffer)) {
            ++count;
        }
        at += length;
    }
    return count;
}

/// OpStore instructions that store the zero constant: the value a zero-format load produced,
/// written on to an untyped buffer store so the module must keep it.
u32 CountZeroStores(std::span<const u32> words) {
    std::vector<u32> zeros;
    for (size_t at = 5; at < words.size();) {
        const u32 length = words[at] >> 16;
        if (length == 0 || at + length > words.size()) {
            break;
        }
        if ((words[at] & 0xffffu) == u32(spv::Op::OpConstant) && length >= 4 &&
            words[at + 3] == 0) {
            zeros.push_back(words[at + 2]);
        }
        at += length;
    }
    u32 count = 0;
    for (size_t at = 5; at < words.size();) {
        const u32 length = words[at] >> 16;
        if (length == 0 || at + length > words.size()) {
            break;
        }
        if ((words[at] & 0xffffu) == u32(spv::Op::OpStore) && length >= 3 &&
            std::ranges::find(zeros, words[at + 2]) != zeros.end()) {
            ++count;
        }
        at += length;
    }
    return count;
}

/// The file operand of the module's OpSource, resolved through the OpString ids of the debug
/// section (the same scan the shader-mod layer does to name a module).
std::string SourceFileName(std::span<const u32> words) {
    std::unordered_map<u32, std::string> strings;
    for (size_t at = 5; at < words.size();) {
        const u32 count = words[at] >> 16;
        const u32 opcode = words[at] & 0xffffu;
        if (count == 0 || at + count > words.size() || opcode == u32(spv::Op::OpFunction)) {
            break;
        }
        if (opcode == u32(spv::Op::OpString) && count >= 3) {
            const char* text = reinterpret_cast<const char*>(&words[at + 2]);
            strings[words[at + 1]] = std::string{text, ::strnlen(text, (count - 2) * 4)};
        } else if (opcode == u32(spv::Op::OpSource) && count >= 4) {
            if (const auto it = strings.find(words[at + 3]); it != strings.end()) {
                return it->second;
            }
        }
        at += count;
    }
    return {};
}

/// The checkout holding tests/mods (build.sh exports BB_TEST_SOURCE_DIR).
std::filesystem::path SourceDir() {
    if (const char* env = std::getenv("BB_TEST_SOURCE_DIR"); env != nullptr && *env != '\0') {
        return std::filesystem::path{env};
    }
    std::error_code error;
    for (const char* candidate : {".", "..", "../..", "../../.."}) {
        const auto path = std::filesystem::absolute(candidate, error);
        if (!error && std::filesystem::is_directory(path / "tests" / "mods", error)) {
            return path;
        }
    }
    return {};
}

std::string ReadText(const std::filesystem::path& path) {
    std::ifstream file{path, std::ios::binary};
    return std::string{std::istreambuf_iterator<char>{file}, std::istreambuf_iterator<char>{}};
}

bool Validate(const std::vector<u32>& words) {
#ifdef BB_HAVE_SPIRV_TOOLS
    spv_context context = spvContextCreate(SPV_ENV_VULKAN_1_1);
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
#else
    (void)words;
    return true;
#endif
}

void TestProgramNameSource() {
    // A v2 module carries the GCN program's stable identity for the shader-mod layer: an
    // OpSource (language Unknown, version 0) whose File operand is an OpString
    // "GCN_<stage>_<16 hex pgm_hash>". The module bytes change with every translator revision;
    // the name does not, so a mod can be bound to the program rather than to a module hash.
    GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> insts{end};
    constexpr u64 hash = 0x0123456789abcdefull;
    std::vector<u32> words;
    Spirv::Error error;
    if (!Generate(insts, Spirv::Stage::Vertex, words, error, nullptr, nullptr, 64, nullptr,
                  nullptr, false, nullptr, nullptr, nullptr, false, nullptr, nullptr, false,
                  hash)) {
        return;
    }
    Expect(Validate(words), "program name: module validates");
    ExpectEq(CountOpcode(words, spv::Op::OpSource), 1, "program name: one OpSource");
    ExpectEq(CountOpcode(words, spv::Op::OpString), 1, "program name: one OpString");
    const std::string name = SourceFileName(words);
    if (name != "GCN_VS_0123456789abcdef") {
        std::printf("FAIL: program name: OpSource file \"%s\"\n", name.c_str());
        ++failures;
    }
    // Without a hash (the compile-only callers) the module keeps no source line; the name is
    // opt-in module content, not a default the old callers suddenly pay for.
    std::vector<u32> unnamed;
    if (Generate(insts, Spirv::Stage::Vertex, unnamed, error)) {
        ExpectEq(CountOpcode(unnamed, spv::Op::OpSource), 0, "program name: no hash, no OpSource");
    }
}

void TestMultiWordScalarLoad() {
    // S_LOAD_DWORDX4 defines s8..s11. Before the fix only word 0 received an SSA value and
    // every use of s9..s11 failed generation with "forward_reference".
    GcnInst load = Make("S_LOAD_DWORDX4", Encoding::SMRD, InstCategory::ScalarMemory);
    load.control.smrd.imm = 1;
    load.control.smrd.offset = 0;
    load.control.smrd.count = 4;
    Src(load, 0, OperandField::ScalarGPR, 0);
    Dst(load, 0, OperandField::ScalarGPR, 8);

    GcnInst mul = Make("V_MUL_F32", Encoding::VOP2, InstCategory::VectorALU);
    mul.format.inst_class = InstClass::VectorFpArith32;
    Src(mul, 0, OperandField::ScalarGPR, 11, ScalarType::Float32);
    Src(mul, 1, OperandField::ScalarGPR, 10, ScalarType::Float32);
    Dst(mul, 0, OperandField::VectorGPR, 0, ScalarType::Float32);

    GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> insts{load, mul, end};

    std::vector<u32> words;
    Spirv::Error error;
    Ir::Program ir;
    if (!Generate(insts, Spirv::Stage::Vertex, words, error, &ir)) {
        return;
    }
    Expect(!words.empty(), "multiword load: module produced");
    ExpectEq(words.front(), 0x07230203u, "multiword load: SPIR-V magic");
    Expect(Validate(words), "multiword load: module validates");

    u32 nodes = 0;
    u32 group = 0;
    for (const Ir::Block& block : ir.blocks) {
        for (const Ir::Inst& inst : block.insts) {
            if (!Ir::IsMemoryOp(inst.op) || inst.imm >= ir.mem.size()) {
                continue;
            }
            const Ir::MemInfo& mem = ir.mem[inst.imm];
            if (mem.kind != Ir::MemKind::ScalarLoad) {
                continue;
            }
            if (nodes == 0) {
                group = mem.group;
                ExpectEq(mem.group, inst.imm, "multiword load: first word owns its group");
            } else {
                ExpectEq(mem.group, group, "multiword load: all words share the group");
            }
            ++nodes;
        }
    }
    ExpectEq(nodes, 4, "multiword load: four typed words");
}

void TestSelectionWithPhi() {
    // 0: s0 = 1; 4: if SCC1 -> 12 else 8; 8: v0 = 1; 12: v1 = v0; 16: end.
    GcnInst set_scc = Make("S_CMP_EQ_U32", Encoding::SOPC, InstCategory::ScalarALU);
    Src(set_scc, 0, OperandField::ScalarGPR, 0);
    Src(set_scc, 1, OperandField::ScalarGPR, 0);
    GcnInst branch = Branch("S_CBRANCH_SCC1", 1); // 4 -> 12, else 8
    GcnInst mov_then = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(mov_then, 0, OperandField::LiteralConst, 7);
    Dst(mov_then, 0, OperandField::VectorGPR, 0);
    GcnInst mov_join = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(mov_join, 0, OperandField::VectorGPR, 0);
    Dst(mov_join, 0, OperandField::VectorGPR, 1);
    GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> insts{set_scc, branch, mov_then, mov_join, end};

    std::vector<u32> words;
    Spirv::Error error;
    if (!Generate(insts, Spirv::Stage::Vertex, words, error)) {
        return;
    }
    Expect(Validate(words), "diamond: module validates");
}

void TestLoop() {
    // 0: s0 = 0 (header); 4: if SCC1 -> 12 else 8; 8: branch -> 0; 12: end.
    GcnInst header = Make("S_MOV_B32", Encoding::SOP1, InstCategory::ScalarALU);
    Src(header, 0, OperandField::LiteralConst, 0);
    Dst(header, 0, OperandField::ScalarGPR, 0);
    GcnInst branch = Branch("S_CBRANCH_SCC1", 1);
    GcnInst back = Branch("S_BRANCH", -3);
    GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> insts{header, branch, back, end};

    std::vector<u32> words;
    Spirv::Error error;
    if (!Generate(insts, Spirv::Stage::Vertex, words, error)) {
        return;
    }
    Expect(Validate(words), "loop: module validates");
}

void TestLoopMultipleBreaks() {
    // A rotated GCN loop header (the shape of Bloodborne's 42f2a521): 4: if SCC1 -> 12 (body)
    // else 8 (guard); 8: if SCC0 -> 32 (break) else 12 (body); the body has two more breaks to
    // the same exit and branches back to 4. Every path leaves through 32, so the header's
    // post-dominator is the loop merge; the old structurer emitted 12 from the header's taken
    // arm and again from the guard and the whole program fell back to the state machine. Three
    // break edges must still end in one structural loop merge.
    GcnInst set = Make("S_MOV_B32", Encoding::SOP1, InstCategory::ScalarALU);
    Src(set, 0, OperandField::LiteralConst, 0);
    Dst(set, 0, OperandField::ScalarGPR, 0);
    GcnInst header = Branch("S_CBRANCH_SCC1", 1); // 4 -> 12, else 8
    GcnInst guard = Branch("S_CBRANCH_SCC0", 5);  // 8 -> 32, else 12
    GcnInst body = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(body, 0, OperandField::LiteralConst, 1);
    Dst(body, 0, OperandField::VectorGPR, 0);
    GcnInst take_break = Branch("S_CBRANCH_SCC0", 3); // 16 -> 32, else 20
    GcnInst body2 = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(body2, 0, OperandField::LiteralConst, 2);
    Dst(body2, 0, OperandField::VectorGPR, 1);
    GcnInst take_break2 = Branch("S_CBRANCH_SCC0", 1); // 24 -> 32, else 28
    GcnInst back = Branch("S_BRANCH", -7);               // 28 -> 4
    GcnInst after = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(after, 0, OperandField::LiteralConst, 3);
    Dst(after, 0, OperandField::VectorGPR, 2);
    GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> insts{set,        header, guard,       body, take_break,
                                     body2,      take_break2, back,  after, end};

    std::vector<u32> words;
    Spirv::Error error;
    if (!Generate(insts, Spirv::Stage::Vertex, words, error)) {
        return;
    }
    Expect(CountOpcode(words, spv::Op::OpSwitch) == 0,
           "loop with several breaks: no state-machine switch");
    Expect(Validate(words), "loop with several breaks: module validates");
}

void TestStateMachine() {
    // An irreducible SCC with two entries (0 -> 8 and 16 -> 4). s0 is defined in block 4 and
    // crosses the SCC join through a phi at 8; the state machine must keep it in a Function
    // variable because the switch, not block 4, is the emitted predecessor of block 8.
    GcnInst enter = Branch("S_CBRANCH_SCC0", 1); // 0 -> 8, else 4
    GcnInst set = Make("S_MOV_B32", Encoding::SOP1, InstCategory::ScalarALU);
    Src(set, 0, OperandField::LiteralConst, 1);
    Dst(set, 0, OperandField::ScalarGPR, 0);
    GcnInst join = Branch("S_BRANCH", 0); // 8 -> 12
    GcnInst read = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(read, 0, OperandField::ScalarGPR, 0);
    Dst(read, 0, OperandField::VectorGPR, 1);
    GcnInst back = Branch("S_CBRANCH_SCC1", -4); // 16 -> 4, else 20
    GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> insts{enter, set, join, read, back, end};

    std::vector<u32> words;
    Spirv::Error error;
    Expect(Generate(insts, Spirv::Stage::Vertex, words, error),
           "irreducible state machine: generated");
    Expect(Validate(words), "irreducible state machine: module validates");
}

bool BuildPipeline(std::span<const GcnInst> insts, Cfg::Program& cfg, Cfg::Dominators& dominators,
                   Cfg::Tree& tree, Ir::Program& ir);

void TestSharedMerge() {
    // Both selections join at the same block: 0 cmp, 1 if -> 6 else 2; 2 else arm,
    // 3 branch -> 6; 4 nested if -> 6 else 5; 5 then arm; 6 join; 7 end. SPIR-V allows one
    // merge block per construct, so the nested selection needs a split merge that still
    // validates and keeps the join values.
    GcnInst cmp = Make("S_CMP_EQ_U32", Encoding::SOPC, InstCategory::ScalarALU);
    Src(cmp, 0, OperandField::ScalarGPR, 0);
    Src(cmp, 1, OperandField::ScalarGPR, 0);
    GcnInst outer = Branch("S_CBRANCH_SCC1", 4); // 1 -> 6, else 2
    GcnInst else_mov = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(else_mov, 0, OperandField::LiteralConst, 1);
    Dst(else_mov, 0, OperandField::VectorGPR, 0);
    GcnInst skip = Branch("S_BRANCH", 2); // 3 -> 6
    GcnInst inner = Branch("S_CBRANCH_SCC1", 1); // 4 -> 6, else 5
    GcnInst then_mov = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(then_mov, 0, OperandField::LiteralConst, 2);
    Dst(then_mov, 0, OperandField::VectorGPR, 1);
    GcnInst join_mov = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(join_mov, 0, OperandField::LiteralConst, 3);
    Dst(join_mov, 0, OperandField::VectorGPR, 2);
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> insts{cmp, outer, else_mov, skip, inner, then_mov, join_mov, end};

    Cfg::Program cfg;
    Cfg::Dominators dominators;
    Cfg::Tree tree;
    Ir::Program ir;
    if (!BuildPipeline(insts, cfg, dominators, tree, ir)) {
        return;
    }
    const Plan::Plan plan = BuildPlanCompat(ir);
    std::vector<u32> words;
    Spirv::Error error;
    if (!GenerateSpirvCompat(ir, cfg, dominators, tree, plan, Spirv::Stage::Vertex, words, &error)) {
        std::printf("FAIL: shared merge: %s %s\n", error.reason.c_str(), error.detail.c_str());
        ++failures;
        return;
    }
    Expect(Validate(words), "shared merge: module validates");
}

void TestSharedMergeWithLoop() {
    // An if and a loop nested in its then arm join at the same block: 0 cmp, 1 if -> 4 else 2;
    // 2 else arm, 3 branch -> 8; 4 loop header; 5 exit -> 8; 6 body; 7 branch -> 4; 8 join.
    // The loop must not take the shared merge from the outer if: its structural edge to the
    // merge would bypass the if's split and pull the code after the join into its construct.
    GcnInst cmp = Make("S_CMP_EQ_U32", Encoding::SOPC, InstCategory::ScalarALU);
    Src(cmp, 0, OperandField::ScalarGPR, 0);
    Src(cmp, 1, OperandField::ScalarGPR, 0);
    GcnInst outer = Branch("S_CBRANCH_SCC1", 2); // 1 -> 4, else 2
    GcnInst else_mov = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(else_mov, 0, OperandField::LiteralConst, 1);
    Dst(else_mov, 0, OperandField::VectorGPR, 0);
    GcnInst skip = Branch("S_BRANCH", 4); // 3 -> 8
    GcnInst header = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(header, 0, OperandField::LiteralConst, 2);
    Dst(header, 0, OperandField::VectorGPR, 1);
    GcnInst exit = Branch("S_CBRANCH_SCC1", 2); // 5 -> 8, else 6
    GcnInst body = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(body, 0, OperandField::LiteralConst, 3);
    Dst(body, 0, OperandField::VectorGPR, 2);
    GcnInst back = Branch("S_BRANCH", -4); // 7 -> 4
    GcnInst join_mov = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(join_mov, 0, OperandField::LiteralConst, 4);
    Dst(join_mov, 0, OperandField::VectorGPR, 3);
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> insts{cmp,      outer, else_mov, skip, header,
                                     exit,     body,  back,     join_mov, end};

    Cfg::Program cfg;
    Cfg::Dominators dominators;
    Cfg::Tree tree;
    Ir::Program ir;
    if (!BuildPipeline(insts, cfg, dominators, tree, ir)) {
        return;
    }
    const Plan::Plan plan = BuildPlanCompat(ir);
    std::vector<u32> words;
    Spirv::Error error;
    if (!GenerateSpirvCompat(ir, cfg, dominators, tree, plan, Spirv::Stage::Vertex, words, &error)) {
        std::printf("FAIL: shared merge with loop: %s %s\n", error.reason.c_str(),
                    error.detail.c_str());
        ++failures;
        return;
    }
    Expect(Validate(words), "shared merge with loop: module validates");
}

bool BuildPipeline(std::span<const GcnInst> insts, Cfg::Program& cfg, Cfg::Dominators& dominators,
                   Cfg::Tree& tree, Ir::Program& ir) {
    const auto flow_insts = CoreAbi::ToCfgFlowInsts(BuildGcnFlowInsts(insts));
    Cfg::BuildError cfg_error;
    if (!Cfg::Build(flow_insts, cfg, &cfg_error)) {
        std::printf("FAIL: CFG: %s\n", cfg_error.message.c_str());
        ++failures;
        return false;
    }
    Cfg::AnalyzeExec(flow_insts, cfg);
    Cfg::DomError dom_error;
    if (!Cfg::ComputeDominators(cfg, dominators, &dom_error)) {
        std::printf("FAIL: dominators: %s\n", dom_error.message.c_str());
        ++failures;
        return false;
    }
    Cfg::LoopInfo loops;
    Cfg::LoopError loop_error;
    if (!Cfg::FindLoops(cfg, dominators, loops, &loop_error)) {
        std::printf("FAIL: loops: %s\n", loop_error.message.c_str());
        ++failures;
        return false;
    }
    Cfg::StructureError structure_error;
    if (!Cfg::Structure(cfg, dominators, loops, tree, &structure_error)) {
        std::printf("FAIL: structure: %s\n", structure_error.message.c_str());
        ++failures;
        return false;
    }
    Ir::BuildError ir_error;
    {
        const Ps4Abi::CfgState abi_cfg{CoreAbi::WrapCfgCopy(cfg, dominators, tree)};
        Ps4Abi::IrProgram abi_ir;
        if (!Ir::BuildIr(insts, abi_cfg, abi_ir, &ir_error)) {
            std::printf("FAIL: IR: %s\n", ir_error.message.c_str());
            ++failures;
            return false;
        }
        ir = CoreAbi::UnwrapIr(abi_ir.Handle());
    }
    return true;
}

u32 CountGlsl(std::span<const u32> words, u32 inst);
u32 CountNoContraction(std::span<const u32> words);

void TestPackNormU16() {
    // V_CVT_PKNORM_U16_F32 used to emit OpUConvert(U32, OpConvertFToU(U32, ...)), which
    // spirv-val rejects because UConvert must change the bit width.
    GcnInst mov_a = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(mov_a, 0, OperandField::LiteralConst, 0x3f000000u, ScalarType::Float32);
    Dst(mov_a, 0, OperandField::VectorGPR, 0, ScalarType::Float32);
    GcnInst mov_b = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(mov_b, 0, OperandField::LiteralConst, 0x3e800000u, ScalarType::Float32);
    Dst(mov_b, 0, OperandField::VectorGPR, 1, ScalarType::Float32);
    GcnInst pack = Make("V_CVT_PKNORM_U16_F32", Encoding::VOP2, InstCategory::VectorALU);
    Src(pack, 0, OperandField::VectorGPR, 0, ScalarType::Float32);
    Src(pack, 1, OperandField::VectorGPR, 1, ScalarType::Float32);
    Dst(pack, 0, OperandField::VectorGPR, 2);
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> insts{mov_a, mov_b, pack, end};

    std::vector<u32> words;
    Spirv::Error error;
    if (!Generate(insts, Spirv::Stage::Fragment, words, error)) {
        return;
    }
    ExpectEq(CountGlsl(words, GLSLstd450PackUnorm2x16), 1,
             "pack norm u16: one GLSL PackUnorm2x16");
    Expect(Validate(words), "pack norm u16: module validates");
}

void TestPackRounding() {
    // V_CVT_PK_U8_F32: the old frontend rounds to nearest even, clamps to [0, 255] and only
    // then turns a NaN source into 0. The previous v2 sequence added 0.5 and truncated, which
    // rounds an exact tie up where the old path rounds it to even.
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    {
        GcnInst pack = Make("V_CVT_PK_U8_F32", Encoding::VOP3, InstCategory::VectorALU);
        Src(pack, 0, OperandField::VectorGPR, 0, ScalarType::Float32);
        Src(pack, 1, OperandField::VectorGPR, 1);
        Src(pack, 2, OperandField::VectorGPR, 2);
        Dst(pack, 0, OperandField::VectorGPR, 3);
        const std::vector<GcnInst> insts{pack, end};
        std::vector<u32> words;
        Spirv::Error error;
        if (Generate(insts, Spirv::Stage::Vertex, words, error)) {
            ExpectEq(CountGlsl(words, GLSLstd450RoundEven), 1,
                     "V_CVT_PK_U8_F32: one GLSL RoundEven");
            ExpectEq(CountOpcode(words, spv::Op::OpConvertFToU), 1,
                     "V_CVT_PK_U8_F32: one OpConvertFToU");
            Expect(Validate(words), "V_CVT_PK_U8_F32: module validates");
        }
    }
    {
        GcnInst pack = Make("V_CVT_PKNORM_I16_F32", Encoding::VOP2, InstCategory::VectorALU);
        Src(pack, 0, OperandField::VectorGPR, 0, ScalarType::Float32);
        Src(pack, 1, OperandField::VectorGPR, 1, ScalarType::Float32);
        Dst(pack, 0, OperandField::VectorGPR, 2);
        const std::vector<GcnInst> insts{pack, end};
        std::vector<u32> words;
        Spirv::Error error;
        if (Generate(insts, Spirv::Stage::Vertex, words, error)) {
            ExpectEq(CountGlsl(words, GLSLstd450PackSnorm2x16), 1,
                     "V_CVT_PKNORM_I16_F32: one GLSL PackSnorm2x16");
            Expect(Validate(words), "V_CVT_PKNORM_I16_F32: module validates");
        }
    }
}

void TestMadNoContraction() {
    // The old backend marks every FPAdd/FPSub/FPMul/FPFma NoContraction so the host compiler
    // cannot fuse a V_MAD_F32 (GCN rounds the product before the add). Without the decoration
    // RADV contracted the pair in the v2 modules and inFAMOUS's iterative particle compute
    // diverged by a ULP per iteration.
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    {
        GcnInst mad = Make("V_MAD_F32", Encoding::VOP3, InstCategory::VectorALU);
        Src(mad, 0, OperandField::VectorGPR, 0, ScalarType::Float32);
        Src(mad, 1, OperandField::VectorGPR, 1, ScalarType::Float32);
        Src(mad, 2, OperandField::VectorGPR, 2, ScalarType::Float32);
        Dst(mad, 0, OperandField::VectorGPR, 3, ScalarType::Float32);
        const std::vector<GcnInst> insts{mad, end};
        std::vector<u32> words;
        Spirv::Error error;
        if (Generate(insts, Spirv::Stage::Vertex, words, error)) {
            ExpectEq(CountNoContraction(words), 2,
                     "V_MAD_F32: the OpFMul and the OpFAdd are NoContraction");
            Expect(Validate(words), "V_MAD_F32: module validates");
        }
    }
    {
        GcnInst madak = Make("V_MADAK_F32", Encoding::VOP2, InstCategory::VectorALU);
        Src(madak, 0, OperandField::VectorGPR, 0, ScalarType::Float32);
        Src(madak, 1, OperandField::VectorGPR, 1, ScalarType::Float32);
        Src(madak, 2, OperandField::LiteralConst, 0x3f800000u, ScalarType::Float32);
        Dst(madak, 0, OperandField::VectorGPR, 2, ScalarType::Float32);
        const std::vector<GcnInst> insts{madak, end};
        std::vector<u32> words;
        Spirv::Error error;
        if (Generate(insts, Spirv::Stage::Vertex, words, error)) {
            ExpectEq(CountNoContraction(words), 1, "V_MADAK_F32: the GLSL Fma is NoContraction");
            Expect(Validate(words), "V_MADAK_F32: module validates");
        }
    }
}

void TestSignedShiftAndAdd() {
    // The signed intermediate must be bit-cast to the IR result type before OpIAdd. Without
    // recording its SPIR-V type the emitter produced OpIAdd %uint with an %int operand.
    GcnInst mov_a = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(mov_a, 0, OperandField::LiteralConst, 8);
    Dst(mov_a, 0, OperandField::VectorGPR, 1, ScalarType::Sint32);
    GcnInst mov_s = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(mov_s, 0, OperandField::LiteralConst, 1);
    Dst(mov_s, 0, OperandField::VectorGPR, 0, ScalarType::Sint32);
    GcnInst shr = Make("V_ASHRREV_I32", Encoding::VOP2, InstCategory::VectorALU);
    Src(shr, 0, OperandField::VectorGPR, 0, ScalarType::Sint32);
    Src(shr, 1, OperandField::VectorGPR, 1, ScalarType::Sint32);
    Dst(shr, 0, OperandField::VectorGPR, 2, ScalarType::Sint32);
    GcnInst add = Make("V_ADD_I32", Encoding::VOP2, InstCategory::VectorALU);
    Src(add, 0, OperandField::VectorGPR, 2, ScalarType::Sint32);
    Src(add, 1, OperandField::VectorGPR, 1, ScalarType::Sint32);
    Dst(add, 0, OperandField::VectorGPR, 3, ScalarType::Sint32);
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> insts{mov_a, mov_s, shr, add, end};

    std::vector<u32> words;
    Spirv::Error error;
    if (!Generate(insts, Spirv::Stage::Vertex, words, error)) {
        return;
    }
    Expect(Validate(words), "signed shift then add: module validates");
}

void TestBitCmpB64() {
    // The bit position is a 32-bit SGPR; passing a B64 value to the emitter's shift path
    // would now be refused by the bitcast-width guard.
    GcnInst cmp = Make("S_BITCMP1_B64", Encoding::SOPC, InstCategory::ScalarALU);
    Src(cmp, 0, OperandField::ScalarGPR, 0, ScalarType::Uint64);
    Src(cmp, 1, OperandField::ScalarGPR, 2);
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> insts{cmp, end};

    std::vector<u32> words;
    Spirv::Error error;
    if (!Generate(insts, Spirv::Stage::Vertex, words, error)) {
        return;
    }
    Expect(Validate(words), "64-bit bit compare: module validates");
}

void TestVectorShiftB64() {
    // V_LSHL_B64 takes the value in a VGPR pair and the shift count in one 32-bit VGPR.
    GcnInst mov_lo = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(mov_lo, 0, OperandField::LiteralConst, 1);
    Dst(mov_lo, 0, OperandField::VectorGPR, 0);
    GcnInst mov_hi = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(mov_hi, 0, OperandField::LiteralConst, 0);
    Dst(mov_hi, 0, OperandField::VectorGPR, 1);
    GcnInst mov_shift = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(mov_shift, 0, OperandField::LiteralConst, 3);
    Dst(mov_shift, 0, OperandField::VectorGPR, 4);
    GcnInst shl = Make("V_LSHL_B64", Encoding::VOP2, InstCategory::VectorALU);
    Src(shl, 0, OperandField::VectorGPR, 0, ScalarType::Uint64);
    Src(shl, 1, OperandField::VectorGPR, 4);
    Dst(shl, 0, OperandField::VectorGPR, 2, ScalarType::Uint64);
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> insts{mov_lo, mov_hi, mov_shift, shl, end};

    std::vector<u32> words;
    Spirv::Error error;
    if (!Generate(insts, Spirv::Stage::Vertex, words, error)) {
        return;
    }
    Expect(Validate(words), "vector 64-bit shift: module validates");
}

bool HasDescriptorBinding(std::span<const u32> words, u32 set, u32 binding) {
    for (size_t at = 5; at + 3 < words.size();) {
        const u32 length = words[at] >> 16;
        if (length == 0 || at + length > words.size()) {
            break;
        }
        if ((words[at] & 0xffffu) == u32(spv::Op::OpDecorate) &&
            words[at + 2] == u32(spv::Decoration::DescriptorSet) && words[at + 3] == set) {
            const u32 target = words[at + 1];
            for (size_t other = 5; other + 3 < words.size();) {
                const u32 other_length = words[other] >> 16;
                if (other_length == 0 || other + other_length > words.size()) {
                    break;
                }
                if ((words[other] & 0xffffu) == u32(spv::Op::OpDecorate) &&
                    words[other + 1] == target &&
                    words[other + 2] == u32(spv::Decoration::Binding) &&
                    words[other + 3] == binding) {
                    return true;
                }
                other += other_length;
            }
        }
        at += length;
    }
    return false;
}

void TestByteBufferLoad() {
    // BUFFER_LOAD_UBYTE reads one byte and zero-extends it into a dword. The storage buffer
    // holds dwords, so the emitter must load the containing dword and extract the byte.
    GcnInst load = Make("BUFFER_LOAD_UBYTE", Encoding::MUBUF, InstCategory::VectorMemory);
    load.control.mubuf.count = 1;
    load.control.mubuf.size = 1;
    load.control.mubuf.offset = 0;
    Src(load, 0, OperandField::VectorGPR, 0); // vaddr
    Src(load, 1, OperandField::VectorGPR, 4); // vdata
    Src(load, 2, OperandField::ScalarGPR, 4); // V#
    Src(load, 3, OperandField::ScalarGPR, 8); // soffset
    Dst(load, 0, OperandField::VectorGPR, 4);
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> insts{load, end};

    std::vector<u32> words;
    Spirv::Error error;
    if (!Generate(insts, Spirv::Stage::Fragment, words, error)) {
        return;
    }
    Expect(Validate(words), "byte buffer load: module validates");
}

bool HasCapability(std::span<const u32> words, spv::Capability capability) {
    for (size_t at = 5; at + 1 < words.size();) {
        const u32 length = words[at] >> 16;
        if (length == 0 || at + length > words.size()) {
            return false;
        }
        if ((words[at] & 0xffffu) == u32(spv::Op::OpCapability) &&
            words[at + 1] == u32(capability)) {
            return true;
        }
        at += length;
    }
    return false;
}

void TestTableModule() {
    // BB_V2_TABLE: a buffer load outside the descriptor path reads its V# from the set-2 row
    // through a buffer device address. Sirit caches type declarations, so the row's `runtime
    // array of u32` and the plain buffer struct shared one id; decorating both gave "decorated
    // with ArrayStride multiple times" and every table module failed validation.
    GcnInst load = Make("BUFFER_LOAD_UBYTE", Encoding::MUBUF, InstCategory::VectorMemory);
    load.control.mubuf.count = 1;
    load.control.mubuf.size = 1;
    load.control.mubuf.offset = 0;
    Src(load, 0, OperandField::VectorGPR, 0);
    Src(load, 1, OperandField::VectorGPR, 4);
    Src(load, 2, OperandField::ScalarGPR, 4);
    Src(load, 3, OperandField::ScalarGPR, 8);
    Dst(load, 0, OperandField::VectorGPR, 4);
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> insts{load, end};

    std::vector<u32> words;
    Spirv::Error error;
    if (!Generate(insts, Spirv::Stage::Fragment, words, error, nullptr, nullptr, 64, nullptr,
                  nullptr, false, nullptr, nullptr, nullptr, true)) {
        return;
    }
    Expect(Validate(words), "table module validates");
    Expect(HasDescriptorBinding(words, Shader::AbiV2::TableSet, Shader::AbiV2::TableBinding),
           "table module reads the set-2 row");
    Expect(HasCapability(words, spv::Capability::PhysicalStorageBufferAddresses),
           "table module uses a buffer device address");
}

bool HasDecoration(std::span<const u32> words, spv::Decoration decoration);

void TestTableDrawIdModule() {
    // BB_V2_TABLE_DRAW_ID: the vertex stage reads the pushed base row plus gl_DrawID and writes
    // it to the flat varying the fragment stage reads (DrawIndex is vertex-stage only). The
    // capability is declared only by the module that reads the builtin.
    GcnInst load = Make("BUFFER_LOAD_UBYTE", Encoding::MUBUF, InstCategory::VectorMemory);
    load.control.mubuf.count = 1;
    load.control.mubuf.size = 1;
    load.control.mubuf.offset = 0;
    Src(load, 0, OperandField::VectorGPR, 0);
    Src(load, 1, OperandField::VectorGPR, 4);
    Src(load, 2, OperandField::ScalarGPR, 4);
    Src(load, 3, OperandField::ScalarGPR, 8);
    Dst(load, 0, OperandField::VectorGPR, 4);
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> insts{load, end};

    for (const Spirv::Stage stage : {Spirv::Stage::Vertex, Spirv::Stage::Fragment}) {
        std::vector<u32> words;
        Spirv::Error error;
        if (!Generate(insts, stage, words, error, nullptr, nullptr, 64, nullptr, nullptr, false,
                      nullptr, nullptr, nullptr, true, nullptr, nullptr, true)) {
            continue;
        }
        const bool vertex = stage == Spirv::Stage::Vertex;
        Expect(Validate(words), vertex ? "table draw-id vertex module validates"
                                      : "table draw-id fragment module validates");
        // Both halves of the interface carry Flat: the fragment input requires it for an
        // integer varying, and the vertex output names the same decoration.
        Expect(HasDecoration(words, spv::Decoration::Flat),
               vertex ? "the vertex stage writes the row varying flat"
                      : "the fragment stage reads the row as a flat varying");
        Expect(vertex == HasCapability(words, spv::Capability::DrawParameters),
               "only the vertex module declares DrawParameters");
    }
}

bool HasExtension(std::span<const u32> words, std::string_view name) {
    for (size_t at = 5; at + 1 < words.size();) {
        const u32 length = words[at] >> 16;
        if (length == 0 || at + length > words.size()) {
            return false;
        }
        if ((words[at] & 0xffffu) == u32(spv::Op::OpExtension)) {
            const char* text = reinterpret_cast<const char*>(&words[at + 1]);
            const std::string_view raw(text, size_t(length - 1) * 4);
            if (raw.substr(0, raw.find('\0')) == name) {
                return true;
            }
        }
        at += length;
    }
    return false;
}

bool HasDecoration(std::span<const u32> words, spv::Decoration decoration) {
    for (size_t at = 5; at + 1 < words.size();) {
        const u32 length = words[at] >> 16;
        if (length == 0 || at + length > words.size()) {
            return false;
        }
        if ((words[at] & 0xffffu) == u32(spv::Op::OpDecorate) && length >= 3 &&
            words[at + 2] == u32(decoration)) {
            return true;
        }
        at += length;
    }
    return false;
}

/// The element width of a store written through a narrowed buffer view: the OpStore's object
/// must be the OpUConvert into a U8/U16 type. Returns 0 when the module stores no narrowed value.
u32 StoredNarrowWidth(std::span<const u32> words) {
    std::unordered_map<u32, u32> int_width;
    std::unordered_map<u32, u32> convert_type;
    std::vector<u32> stored_objects;
    for (size_t at = 5; at + 1 < words.size();) {
        const u32 length = words[at] >> 16;
        if (length == 0 || at + length > words.size()) {
            break;
        }
        const u32 opcode = words[at] & 0xffffu;
        if (opcode == u32(spv::Op::OpTypeInt) && length >= 4) {
            int_width[words[at + 1]] = words[at + 2];
        } else if (opcode == u32(spv::Op::OpUConvert) && length >= 4) {
            convert_type[words[at + 2]] = words[at + 1];
        } else if (opcode == u32(spv::Op::OpStore) && length >= 3) {
            stored_objects.push_back(words[at + 2]);
        }
        at += length;
    }
    for (const u32 object : stored_objects) {
        const auto convert = convert_type.find(object);
        if (convert == convert_type.end()) {
            continue;
        }
        const auto width = int_width.find(convert->second);
        if (width != int_width.end()) {
            return width->second;
        }
    }
    return 0;
}

bool HasArrayStride(std::span<const u32> words, u32 stride) {
    for (size_t at = 5; at + 1 < words.size();) {
        const u32 length = words[at] >> 16;
        if (length == 0 || at + length > words.size()) {
            break;
        }
        if ((words[at] & 0xffffu) == u32(spv::Op::OpDecorate) && length >= 4 &&
            words[at + 2] == u32(spv::Decoration::ArrayStride) && words[at + 3] == stride) {
            return true;
        }
        at += length;
    }
    return false;
}

GcnInst MakeBufferStore(std::string_view name, u32 size) {
    GcnInst store = Make(name, Encoding::MUBUF, InstCategory::VectorMemory);
    store.control.mubuf.count = 1;
    store.control.mubuf.size = size;
    store.control.mubuf.offset = 0;
    Src(store, 0, OperandField::VectorGPR, 0); // vaddr
    Src(store, 1, OperandField::VectorGPR, 4); // vdata: the value, upper bits must not be written
    Src(store, 2, OperandField::ScalarGPR, 4); // V#
    Src(store, 3, OperandField::ScalarGPR, 8); // soffset
    return store;
}

void TestBufferSubDwordStore() {
    // BUFFER_STORE_BYTE/SHORT must write one element through a narrowed view. A dword store of
    // the source VGPR clobbers the neighbouring bytes of the containing dword, which is exactly
    // the compute mismatch (cs 58652d72 wrote the upper 16 bits of each short).
    for (const auto& [name, size, width] :
         {std::tuple{"BUFFER_STORE_BYTE", 1u, 8u}, std::tuple{"BUFFER_STORE_SHORT", 2u, 16u}}) {
        const GcnInst store = MakeBufferStore(name, size);
        const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
        const std::vector<GcnInst> insts{store, end};

        std::vector<u32> words;
        Spirv::Error error;
        if (!Generate(insts, Spirv::Stage::Fragment, words, error)) {
            return;
        }
        const std::string what = std::string(name) + ": ";
        Expect(Validate(words), what + "module validates");
        ExpectEq(StoredNarrowWidth(words), width, what + "the store writes the element width");
        Expect(HasArrayStride(words, size), what + "the storage view has the element stride");
        Expect(HasCapability(words, size == 1 ? spv::Capability::StorageBuffer8BitAccess
                                              : spv::Capability::StorageBuffer16BitAccess),
               what + "declares the 8/16-bit storage capability");
        Expect(HasExtension(words, size == 1 ? "SPV_KHR_8bit_storage" : "SPV_KHR_16bit_storage"),
               what + "declares the storage extension");
    }
}

void TestSampleInterpCapability() {
    // SPI_PS_INPUT_ADDR allocates the sample barycentrics: the module declares the input with
    // Decoration Sample, which the validator only accepts with SampleRateShading.
    GcnInst interp = Make("V_INTERP_P2_F32", Encoding::VINTRP, InstCategory::VectorInterpolation);
    interp.control.vintrp.attr = 0;
    interp.control.vintrp.chan = 1;
    Src(interp, 0, OperandField::VectorGPR, 0);
    Dst(interp, 0, OperandField::VectorGPR, 4);
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> insts{interp, end};

    Spirv::FragmentStageInfo fragment;
    fragment.persp_sample = true;
    fragment.barycentrics = Spirv::BarycentricMode::Amd;
    fragment.num_inputs = 1;
    fragment.inputs[0].location = 0;

    std::vector<u32> words;
    Spirv::Error error;
    if (!Generate(insts, Spirv::Stage::Fragment, words, error, nullptr, nullptr, 64, nullptr,
                  nullptr, false, nullptr, nullptr, &fragment)) {
        return;
    }
    Expect(Validate(words), "sample interp: module validates");
    Expect(HasCapability(words, spv::Capability::SampleRateShading),
           "sample interp: SampleRateShading declared");
    Expect(HasDecoration(words, spv::Decoration::Sample), "sample interp: Sample decoration");
}

void TestFlatInterpInput() {
    // A flat slot read through V_INTERP_P2_F32 takes the provoking vertex's value: the module
    // reads a Flat-decorated input instead of refusing the program as interp_flat.
    GcnInst interp = Make("V_INTERP_P2_F32", Encoding::VINTRP, InstCategory::VectorInterpolation);
    interp.control.vintrp.attr = 0;
    interp.control.vintrp.chan = 2;
    Src(interp, 0, OperandField::VectorGPR, 0);
    Dst(interp, 0, OperandField::VectorGPR, 4);
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> insts{interp, end};

    Spirv::FragmentStageInfo fragment;
    fragment.num_inputs = 1;
    fragment.inputs[0].location = 3;
    fragment.inputs[0].is_flat = true;

    std::vector<u32> words;
    Spirv::Error error;
    if (!Generate(insts, Spirv::Stage::Fragment, words, error, nullptr, nullptr, 64, nullptr,
                  nullptr, false, nullptr, nullptr, &fragment)) {
        return;
    }
    Expect(Validate(words), "flat interp: module validates");
    Expect(HasDecoration(words, spv::Decoration::Flat), "flat interp: Flat input decoration");
}

void TestFlatMovInterp() {
    // V_INTERP_MOV_F32 on a FLAT_SHADE slot reads the flat value through the host's Flat input.
    // The old translator reads vertex (select + 1) % 3 (select 0 = P10, 1 = P20, 2 = P0) and,
    // for select 0/1 on a slot that is not USE_DEFAULT-passthrough, subtracts P0; every vertex of
    // a flat slot carries one value, so v2 emits the same subtraction of that value from itself
    // (an equal NaN pair keeps its old result) and nothing for P0 or a passthrough slot.
    auto generate = [](u32 selector, u32 chan, bool passthrough, bool flat, bool is_default,
                       std::vector<u32>& words, Spirv::Error& error, bool refusal_expected) {
        GcnInst mov = Make("V_INTERP_MOV_F32", Encoding::VINTRP,
                           InstCategory::VectorInterpolation);
        mov.control.vintrp.attr = 0;
        mov.control.vintrp.chan = chan;
        Src(mov, 0, OperandField::VectorGPR, selector);
        Dst(mov, 0, OperandField::VectorGPR, 4);
        const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
        const std::vector<GcnInst> insts{mov, end};

        Spirv::FragmentStageInfo fragment;
        fragment.num_inputs = 1;
        fragment.inputs[0].location = 2;
        fragment.inputs[0].is_flat = flat;
        fragment.inputs[0].is_default = is_default;
        fragment.inputs[0].is_passthrough = passthrough;
        return Generate(insts, Spirv::Stage::Fragment, words, error, nullptr, nullptr, 64,
                        nullptr, nullptr, refusal_expected, nullptr, nullptr, &fragment);
    };
    struct Case {
        u32 selector;
        bool passthrough;
        int deltas; ///< OpFSub count: the P10/P20 - P0 delta of the old translator
        const char* name;
    };
    const Case cases[] = {
        {0, false, 1, "flat MOV select 0 (P10)"},
        {1, false, 1, "flat MOV select 1 (P20)"},
        {2, false, 0, "flat MOV select 2 (P0)"},
        {0, true, 0, "flat MOV select 0, passthrough"},
        {1, true, 0, "flat MOV select 1, passthrough"},
        {2, true, 0, "flat MOV select 2, passthrough"},
    };
    for (const Case& c : cases) {
        for (u32 chan = 0; chan < 4; chan += 3) {
            std::vector<u32> words;
            Spirv::Error error;
            if (!generate(c.selector, chan, c.passthrough, true, false, words, error, false)) {
                continue;
            }
            Expect(Validate(words), c.name);
            Expect(HasDecoration(words, spv::Decoration::Flat), c.name);
            ExpectEq(CountOpcode(words, spv::Op::OpLoad), 1, c.name);
            ExpectEq(CountOpcode(words, spv::Op::OpFSub), c.deltas, c.name);
        }
    }
    {
        // A smooth slot cannot be read per vertex by this module: the pair stays on the old
        // module instead of producing a wrong value.
        std::vector<u32> words;
        Spirv::Error error;
        const bool ok = generate(0, 1, false, false, false, words, error, true);
        Expect(!ok && !error.reason.empty(), "smooth MOV is refused");
    }
    {
        std::vector<u32> words;
        Spirv::Error error;
        const bool ok = generate(0, 1, false, false, true, words, error, true);
        Expect(!ok && !error.reason.empty(), "USE_DEFAULT MOV is refused");
    }
}

void TestInterpQualifierModes() {
    auto generate = [](bool linear_center, bool persp_centroid, std::vector<u32>& words,
                       Spirv::Error& error) {
        GcnInst interp = Make("V_INTERP_P2_F32", Encoding::VINTRP,
                              InstCategory::VectorInterpolation);
        interp.control.vintrp.attr = 0;
        interp.control.vintrp.chan = 1;
        Src(interp, 0, OperandField::VectorGPR, 0);
        Dst(interp, 0, OperandField::VectorGPR, 4);
        const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
        const std::vector<GcnInst> insts{interp, end};

        Spirv::FragmentStageInfo fragment;
        fragment.num_inputs = 1;
        fragment.inputs[0].location = 0;
        fragment.linear_center = linear_center;
        fragment.persp_centroid = persp_centroid;
        // The P2 source VGPR is an entry value: reading it needs the AMD barycentric builtins.
        fragment.barycentrics = Spirv::BarycentricMode::Amd;
        return Generate(insts, Spirv::Stage::Fragment, words, error, nullptr, nullptr, 64,
                        nullptr, nullptr, false, nullptr, nullptr, &fragment);
    };
    {
        std::vector<u32> words;
        Spirv::Error error;
        if (!generate(true, false, words, error)) {
            return;
        }
        Expect(Validate(words), "no-perspective interp: module validates");
        Expect(HasDecoration(words, spv::Decoration::NoPerspective),
               "no-perspective interp: NoPerspective decoration");
        Expect(!HasDecoration(words, spv::Decoration::Centroid),
               "no-perspective interp: no Centroid");
    }
    {
        std::vector<u32> words;
        Spirv::Error error;
        if (!generate(false, true, words, error)) {
            return;
        }
        Expect(Validate(words), "centroid interp: module validates");
        Expect(HasDecoration(words, spv::Decoration::Centroid),
               "centroid interp: Centroid decoration");
        Expect(!HasDecoration(words, spv::Decoration::NoPerspective),
               "centroid interp: smooth primary");
    }
}

void TestTypedBufferFormats() {
    auto make_load = [](u16 dfmt, u16 nfmt = 7) {
        GcnInst load = Make("TBUFFER_LOAD_FORMAT_XYZW", Encoding::MTBUF,
                            InstCategory::VectorMemory);
        load.control.mtbuf.dfmt = dfmt;
        load.control.mtbuf.nfmt = nfmt;
        load.control.mtbuf.count = 4;
        load.control.mtbuf.offset = 0;
        Src(load, 0, OperandField::VectorGPR, 0);  // vaddr
        Src(load, 1, OperandField::VectorGPR, 4);  // vdata
        Src(load, 2, OperandField::ScalarGPR, 4);  // V#
        Src(load, 3, OperandField::ScalarGPR, 8);  // soffset
        Dst(load, 0, OperandField::VectorGPR, 4);
        return load;
    };
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);

    {
        std::vector<GcnInst> insts{make_load(14), end};
        std::vector<u32> words;
        Spirv::Error error;
        // 32_32_32_32 float is the raw dword path; it must not be refused as a buffer form.
        Expect(Generate(insts, Spirv::Stage::Fragment, words, error),
               "typed 32-bit float buffer load is supported");
        Expect(Validate(words), "typed 32-bit float buffer load validates");
    }
    {
        // The format of an MTBUF instruction is in the instruction: the plan must not demand a
        // draw-time V# for it (the corpus has none and the runtime would refuse valid programs).
        std::vector<GcnInst> insts{make_load(14), end};
        Cfg::Program cfg;
        Cfg::Dominators dominators;
        Cfg::Tree tree;
        Ir::Program ir;
        if (!BuildPipeline(insts, cfg, dominators, tree, ir)) {
            return;
        }
        Plan::Plan plan = BuildPlanCompat(ir);
        bool fetched = false;
        const Plan::BufferFormatFetcher fetch = [&fetched](const Plan::Resource&,
                                                           Gcn::Buffer&) {
            fetched = true;
            return false;
        };
        Expect(Plan::ResolveBufferFormats(plan, fetch),
               "typed buffer load needs no V# format");
        Expect(!fetched, "typed buffer load does not fetch the V#");
    }
    {
        std::vector<GcnInst> insts{make_load(10, 0), end}; // 8_8_8_8 unorm needs unpacking
        std::vector<u32> words;
        Spirv::Error error;
        Expect(Generate(insts, Spirv::Stage::Fragment, words, error),
               "typed 8_8_8_8 unorm buffer load is supported");
        Expect(Validate(words), "typed 8_8_8_8 unorm buffer load validates");
    }
    {
        // 2:10:10:10 has no SPIR-V pack/unpack instruction; the lowering builds it from fields.
        GcnInst load = make_load(9);
        load.control.mtbuf.nfmt = 0; // unorm
        std::vector<GcnInst> insts{load, end};
        std::vector<u32> words;
        Spirv::Error error;
        Expect(Generate(insts, Spirv::Stage::Fragment, words, error),
               "typed 2_10_10_10 unorm buffer load is supported");
        Expect(Validate(words), "typed 2_10_10_10 unorm buffer load validates");
    }
}

GcnInst MakeBufferAccessAt(std::string_view name, u32 count, u32 vaddr, u32 vdata, u32 srsrc,
                           u32 soffset) {
    GcnInst inst = Make(name, Encoding::MUBUF, InstCategory::VectorMemory);
    inst.control.mubuf.count = count;
    inst.control.mubuf.offset = 0;
    Src(inst, 0, OperandField::VectorGPR, vaddr);
    Src(inst, 1, OperandField::VectorGPR, vdata);
    Src(inst, 2, OperandField::ScalarGPR, srsrc);
    Src(inst, 3, OperandField::ScalarGPR, soffset);
    return inst;
}

GcnInst MakeFormatAccess(std::string_view name, u32 count) {
    return MakeBufferAccessAt(name, count, 0, 4, 4, 8);
}

Gcn::Buffer FormatSharp(u16 dfmt, u16 nfmt) {
    Gcn::Buffer sharp{};
    sharp.stride = 16;
    sharp.num_records = 8;
    sharp.data_format = dfmt;
    sharp.num_format = nfmt;
    return sharp;
}

void TestFormattedBufferFormats() {
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> insts{MakeFormatAccess("BUFFER_LOAD_FORMAT_XYZW", 4),
                                     MakeFormatAccess("BUFFER_STORE_FORMAT_XYZW", 4), end};

    Cfg::Program cfg;
    Cfg::Dominators dominators;
    Cfg::Tree tree;
    Ir::Program ir;
    if (!BuildPipeline(insts, cfg, dominators, tree, ir)) {
        return;
    }
    {
        // A formatted access has no format until the draw's V# is known.
        Plan::Plan plan = BuildPlanCompat(ir);
        std::vector<u32> words;
        Spirv::Error error;
        const bool ok = GenerateSpirvCompat(ir, cfg, dominators, tree, plan, Spirv::Stage::Fragment,
                                        words, &error);
        Expect(!ok, "formatted buffer without a V# format is refused");
        Expect(error.reason == "buffer_form", "formatted buffer refusal reason");
    }
    struct Case {
        u16 dfmt;
        u16 nfmt;
        const char* what;
    };
    static constexpr std::array<Case, 18> cases{{
        {1, 0, "8 unorm"},        {1, 1, "8 snorm"},       {1, 4, "8 uint"},
        {1, 5, "8 sint"},         {3, 0, "8_8 unorm"},     {10, 0, "8_8_8_8 unorm"},
        {10, 1, "8_8_8_8 snorm"}, {10, 4, "8_8_8_8 uint"}, {10, 5, "8_8_8_8 sint"},
        {5, 0, "16_16 unorm"},    {12, 7, "16_16_16_16 float"},
        {12, 0, "16_16_16_16 unorm"}, {6, 7, "10_11_11 float"},
        {9, 0, "2_10_10_10 unorm"}, {9, 1, "2_10_10_10 snorm"},
        {9, 4, "2_10_10_10 uint"}, {9, 5, "2_10_10_10 sint"},
        {14, 7, "32_32_32_32 float"},
    }};
    for (const Case& test : cases) {
        Plan::Plan plan = BuildPlanCompat(ir);
        const Gcn::Buffer sharp = FormatSharp(test.dfmt, test.nfmt);
        const Plan::BufferFormatFetcher fetch =
            [&sharp](const Plan::Resource&, Gcn::Buffer& out) {
                out = sharp;
                return true;
            };
        std::string format_error;
        Expect(Plan::ResolveBufferFormats(plan, fetch, &format_error),
               std::string("formatted buffer format: ") + test.what);
        std::vector<u32> words;
        Spirv::Error error;
        const bool ok = GenerateSpirvCompat(ir, cfg, dominators, tree, plan, Spirv::Stage::Fragment,
                                        words, &error);
        if (!ok) {
            std::printf("FAIL: formatted buffer %s: %s %s\n", test.what,
                        error.reason.c_str(), error.detail.c_str());
            ++failures;
            continue;
        }
        Expect(Validate(words), std::string("formatted buffer ") + test.what + " validates");
    }
}

void TestNullBufferFormat() {
    // A V# with dfmt 0 is the old frontend's null-sharp case: a typed load reads zeros and a
    // typed store is dropped. It is draw state like any other format, not a refusal.
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> insts{MakeFormatAccess("BUFFER_LOAD_FORMAT_XYZW", 4),
                                     MakeFormatAccess("BUFFER_STORE_FORMAT_XYZW", 4), end};
    Cfg::Program cfg;
    Cfg::Dominators dominators;
    Cfg::Tree tree;
    Ir::Program ir;
    if (!BuildPipeline(insts, cfg, dominators, tree, ir)) {
        return;
    }
    const Gcn::Buffer zero = FormatSharp(0, 0);
    const Plan::BufferFormat zero_format = Plan::FormatOfSharp(zero);
    Expect(zero_format.valid && zero_format.data_format == Gcn::DataFormat::FormatInvalid &&
               Plan::FormatSupported(zero_format),
           "dfmt=0 is the supported zero format");

    // GetSharp() gives its Null() for a sharp whose type bits are not a buffer; the old
    // AccessFormat then took the V# format, which is dfmt 0.
    Gcn::Buffer not_a_buffer = zero;
    not_a_buffer.type = 1;
    Expect(Plan::FormatOfSharp(not_a_buffer).data_format == Gcn::DataFormat::FormatInvalid,
           "a non-buffer sharp is the zero format");
    // The compute key and the translator read the same raw dwords: both name one format for the
    // old path's Null() and for a sharp that is not a buffer.
    Expect(Plan::FormatOfSharp(Gcn::Buffer::Null()) == zero_format,
           "Null() is keyed and translated as the same zero format");
    Expect(Plan::FormatOfSharp(not_a_buffer) == zero_format,
           "a non-buffer sharp is keyed as the zero format");

    Plan::Plan plan = BuildPlanCompat(ir);
    const Plan::BufferFormatFetcher fetch = [&zero](const Plan::Resource&, Gcn::Buffer& out) {
        out = zero;
        return true;
    };
    std::string format_error;
    Expect(Plan::ResolveBufferFormats(plan, fetch, &format_error),
           "dfmt=0 resolves for the plan: " + format_error);
    bool zero_plan = false;
    for (const Plan::Resource& resource : plan.resources) {
        zero_plan |= resource.kind == Plan::ResourceKind::Buffer &&
                     (resource.usage & Plan::UsageFormatted) != 0 &&
                     resource.format.data_format == Gcn::DataFormat::FormatInvalid;
    }
    Expect(zero_plan, "dfmt=0 reaches the plan as the zero format");
    std::vector<u32> words;
    Spirv::Error error;
    Expect(GenerateSpirvCompat(ir, cfg, dominators, tree, plan, Spirv::Stage::Fragment, words, &error),
           "dfmt=0 formatted access is supported");
    Expect(Validate(words), "dfmt=0 formatted access validates");
    // The zero format never touches the V#: the module declares the user-data record and no
    // buffer descriptor at all (with a real format the same program declares one).
    ExpectEq(CountStorageBufferVariables(words), 1, "dfmt=0: no V# descriptor");

    Plan::Plan control = BuildPlanCompat(ir);
    const Gcn::Buffer real = FormatSharp(14, 7); // 32_32_32_32 float
    const Plan::BufferFormatFetcher real_fetch = [&real](const Plan::Resource&, Gcn::Buffer& out) {
        out = real;
        return true;
    };
    Expect(Plan::ResolveBufferFormats(control, real_fetch, &format_error),
           "control format resolves for the plan: " + format_error);
    Expect(GenerateSpirvCompat(ir, cfg, dominators, tree, control, Spirv::Stage::Fragment, words,
                           &error),
           "control formatted access is supported");
    ExpectEq(CountStorageBufferVariables(words), 2, "control: the V# descriptor is declared");

    // The loaded words are zeros: feed them to an untyped buffer store and find the stored
    // constants in the module. The store's V# is s8:11 (the formatted load's is s4:7).
    const std::vector<GcnInst> live{MakeFormatAccess("BUFFER_LOAD_FORMAT_XYZW", 4),
                                    MakeBufferAccessAt("BUFFER_STORE_DWORDX4", 4, 0, 4, 8, 12),
                                    end};
    Cfg::Program live_cfg;
    Cfg::Dominators live_dominators;
    Cfg::Tree live_tree;
    Ir::Program live_ir;
    if (!BuildPipeline(live, live_cfg, live_dominators, live_tree, live_ir)) {
        return;
    }
    Plan::Plan live_plan = BuildPlanCompat(live_ir);
    const Plan::BufferFormatFetcher live_fetch = [&zero](const Plan::Resource&, Gcn::Buffer& out) {
        out = zero;
        return true;
    };
    Expect(Plan::ResolveBufferFormats(live_plan, live_fetch, &format_error),
           "dfmt=0 live plan resolves: " + format_error);
    Expect(GenerateSpirvCompat(live_ir, live_cfg, live_dominators, live_tree, live_plan,
                           Spirv::Stage::Fragment, words, &error),
           "dfmt=0 live module is generated");
    Expect(Validate(words), "dfmt=0 live module validates");
    ExpectEq(CountZeroStores(words), 4, "dfmt=0: the loaded words reach a store as zeros");
}

void TestSharpDstSelect() {
    // dst_sel is bind state: the V# picks a component of the format element for each result
    // lane, so two V#s that differ only in dst_sel are different modules.
    Gcn::Buffer identity = FormatSharp(14, 7); // 32_32_32_32 float
    const Plan::BufferFormat base = Plan::FormatOfSharp(identity);
    Expect(base.valid && Plan::FormatSupported(base), "identity V# format is supported");

    Gcn::Buffer swapped = identity;
    swapped.dst_sel_x = u32(Gcn::CompSwizzle::Blue);
    swapped.dst_sel_y = u32(Gcn::CompSwizzle::Green);
    swapped.dst_sel_z = u32(Gcn::CompSwizzle::Red);
    swapped.dst_sel_w = u32(Gcn::CompSwizzle::Alpha);
    const Plan::BufferFormat selected = Plan::FormatOfSharp(swapped);
    Expect(selected.valid && Plan::FormatSupported(selected), "dst_sel V# format is supported");
    Expect(selected.swizzle.r == Gcn::CompSwizzle::Blue &&
               selected.swizzle.g == Gcn::CompSwizzle::Green &&
               selected.swizzle.b == Gcn::CompSwizzle::Red &&
               selected.swizzle.a == Gcn::CompSwizzle::Alpha,
           "dst_sel reaches the format swizzle");
    Expect(!(selected == base), "dst_sel is part of the format key");

    // A V# with no records still names a format; it is not a missing V#.
    Gcn::Buffer empty = identity;
    empty.num_records = 0;
    const Plan::BufferFormat empty_format = Plan::FormatOfSharp(empty);
    Expect(empty_format.valid && empty_format == base, "empty V# keeps its format");

    // The bound V# goes through the same path: the generated module validates.
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> insts{MakeFormatAccess("BUFFER_LOAD_FORMAT_XYZW", 4), end};
    Cfg::Program cfg;
    Cfg::Dominators dominators;
    Cfg::Tree tree;
    Ir::Program ir;
    if (!BuildPipeline(insts, cfg, dominators, tree, ir)) {
        return;
    }
    Plan::Plan plan = BuildPlanCompat(ir);
    const Plan::BufferFormatFetcher fetch = [&swapped](const Plan::Resource&, Gcn::Buffer& out) {
        out = swapped;
        return true;
    };
    std::string format_error;
    Expect(Plan::ResolveBufferFormats(plan, fetch, &format_error),
           "dst_sel V# resolves for the plan: " + format_error);
    std::vector<u32> words;
    Spirv::Error error;
    Expect(GenerateSpirvCompat(ir, cfg, dominators, tree, plan, Spirv::Stage::Fragment, words, &error),
           "dst_sel formatted load is supported");
    Expect(Validate(words), "dst_sel formatted load validates");
}

GcnInst MakeDs(std::string_view name, u32 size, u8 offset0 = 0, u8 offset1 = 0) {
    GcnInst inst = Make(name, Encoding::DS, InstCategory::DataShare);
    inst.control.ds.size = size;
    inst.control.ds.offset0 = offset0;
    inst.control.ds.offset1 = offset1;
    return inst;
}

void TestSharedMemory() {
    GcnInst write = MakeDs("DS_WRITE_B32", 4, 0x10);
    Src(write, 0, OperandField::VectorGPR, 0);
    Src(write, 1, OperandField::VectorGPR, 2);
    GcnInst read = MakeDs("DS_READ_B32", 4, 0x10);
    Src(read, 0, OperandField::VectorGPR, 0);
    Dst(read, 0, OperandField::VectorGPR, 4);
    GcnInst read64 = MakeDs("DS_READ_B64", 8);
    Src(read64, 0, OperandField::VectorGPR, 1);
    Dst(read64, 0, OperandField::VectorGPR, 6);
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> insts{write, read, read64, end};

    Cfg::Program cfg;
    Cfg::Dominators dominators;
    Cfg::Tree tree;
    Ir::Program ir;
    if (!BuildPipeline(insts, cfg, dominators, tree, ir)) {
        return;
    }
    const Plan::Plan plan = BuildPlanCompat(ir);
    std::vector<u32> words;
    Spirv::Error error;
    const bool ok =
        GenerateSpirvCompat(ir, cfg, dominators, tree, plan, Spirv::Stage::Vertex, words, &error);
    // Vulkan forbids Workgroup storage in vertex/fragment stages, so LDS has no legal
    // lowering here and must stay an explicit refusal.
    Expect(!ok, "LDS read/write is refused in a graphics stage");
    Expect(error.reason == "shared_or_atomic", "LDS refusal reason");
}

void TestSharedSubDwordStoreRefusal() {
    GcnInst write = MakeDs("DS_WRITE_B16", 2);
    Src(write, 0, OperandField::VectorGPR, 0);
    Src(write, 1, OperandField::VectorGPR, 2);
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> insts{write, end};

    Cfg::Program cfg;
    Cfg::Dominators dominators;
    Cfg::Tree tree;
    Ir::Program ir;
    if (!BuildPipeline(insts, cfg, dominators, tree, ir)) {
        return;
    }
    const Plan::Plan plan = BuildPlanCompat(ir);
    std::vector<u32> words;
    Spirv::Error error;
    const bool ok =
        GenerateSpirvCompat(ir, cfg, dominators, tree, plan, Spirv::Stage::Vertex, words, &error);
    Expect(!ok, "shared halfword store is refused");
    Expect(error.reason == "shared_or_atomic", "shared halfword refusal reason");
}

GcnInst MakeImage(std::string_view name, MimgModifier mod, u8 dmask = 0xF) {
    GcnInst inst = Make(name, Encoding::MIMG, InstCategory::VectorMemory);
    inst.control.mimg.dmask = dmask;
    inst.control.mimg.mod = 1u << u32(mod);
    Src(inst, 0, OperandField::VectorGPR, 0);
    Src(inst, 2, OperandField::ScalarGPR, 4);
    Src(inst, 3, OperandField::ScalarGPR, 8);
    Dst(inst, 0, OperandField::VectorGPR, 4);
    return inst;
}

void TestMimgModifierParse() {
    // _CD is coarse derivatives; _C_CD is a compare that also carries coarse derivatives.
    const u32 coarse = GcnV2::MimgModifiersOf("IMAGE_SAMPLE_CD");
    Expect((coarse & Spirv::MimgBit(MimgModifier::CoarseDerivative)) != 0,
           "_CD sets the coarse derivative bit");
    Expect((coarse & Spirv::MimgBit(MimgModifier::Pcf)) == 0, "_CD is not a compare");
    const u32 compare = GcnV2::MimgModifiersOf("IMAGE_SAMPLE_C_L");
    Expect((compare & Spirv::MimgBit(MimgModifier::Pcf)) != 0, "_C_L is a compare");
    Expect((compare & Spirv::MimgBit(MimgModifier::Lod)) != 0, "_C_L carries a LOD");
    Expect((GcnV2::MimgModifiersOf("IMAGE_SAMPLE_LZ") &
            Spirv::MimgBit(MimgModifier::Level0)) != 0, "_LZ is level zero");
    // The compare form can also carry coarse derivatives (_C_CD*); the coarse bit must not
    // swallow the compare bit or leave an unparsed suffix.
    const u32 compare_coarse = GcnV2::MimgModifiersOf("IMAGE_SAMPLE_C_CD");
    Expect((compare_coarse & Spirv::MimgBit(MimgModifier::Pcf)) != 0,
           "_C_CD is a compare");
    Expect((compare_coarse & Spirv::MimgBit(MimgModifier::CoarseDerivative)) != 0,
           "_C_CD carries coarse derivatives");
}

void TestImageModifiers() {
    // IMAGE_SAMPLE_L was refused by the step-5 gate: the forbidden mask used enum values as
    // bits, so bit 0 (LOD) was rejected. It is a plain explicit-LOD sample.
    {
        GcnInst sample = MakeImage("IMAGE_SAMPLE_L", MimgModifier::Lod);
        const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
        const std::vector<GcnInst> insts{sample, end};
        std::vector<u32> words;
        Spirv::Error error;
        if (Generate(insts, Spirv::Stage::Fragment, words, error)) {
            Expect(Validate(words), "IMAGE_SAMPLE_L: module validates");
        }
    }
    // Bias: [bias] coordinates, so the bias VGPR comes before the coordinate VGPRs.
    {
        GcnInst sample = MakeImage("IMAGE_SAMPLE_B", MimgModifier::LodBias);
        const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
        const std::vector<GcnInst> insts{sample, end};
        std::vector<u32> words;
        Spirv::Error error;
        if (Generate(insts, Spirv::Stage::Fragment, words, error)) {
            Expect(Validate(words), "IMAGE_SAMPLE_B: module validates");
        }
    }
    // Derivatives: four derivative VGPRs follow [offset][bias][compare] and the coordinates.
    {
        GcnInst sample = MakeImage("IMAGE_SAMPLE_D", MimgModifier::Derivative);
        const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
        const std::vector<GcnInst> insts{sample, end};
        std::vector<u32> words;
        Spirv::Error error;
        if (Generate(insts, Spirv::Stage::Fragment, words, error)) {
            Expect(Validate(words), "IMAGE_SAMPLE_D: module validates");
        }
    }
    // Coarse derivatives carry the same (dPdx, dPdy) block: the module emits Grad.
    {
        GcnInst sample = MakeImage("IMAGE_SAMPLE_CD", MimgModifier::CoarseDerivative);
        const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
        const std::vector<GcnInst> insts{sample, end};
        std::vector<u32> words;
        Spirv::Error error;
        if (Generate(insts, Spirv::Stage::Fragment, words, error)) {
            Expect(Validate(words), "IMAGE_SAMPLE_CD: module validates");
            Expect(CountOpcode(words, spv::Op::OpImageSampleExplicitLod) != 0,
                   "IMAGE_SAMPLE_CD: lowers to an explicit-LOD sample");
        }
    }
    // The compare form of a coarse derivative takes the same Grad operands on Dref.
    {
        GcnInst sample = MakeImage("IMAGE_SAMPLE_C_CD", MimgModifier::Pcf);
        sample.control.mimg.mod = GcnV2::MimgModifiersOf("IMAGE_SAMPLE_C_CD");
        const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
        const std::vector<GcnInst> insts{sample, end};
        std::vector<u32> words;
        Spirv::Error error;
        if (Generate(insts, Spirv::Stage::Fragment, words, error)) {
            Expect(Validate(words), "IMAGE_SAMPLE_C_CD: module validates");
            Expect(CountOpcode(words, spv::Op::OpImageSampleDrefExplicitLod) != 0,
                   "IMAGE_SAMPLE_C_CD: lowers to an explicit-LOD Dref sample");
        }
    }
    // The LOD clamp word follows the coordinates. The translator consumes it (as the v1
    // frontend does) and emits the same implicit-LOD sample.
    {
        GcnInst sample = MakeImage("IMAGE_SAMPLE_CL", MimgModifier::LodClamp);
        const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
        const std::vector<GcnInst> insts{sample, end};
        std::vector<u32> words;
        Spirv::Error error;
        if (Generate(insts, Spirv::Stage::Fragment, words, error)) {
            Expect(Validate(words), "IMAGE_SAMPLE_CL: module validates");
            Expect(CountOpcode(words, spv::Op::OpImageSampleImplicitLod) == 1,
                   "IMAGE_SAMPLE_CL: one implicit-LOD sample");
        }
    }
    // Compare: a depth-compare sample returns R and one in alpha.
    {
        GcnInst sample = MakeImage("IMAGE_SAMPLE_C", MimgModifier::Pcf);
        const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
        const std::vector<GcnInst> insts{sample, end};
        std::vector<u32> words;
        Spirv::Error error;
        if (Generate(insts, Spirv::Stage::Fragment, words, error)) {
            Expect(Validate(words), "IMAGE_SAMPLE_C: module validates");
        }
    }
    // A constant packed offset uses ConstOffset, the only form SPIR-V allows on samples.
    {
        GcnInst off = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
        Src(off, 0, OperandField::LiteralConst, 2u | (3u << 8));
        Dst(off, 0, OperandField::VectorGPR, 0);
        GcnInst sample = MakeImage("IMAGE_SAMPLE_O", MimgModifier::Offset);
        const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
        const std::vector<GcnInst> insts{off, sample, end};
        std::vector<u32> words;
        Spirv::Error error;
        if (Generate(insts, Spirv::Stage::Fragment, words, error)) {
            Expect(Validate(words), "IMAGE_SAMPLE_O: module validates");
        }
    }
    // A runtime VGPR offset has no valid operand on OpImageSample*: the translator folds it into
    // the normalized coordinate through the level-0 extent instead (once refused as
    // offset-dynamic).
    {
        GcnInst seed = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
        Src(seed, 0, OperandField::VectorGPR, 5); // undefined v5: a runtime value
        Dst(seed, 0, OperandField::VectorGPR, 0);
        GcnInst sample = MakeImage("IMAGE_SAMPLE_O", MimgModifier::Offset);
        const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
        const std::vector<GcnInst> insts{seed, sample, end};
        std::vector<u32> words;
        Spirv::Error error;
        if (Generate(insts, Spirv::Stage::Fragment, words, error)) {
            Expect(Validate(words), "IMAGE_SAMPLE_O runtime offset: module validates");
            ExpectEq(CountOpcode(words, spv::Op::OpImageQuerySizeLod), 1,
                     "IMAGE_SAMPLE_O runtime offset: one level-0 size query");
            ExpectEq(CountOpcode(words, spv::Op::OpImageSampleImplicitLod), 1,
                     "IMAGE_SAMPLE_O runtime offset: one implicit sample");
        }
    }
    // A gather's Offset operand needs ImageGatherExtended even when the offset is a constant:
    // the capability covers the operand form, not a constness of its value.
    {
        GcnInst off = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
        Src(off, 0, OperandField::LiteralConst, 2u | (3u << 8));
        Dst(off, 0, OperandField::VectorGPR, 0);
        GcnInst gather = MakeImage("IMAGE_GATHER4", MimgModifier::Offset, 1);
        const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
        const std::vector<GcnInst> insts{off, gather, end};
        std::vector<u32> words;
        Spirv::Error error;
        if (Generate(insts, Spirv::Stage::Fragment, words, error)) {
            Expect(Validate(words), "IMAGE_GATHER4 constant offset: module validates");
            ExpectEq(CountOpcode(words, spv::Op::OpImageGather), 1,
                     "IMAGE_GATHER4 constant offset: one gather");
        }
    }
    // Gather LZ has no level operand in core SPIR-V; it is emulated with four explicit-LOD
    // samples at the texel centres. Both the colour and the depth-compare form must validate.
    {
        GcnInst gather = MakeImage("IMAGE_GATHER4_LZ", MimgModifier::Level0, 1);
        gather.control.mimg.mod = GcnV2::MimgModifiersOf("IMAGE_GATHER4_LZ");
        const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
        const std::vector<GcnInst> insts{gather, end};
        std::vector<u32> words;
        Spirv::Error error;
        if (Generate(insts, Spirv::Stage::Fragment, words, error)) {
            Expect(Validate(words), "IMAGE_GATHER4_LZ: module validates");
            ExpectEq(CountOpcode(words, spv::Op::OpImageSampleExplicitLod), 4,
                     "IMAGE_GATHER4_LZ: four explicit-LOD samples");
            ExpectEq(CountOpcode(words, spv::Op::OpImageGather), 0,
                     "IMAGE_GATHER4_LZ: no OpImageGather with implicit LOD");
        }
    }
    {
        GcnInst gather = MakeImage("IMAGE_GATHER4_C_LZ", MimgModifier::Level0, 1);
        gather.control.mimg.mod = GcnV2::MimgModifiersOf("IMAGE_GATHER4_C_LZ");
        const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
        const std::vector<GcnInst> insts{gather, end};
        std::vector<u32> words;
        Spirv::Error error;
        if (Generate(insts, Spirv::Stage::Fragment, words, error)) {
            Expect(Validate(words), "IMAGE_GATHER4_C_LZ: module validates");
            ExpectEq(CountOpcode(words, spv::Op::OpImageSampleDrefExplicitLod), 4,
                     "IMAGE_GATHER4_C_LZ: four explicit-LOD dref samples");
            ExpectEq(CountOpcode(words, spv::Op::OpImageDrefGather), 0,
                     "IMAGE_GATHER4_C_LZ: no OpImageDrefGather");
        }
    }
    // Gather's Lod/Bias operands need ImageGatherBiasLodAMD, which is not declared: explicit
    // gather LOD must refuse rather than silently sample an implicit level.
    {
        GcnInst gather = MakeImage("IMAGE_GATHER4_L", MimgModifier::Lod, 1);
        const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
        const std::vector<GcnInst> insts{gather, end};
        Cfg::Program cfg;
        Cfg::Dominators dominators;
        Cfg::Tree tree;
        Ir::Program ir;
        if (BuildPipeline(insts, cfg, dominators, tree, ir)) {
            const Plan::Plan plan = BuildPlanCompat(ir);
            std::vector<u32> words;
            Spirv::Error error;
            const bool ok = GenerateSpirvCompat(ir, cfg, dominators, tree, plan,
                                            Spirv::Stage::Fragment, words, &error);
            Expect(!ok, "gather LOD is refused");
            Expect(error.reason == "image_modifier", "gather LOD refusal reason");
        }
    }
}

void TestGatherLevelZeroForms() {
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    // Constant packed offset: the offset word is v0, the coordinates follow it.
    {
        GcnInst off = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
        Src(off, 0, OperandField::LiteralConst, 2u | (3u << 8));
        Dst(off, 0, OperandField::VectorGPR, 0);
        GcnInst gather = MakeImage("IMAGE_GATHER4_LZ_O", MimgModifier::Offset, 1);
        gather.control.mimg.mod = GcnV2::MimgModifiersOf("IMAGE_GATHER4_LZ_O");
        const std::vector<GcnInst> insts{off, gather, end};
        std::vector<u32> words;
        Spirv::Error error;
        if (Generate(insts, Spirv::Stage::Fragment, words, error)) {
            Expect(Validate(words), "IMAGE_GATHER4_LZ_O: module validates");
            ExpectEq(CountOpcode(words, spv::Op::OpImageSampleExplicitLod), 4,
                     "IMAGE_GATHER4_LZ_O: four samples");
            ExpectEq(CountOpcode(words, spv::Op::OpImageGather), 0,
                     "IMAGE_GATHER4_LZ_O: no gather");
        }
    }
    // UNRM (texel-unit coordinates) and an array slice both change the coordinate path; a vertex
    // program proves the lowering does not depend on derivatives.
    {
        GcnInst gather = MakeImage("IMAGE_GATHER4_LZ", MimgModifier::Level0, 1);
        gather.control.mimg.mod = GcnV2::MimgModifiersOf("IMAGE_GATHER4_LZ");
        gather.control.mimg.unrm = 1;
        gather.control.mimg.da = 1;
        const std::vector<GcnInst> insts{gather, end};
        std::vector<u32> words;
        Spirv::Error error;
        if (Generate(insts, Spirv::Stage::Vertex, words, error)) {
            Expect(Validate(words), "IMAGE_GATHER4_LZ UNRM+DA in VS: module validates");
            ExpectEq(CountOpcode(words, spv::Op::OpImageSampleExplicitLod), 4,
                     "IMAGE_GATHER4_LZ UNRM+DA in VS: four samples");
        }
    }
}

struct SpvOp {
    const u32* operands = nullptr;
    u32 count = 0;
};

// Minimal word walker: enough to read the operands the gather contract is written in.
std::vector<SpvOp> FindOps(std::span<const u32> words, spv::Op opcode) {
    std::vector<SpvOp> found;
    for (size_t at = 5; at < words.size();) {
        const u32 length = words[at] >> 16;
        if (length == 0 || at + length > words.size()) {
            break;
        }
        if ((words[at] & 0xffffu) == u32(opcode)) {
            found.push_back({&words[at + 1], length - 1});
        }
        at += length;
    }
    return found;
}

/// The access chains whose result pointer is in `storage`: the push constant reads that the
/// vertex epilogue adds must not hide an input access an out-of-range dst_sel wrote.
u32 CountAccessChainsTo(std::span<const u32> words, spv::StorageClass storage) {
    std::vector<u32> pointers;
    for (const SpvOp& type : FindOps(words, spv::Op::OpTypePointer)) {
        if (type.count >= 2 && type.operands[1] == u32(storage)) {
            pointers.push_back(type.operands[0]);
        }
    }
    u32 count = 0;
    for (const SpvOp& chain : FindOps(words, spv::Op::OpAccessChain)) {
        if (chain.count >= 1 && std::find(pointers.begin(), pointers.end(), chain.operands[0]) !=
                                    pointers.end()) {
            ++count;
        }
    }
    return count;
}

// The literal word of an OpConstant; ~0 when the id is not a scalar constant.
u64 ConstantWord(std::span<const u32> words, u32 id) {
    for (const SpvOp& constant : FindOps(words, spv::Op::OpConstant)) {
        if (constant.count >= 3 && constant.operands[1] == id) {
            return constant.operands[2];
        }
    }
    return ~0ull;
}

// Whether a module declares an input/output variable for a built-in.
bool HasBuiltIn(std::span<const u32> words, spv::BuiltIn builtin) {
    for (const SpvOp& deco : FindOps(words, spv::Op::OpDecorate)) {
        if (deco.count >= 3 && deco.operands[1] == u32(spv::Decoration::BuiltIn) &&
            deco.operands[2] == u32(builtin)) {
            return true;
        }
    }
    return false;
}

// Whether `id` names an OpTypeFloat result.
bool IsFloatType(std::span<const u32> words, u32 id) {
    for (const SpvOp& type : FindOps(words, spv::Op::OpTypeFloat)) {
        if (type.count >= 1 && type.operands[0] == id) {
            return true;
        }
    }
    return false;
}

// The literal word of a float OpConstant. `0` is also the spelling of an integer zero, so a Lod
// check that accepted any constant could pass on the wrong id.
u64 FloatConstantWord(std::span<const u32> words, u32 id) {
    for (const SpvOp& constant : FindOps(words, spv::Op::OpConstant)) {
        if (constant.count >= 3 && constant.operands[1] == id &&
            IsFloatType(words, constant.operands[0])) {
            return constant.operands[2];
        }
    }
    return ~0ull;
}

u32 CountNoContraction(std::span<const u32> words) {
    // NoContraction is a decoration on the result id of an arithmetic instruction, not an
    // instruction of its own.
    u32 count = 0;
    for (const SpvOp& decorate : FindOps(words, spv::Op::OpDecorate)) {
        if (decorate.count >= 2 && decorate.operands[1] == u32(spv::Decoration::NoContraction)) {
            ++count;
        }
    }
    return count;
}

u32 CountGlsl(std::span<const u32> words, u32 inst) {
    // Sin/Cos/Fma are GLSL.std.450 instructions, not core SPIR-V opcodes.
    u32 set = ~0u;
    u32 count = 0;
    for (size_t at = 5; at < words.size();) {
        const u32 length = words[at] >> 16;
        if (length == 0 || at + length > words.size()) {
            break;
        }
        const u32 opcode = words[at] & 0xffffu;
        if (opcode == u32(spv::Op::OpExtInstImport)) {
            const char* text = reinterpret_cast<const char*>(&words[at + 2]);
            if (std::string_view(text) == "GLSL.std.450") {
                set = words[at + 1];
            }
        } else if (opcode == u32(spv::Op::OpExtInst) && length >= 6 && words[at + 3] == set &&
                   words[at + 4] == inst) {
            ++count;
        }
        at += length;
    }
    return count;
}

void TestSinCosRevolutions() {
    // GCN's V_SIN/V_COS take revolutions: like the old frontend's EmitFPSin/EmitFPCos, the module
    // has to multiply by 2π first. A module without it is a different function; inFAMOUS cs
    // 58652d72 feeds sin/cos into fract(x*x*0.875969) and its particle records diverged.
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    {
        GcnInst sin = Make("V_SIN_F32", Encoding::VOP1, InstCategory::VectorALU);
        Src(sin, 0, OperandField::VectorGPR, 0, ScalarType::Float32);
        Dst(sin, 0, OperandField::VectorGPR, 1, ScalarType::Float32);
        const std::vector<GcnInst> insts{sin, end};
        std::vector<u32> words;
        Spirv::Error error;
        if (Generate(insts, Spirv::Stage::Vertex, words, error)) {
            bool two_pi = false;
            for (const SpvOp& constant : FindOps(words, spv::Op::OpConstant)) {
                if (constant.count >= 3 && IsFloatType(words, constant.operands[0]) &&
                    constant.operands[2] == 0x40c90fdbu) {
                    two_pi = true;
                }
            }
            ExpectEq(CountGlsl(words, GLSLstd450Sin), 1, "V_SIN_F32: one GLSL Sin");
            ExpectEq(CountOpcode(words, spv::Op::OpFMul), 1, "V_SIN_F32: one 2π OpFMul");
            Expect(two_pi, "V_SIN_F32: the 2π constant is in the module");
            Expect(Validate(words), "V_SIN_F32: module validates");
        }
    }
    // V_MADAK_F32 is fused in the old frontend (its V_MADAK/V_FMA case calls FPFma); V_MAD_F32 is
    // not (GCN's MAD rounds the product before the add).
    {
        GcnInst madak = Make("V_MADAK_F32", Encoding::VOP2, InstCategory::VectorALU);
        Src(madak, 0, OperandField::VectorGPR, 0, ScalarType::Float32);
        Src(madak, 1, OperandField::VectorGPR, 1, ScalarType::Float32);
        Src(madak, 2, OperandField::LiteralConst, 0xbf800000u, ScalarType::Float32);
        Dst(madak, 0, OperandField::VectorGPR, 2, ScalarType::Float32);
        const std::vector<GcnInst> insts{madak, end};
        std::vector<u32> words;
        Spirv::Error error;
        if (Generate(insts, Spirv::Stage::Vertex, words, error)) {
            ExpectEq(CountGlsl(words, GLSLstd450Fma), 1, "V_MADAK_F32: one GLSL Fma");
            Expect(Validate(words), "V_MADAK_F32: module validates");
        }
    }
    {
        GcnInst mad = Make("V_MAD_F32", Encoding::VOP3, InstCategory::VectorALU);
        Src(mad, 0, OperandField::VectorGPR, 0, ScalarType::Float32);
        Src(mad, 1, OperandField::VectorGPR, 1, ScalarType::Float32);
        Src(mad, 2, OperandField::VectorGPR, 2, ScalarType::Float32);
        Dst(mad, 0, OperandField::VectorGPR, 3, ScalarType::Float32);
        const std::vector<GcnInst> insts{mad, end};
        std::vector<u32> words;
        Spirv::Error error;
        if (Generate(insts, Spirv::Stage::Vertex, words, error)) {
            ExpectEq(CountGlsl(words, GLSLstd450Fma), 0, "V_MAD_F32: not fused");
            ExpectEq(CountOpcode(words, spv::Op::OpFMul), 1, "V_MAD_F32: one OpFMul");
        }
    }
}

void TestGatherPlainAndSemantics() {
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    // Control: a plain gather samples an implicit LOD, so it must stay one OpImageGather with
    // no explicit-LOD emulation.
    {
        GcnInst gather = MakeImage("IMAGE_GATHER4", MimgModifier::Level0, 1);
        gather.control.mimg.mod = GcnV2::MimgModifiersOf("IMAGE_GATHER4");
        const std::vector<GcnInst> insts{gather, end};
        std::vector<u32> words;
        Spirv::Error error;
        if (Generate(insts, Spirv::Stage::Fragment, words, error)) {
            Expect(Validate(words), "plain IMAGE_GATHER4: module validates");
            ExpectEq(CountOpcode(words, spv::Op::OpImageGather), 1,
                     "plain IMAGE_GATHER4: one OpImageGather");
            ExpectEq(CountOpcode(words, spv::Op::OpImageSampleExplicitLod), 0,
                     "plain IMAGE_GATHER4: no explicit-LOD samples");
        }
    }
    // The emulated form: dmask 8 (channel 3) and a constant (2, 3) offset. Every one of the
    // four samples must carry Lod 0 and the offset, extract channel 3, and the centres must be
    // built from the 0.5 and 1.5 texel constants.
    {
        GcnInst off = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
        Src(off, 0, OperandField::LiteralConst, 2u | (3u << 8));
        Dst(off, 0, OperandField::VectorGPR, 0);
        GcnInst gather = MakeImage("IMAGE_GATHER4_LZ_O", MimgModifier::Offset, 8);
        gather.control.mimg.mod = GcnV2::MimgModifiersOf("IMAGE_GATHER4_LZ_O");
        const std::vector<GcnInst> insts{off, gather, end};
        std::vector<u32> words;
        Spirv::Error error;
        if (Generate(insts, Spirv::Stage::Fragment, words, error)) {
            Expect(Validate(words), "IMAGE_GATHER4_LZ_O semantics: module validates");
            const std::vector<SpvOp> samples =
                FindOps(words, spv::Op::OpImageSampleExplicitLod);
            ExpectEq(samples.size(), 4, "IMAGE_GATHER4_LZ_O semantics: four samples");
            for (const SpvOp& sample : samples) {
                if (sample.count < 6) {
                    Expect(false, "IMAGE_GATHER4_LZ_O semantics: sample has operands");
                    continue;
                }
                const u32 mask = sample.operands[4];
                ExpectEq(mask, u32(spv::ImageOperandsMask::Lod),
                         "IMAGE_GATHER4_LZ_O semantics: only the Lod operand");
                ExpectEq(FloatConstantWord(words, sample.operands[5]), 0u,
                         "IMAGE_GATHER4_LZ_O semantics: explicit float Lod 0");
            }
            // The packed (2, 3) offset is folded into the sample coordinates, not passed as an
            // operand: SPIR-V allows the offset only on the unemulated gather form.
            u32 offset_composite = 0;
            for (const SpvOp& composite : FindOps(words, spv::Op::OpConstantComposite)) {
                if (composite.count != 4) {
                    continue;
                }
                const u64 x = ConstantWord(words, composite.operands[2]);
                const u64 y = ConstantWord(words, composite.operands[3]);
                if (x == 2 && y == 3) {
                    offset_composite = composite.operands[1];
                }
            }
            Expect(offset_composite != 0, "IMAGE_GATHER4_LZ_O semantics: offset is (2, 3)");
            // Both components must be extracted from that composite and converted to float
            // before they are added to the texel coordinates.
            u32 folded_components = 0;
            bool offset_index_seen[2] = {false, false};
            for (const SpvOp& extract : FindOps(words, spv::Op::OpCompositeExtract)) {
                if (extract.count != 4 || extract.operands[2] != offset_composite) {
                    continue;
                }
                if (extract.operands[3] < 2) {
                    offset_index_seen[extract.operands[3]] = true;
                }
                for (const SpvOp& convert : FindOps(words, spv::Op::OpConvertSToF)) {
                    if (convert.count >= 3 && convert.operands[2] == extract.operands[1]) {
                        ++folded_components;
                        break;
                    }
                }
            }
            ExpectEq(folded_components, 2,
                     "IMAGE_GATHER4_LZ_O semantics: offset x/y reach the coordinates");
            Expect(offset_index_seen[0] && offset_index_seen[1],
                   "IMAGE_GATHER4_LZ_O semantics: offset components 0 and 1 are both used");
            u32 channel_extracts = 0;
            for (const SpvOp& extract : FindOps(words, spv::Op::OpCompositeExtract)) {
                if (extract.count == 4 && extract.operands[3] == 3) {
                    ++channel_extracts;
                }
            }
            ExpectEq(channel_extracts, 4,
                     "IMAGE_GATHER4_LZ_O semantics: every texel extracts channel 3");
            const auto has_float = [&](u32 bits) {
                for (const SpvOp& constant : FindOps(words, spv::Op::OpConstant)) {
                    if (constant.count >= 3 && constant.operands[2] == bits &&
                        IsFloatType(words, constant.operands[0])) {
                        return true;
                    }
                }
                return false;
            };
            Expect(has_float(0x3f000000u) && has_float(0x3fc00000u),
                   "IMAGE_GATHER4_LZ_O semantics: texel centres use 0.5 and 1.5");
        }
    }
}

void TestSwizzle() {
    // DS_SWIZZLE_B32 is a lane permutation, not an LDS access. Both control forms must lower to
    // subgroup shuffles: bitmask mode inside each 32-lane half, quad mode inside each quad.
    GcnInst bitmask = MakeDs("DS_SWIZZLE_B32", 4, 0x00, 0x04); // and 0, or 0, xor 1
    Src(bitmask, 0, OperandField::VectorGPR, 4); // VADDR: the permuted value
    Src(bitmask, 1, OperandField::VectorGPR, 5); // DATA0: unused by the hardware
    Dst(bitmask, 0, OperandField::VectorGPR, 0);
    GcnInst quad = MakeDs("DS_SWIZZLE_B32", 4, 0x39, 0x80); // quad selects 1,2,3,0
    Src(quad, 0, OperandField::VectorGPR, 4);
    Src(quad, 1, OperandField::VectorGPR, 5);
    Dst(quad, 0, OperandField::VectorGPR, 1);
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> insts{bitmask, quad, end};
    std::vector<u32> words;
    Spirv::Error error;
    if (!Generate(insts, Spirv::Stage::Fragment, words, error)) {
        return;
    }
    Expect(Validate(words), "DS_SWIZZLE_B32: module validates");
    ExpectEq(CountOpcode(words, spv::Op::OpGroupNonUniformShuffle), 2,
             "DS_SWIZZLE_B32: two subgroup shuffles");
    // Deck/RDNA run wave32; the two 32-lane halves map onto subgroups, so this must pass too.
    if (!Generate(insts, Spirv::Stage::Fragment, words, error, nullptr, nullptr, 32)) {
        return;
    }
    Expect(Validate(words), "DS_SWIZZLE_B32: module validates with subgroup 32");
    if (!Generate(insts, Spirv::Stage::Vertex, words, error)) {
        return;
    }
    Expect(Validate(words), "DS_SWIZZLE_B32: module validates in a vertex program");

    // A subgroup of 16 lanes cannot hold a GCN half; 48/128 do not map a half onto one
    // subgroup (128 exceeds the 64-lane wave), and 0 is the unknown default. The explicit gate
    // must refuse instead of emitting a shuffle that reaches outside its subgroup or renumbers
    // lanes.
    Cfg::Program cfg;
    Cfg::Dominators dominators;
    Cfg::Tree tree;
    Ir::Program ir;
    if (!BuildPipeline(insts, cfg, dominators, tree, ir)) {
        return;
    }
    const Plan::Plan plan = BuildPlanCompat(ir);
    for (const u32 size : {0u, 16u, 48u, 128u}) {
        Spirv::Error refusal;
        const bool ok = GenerateSpirvCompat(ir, cfg, dominators, tree, plan, Spirv::Stage::Fragment,
                                        words, &refusal, nullptr, size);
        Expect(!ok, "DS_SWIZZLE_B32 is refused with subgroup " + std::to_string(size));
        Expect(refusal.reason == "wave_size", "DS_SWIZZLE_B32 refusal reason is wave_size");
    }
}

void TestImageQueries() {
    {
        GcnInst resinfo = Make("IMAGE_GET_RESINFO", Encoding::MIMG, InstCategory::VectorMemory);
        resinfo.control.mimg.dmask = 0xF;
        Src(resinfo, 0, OperandField::VectorGPR, 0);  // LOD
        Src(resinfo, 2, OperandField::ScalarGPR, 4);  // T#
        Dst(resinfo, 0, OperandField::VectorGPR, 4);
        const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
        const std::vector<GcnInst> insts{resinfo, end};
        std::vector<u32> words;
        Spirv::Error error;
        if (Generate(insts, Spirv::Stage::Fragment, words, error)) {
            Expect(Validate(words), "IMAGE_GET_RESINFO: module validates");
        }
    }
    {
        GcnInst lod = Make("IMAGE_GET_LOD", Encoding::MIMG, InstCategory::VectorMemory);
        lod.control.mimg.dmask = 0x3;
        Src(lod, 0, OperandField::VectorGPR, 0);
        Src(lod, 2, OperandField::ScalarGPR, 4); // T#
        Src(lod, 3, OperandField::ScalarGPR, 8); // S#
        Dst(lod, 0, OperandField::VectorGPR, 4);
        const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
        const std::vector<GcnInst> insts{lod, end};
        std::vector<u32> words;
        Spirv::Error error;
        if (Generate(insts, Spirv::Stage::Fragment, words, error)) {
            Expect(Validate(words), "IMAGE_GET_LOD: module validates");
        }
    }
    {
        // OpImageQueryLod is fragment-only; a vertex program must refuse it before emission.
        GcnInst lod = Make("IMAGE_GET_LOD", Encoding::MIMG, InstCategory::VectorMemory);
        lod.control.mimg.dmask = 0x3;
        Src(lod, 0, OperandField::VectorGPR, 0);
        Src(lod, 2, OperandField::ScalarGPR, 4); // T#
        Src(lod, 3, OperandField::ScalarGPR, 8); // S#
        Dst(lod, 0, OperandField::VectorGPR, 4);
        const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
        const std::vector<GcnInst> insts{lod, end};
        Cfg::Program cfg;
        Cfg::Dominators dominators;
        Cfg::Tree tree;
        Ir::Program ir;
        if (!BuildPipeline(insts, cfg, dominators, tree, ir)) {
            return;
        }
        const Plan::Plan plan = BuildPlanCompat(ir);
        std::vector<u32> words;
        Spirv::Error error;
        const bool ok = GenerateSpirvCompat(ir, cfg, dominators, tree, plan,
                                        Spirv::Stage::Vertex, words, &error);
        Expect(!ok, "IMAGE_GET_LOD in a vertex program is refused");
        Expect(error.reason == "image_stage", "GET_LOD vertex refusal reason");
    }
    {
        // A T# used as a storage image and a query is declared with Sampled=2; the query
        // opcodes require a sampled image, so the gate must refuse before emission.
        GcnInst store = Make("IMAGE_STORE", Encoding::MIMG, InstCategory::VectorMemory);
        store.control.mimg.dmask = 0xF;
        Src(store, 0, OperandField::VectorGPR, 0);
        Src(store, 2, OperandField::ScalarGPR, 4); // T#
        Dst(store, 0, OperandField::VectorGPR, 4);
        GcnInst resinfo = Make("IMAGE_GET_RESINFO", Encoding::MIMG, InstCategory::VectorMemory);
        resinfo.control.mimg.dmask = 0xF;
        Src(resinfo, 0, OperandField::VectorGPR, 0);  // LOD
        Src(resinfo, 2, OperandField::ScalarGPR, 4);  // same T#
        Dst(resinfo, 0, OperandField::VectorGPR, 4);
        const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
        const std::vector<GcnInst> insts{store, resinfo, end};
        Cfg::Program cfg;
        Cfg::Dominators dominators;
        Cfg::Tree tree;
        Ir::Program ir;
        if (BuildPipeline(insts, cfg, dominators, tree, ir)) {
            const Plan::Plan plan = BuildPlanCompat(ir);
            std::vector<u32> words;
            Spirv::Error error;
            const bool ok = GenerateSpirvCompat(ir, cfg, dominators, tree, plan,
                                            Spirv::Stage::Fragment, words, &error);
            Expect(!ok, "query on a storage image is refused");
            Expect(error.reason == "image_query", "storage query refusal reason");
        }
    }
}

void TestImageSpecializations() {
    using Spirv::ImageDim;
    using Spirv::ImageSampleClass;
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    // The plan's image slot is what an ImageSpecialization names; it is stable for one program.
    const auto image_slot = [](const std::vector<GcnInst>& insts) -> u32 {
        Cfg::Program cfg;
        Cfg::Dominators dominators;
        Cfg::Tree tree;
        Ir::Program ir;
        if (!BuildPipeline(insts, cfg, dominators, tree, ir)) {
            return Plan::NoSlot;
        }
        const Plan::Plan plan = BuildPlanCompat(ir);
        for (const auto& resource : plan.resources) {
            if (resource.kind == Plan::ResourceKind::Image) {
                return resource.slot;
            }
        }
        return Plan::NoSlot;
    };
    const auto check = [&](std::string_view what, const std::vector<GcnInst>& insts,
                           ImageDim dim, bool arrayed, bool cube, ImageSampleClass sample,
                           spv::Dim want_dim, bool want_arrayed) {
        Spirv::FragmentStageInfo fragment{};
        const u32 slot = image_slot(insts);
        Expect(slot != Plan::NoSlot, std::string(what) + ": plan image slot");
        fragment.images.push_back(
            {slot, dim, arrayed || cube, cube, sample});
        std::vector<u32> words;
        Spirv::Error error;
        if (!Generate(insts, Spirv::Stage::Fragment, words, error, nullptr, nullptr, 64, nullptr,
                      nullptr, false, nullptr, nullptr, &fragment)) {
            Expect(false, std::string(what) + ": module generated");
            return;
        }
        Expect(Validate(words), std::string(what) + ": module validates");
        const auto types = FindOps(words, spv::Op::OpTypeImage);
        ExpectEq(u64(types.size()), 1u, std::string(what) + ": one image type");
        if (!types.empty()) {
            ExpectEq(types[0].operands[2], u32(want_dim), std::string(what) + ": dimension");
            ExpectEq(types[0].operands[4], want_arrayed ? 1u : 0u,
                     std::string(what) + ": arrayed bit");
        }
    };
    {
        const std::vector<GcnInst> insts{MakeImage("IMAGE_SAMPLE_LZ", MimgModifier::Level0), end};
        check("1-D sample", insts, ImageDim::Dim1D, false, false, ImageSampleClass::Float,
              spv::Dim::Dim1D, false);
    }
    {
        // IMAGE_SAMPLE_* with DA reads a slice: the 1-D array view takes (w, slice).
        GcnInst sample = MakeImage("IMAGE_SAMPLE_LZ", MimgModifier::Level0);
        sample.control.mimg.da = 1;
        const std::vector<GcnInst> insts{sample, end};
        check("1-D array sample", insts, ImageDim::Dim1D, true, false,
              ImageSampleClass::Float, spv::Dim::Dim1D, true);
    }
    {
        const std::vector<GcnInst> insts{MakeImage("IMAGE_SAMPLE_LZ", MimgModifier::Level0), end};
        check("3-D sample", insts, ImageDim::Dim3D, false, false, ImageSampleClass::Float,
              spv::Dim::Dim3D, false);
    }
    {
        // A cube T# is a 2-D array view; the GCN (ma, sc, tc) face word is fixed up in the
        // coordinate, not in the declared type.
        const std::vector<GcnInst> insts{MakeImage("IMAGE_SAMPLE_LZ", MimgModifier::Level0), end};
        check("cube sample", insts, ImageDim::Dim2D, false, true, ImageSampleClass::Float,
              spv::Dim::Dim2D, true);
    }
    {
        const std::vector<GcnInst> insts{MakeImage("IMAGE_LOAD", MimgModifier::Level0), end};
        check("UInt 3-D load", insts, ImageDim::Dim3D, false, false, ImageSampleClass::UInt,
              spv::Dim::Dim3D, false);
    }
    {
        const std::vector<GcnInst> insts{MakeImage("IMAGE_LOAD", MimgModifier::Level0), end};
        check("SInt 2-D load", insts, ImageDim::Dim2D, false, false, ImageSampleClass::SInt,
              spv::Dim::Dim2D, false);
    }
    {
        const std::vector<GcnInst> insts{MakeImage("IMAGE_STORE", MimgModifier::Level0), end};
        check("UInt 2-D store", insts, ImageDim::Dim2D, false, false, ImageSampleClass::UInt,
              spv::Dim::Dim2D, false);
    }
    {
        // RESINFO's query result arity follows the declared dimension (a 1-D image's size is a
        // scalar).
        GcnInst resinfo = Make("IMAGE_GET_RESINFO", Encoding::MIMG, InstCategory::VectorMemory);
        resinfo.control.mimg.dmask = 0xF;
        Src(resinfo, 0, OperandField::VectorGPR, 0);
        Src(resinfo, 2, OperandField::ScalarGPR, 4);
        Dst(resinfo, 0, OperandField::VectorGPR, 4);
        const std::vector<GcnInst> insts{resinfo, end};
        check("1-D RESINFO", insts, ImageDim::Dim1D, false, false, ImageSampleClass::Float,
              spv::Dim::Dim1D, false);
    }
    // A compare against an integer T# has no SPIR-V form, and a 3-D depth sample has none either.
    const auto expect_refusal = [&](std::string_view what, const std::vector<GcnInst>& insts,
                                    ImageDim dim, ImageSampleClass sample,
                                    std::string_view want_reason) {
        Spirv::FragmentStageInfo fragment{};
        fragment.images.push_back({image_slot(insts), dim, false, false, sample});
        Cfg::Program cfg;
        Cfg::Dominators dominators;
        Cfg::Tree tree;
        Ir::Program ir;
        if (!BuildPipeline(insts, cfg, dominators, tree, ir)) {
            return;
        }
        const Plan::Plan plan = BuildPlanCompat(ir);
        std::vector<u32> words;
        Spirv::Error error;
        const bool ok = GenerateSpirvCompat(ir, cfg, dominators, tree, plan,
                                        Spirv::Stage::Fragment, words, &error, nullptr, 64,
                                        nullptr, nullptr, nullptr, 65535, nullptr, &fragment);
        Expect(!ok, std::string(what) + ": refused");
        Expect(error.reason == want_reason, std::string(what) + ": refusal reason");
    };
    {
        const std::vector<GcnInst> insts{MakeImage("IMAGE_SAMPLE_C", MimgModifier::Pcf), end};
        expect_refusal("integer compare", insts, ImageDim::Dim2D, ImageSampleClass::UInt,
                       "image_format");
    }
    {
        const std::vector<GcnInst> insts{MakeImage("IMAGE_SAMPLE_C", MimgModifier::Pcf), end};
        expect_refusal("3-D compare", insts, ImageDim::Dim3D, ImageSampleClass::Float,
                       "image_dim");
    }
    // A plain 2-D float entry is exactly the generator's own default: the stage-info filler omits
    // such an entry (keeping the vector -- and the stage hash -- empty for those stages), so the
    // module must be the one generated with no entry at all.
    const auto same_as_no_spec = [&](std::string_view what, const std::vector<GcnInst>& insts,
                                     bool arrayed) {
        Spirv::FragmentStageInfo fragment{};
        fragment.images.push_back(
            {image_slot(insts), ImageDim::Dim2D, arrayed, false, ImageSampleClass::Float});
        std::vector<u32> bare;
        std::vector<u32> plain;
        Spirv::Error error;
        if (!Generate(insts, Spirv::Stage::Fragment, bare, error)) {
            return;
        }
        if (!Generate(insts, Spirv::Stage::Fragment, plain, error, nullptr, nullptr, 64, nullptr,
                      nullptr, false, nullptr, nullptr, &fragment)) {
            return;
        }
        Expect(bare == plain, std::string(what) + ": default entry changes no word");
    };
    {
        const std::vector<GcnInst> insts{MakeImage("IMAGE_SAMPLE_LZ", MimgModifier::Level0), end};
        same_as_no_spec("plain 2-D sample", insts, false);
    }
    {
        GcnInst sample = MakeImage("IMAGE_SAMPLE_LZ", MimgModifier::Level0);
        sample.control.mimg.da = 1;
        const std::vector<GcnInst> insts{sample, end};
        same_as_no_spec("2-D array sample", insts, true);
    }
    // The same equality in the bindless form: the set-1 array choice (ImageBindlessEligible) and
    // the array's declared type must not differ between an omitted entry and a plain 2-D float
    // one, while the module must really use the arrays (else the comparison is vacuous).
    const auto bindless_same_as_no_spec = [&](std::string_view what,
                                              const std::vector<GcnInst>& insts, bool arrayed) {
        Cfg::Program cfg;
        Cfg::Dominators dominators;
        Cfg::Tree tree;
        Ir::Program ir;
        if (!BuildPipeline(insts, cfg, dominators, tree, ir)) {
            return;
        }
        const Plan::Plan plan = BuildPlanCompat(ir);
        const Spirv::BindlessInfo bindless = Spirv::BindlessInfoFor(plan);
        Spirv::FragmentStageInfo fragment{};
        fragment.images.push_back(
            {image_slot(insts), ImageDim::Dim2D, arrayed, false, ImageSampleClass::Float});
        std::vector<u32> bare;
        std::vector<u32> plain;
        std::vector<u32> set0;
        Spirv::Error error;
        if (!Generate(insts, Spirv::Stage::Fragment, bare, error, nullptr, nullptr, 64, nullptr,
                      nullptr, false, nullptr, nullptr, nullptr, false, nullptr, &bindless)) {
            return;
        }
        if (!Generate(insts, Spirv::Stage::Fragment, plain, error, nullptr, nullptr, 64, nullptr,
                      nullptr, false, nullptr, nullptr, &fragment, false, nullptr, &bindless)) {
            return;
        }
        if (!Generate(insts, Spirv::Stage::Fragment, set0, error)) {
            return;
        }
        Expect(bare == plain, std::string(what) + ": bindless default entry changes no word");
        Expect(bare != set0, std::string(what) + ": bindless module differs from set 0");
    };
    {
        const std::vector<GcnInst> insts{MakeImage("IMAGE_SAMPLE_LZ", MimgModifier::Level0), end};
        bindless_same_as_no_spec("plain 2-D sample", insts, false);
    }
    {
        GcnInst sample = MakeImage("IMAGE_SAMPLE_LZ", MimgModifier::Level0);
        sample.control.mimg.da = 1;
        const std::vector<GcnInst> insts{sample, end};
        bindless_same_as_no_spec("2-D array sample", insts, true);
    }
    {
        // Control: the comparison above is only meaningful if another view is another module.
        const std::vector<GcnInst> insts{MakeImage("IMAGE_SAMPLE_LZ", MimgModifier::Level0), end};
        Spirv::FragmentStageInfo fragment{};
        fragment.images.push_back(
            {image_slot(insts), ImageDim::Dim3D, false, false, ImageSampleClass::Float});
        std::vector<u32> bare;
        std::vector<u32> specialized;
        Spirv::Error error;
        if (Generate(insts, Spirv::Stage::Fragment, bare, error) &&
            Generate(insts, Spirv::Stage::Fragment, specialized, error, nullptr, nullptr, 64,
                     nullptr, nullptr, false, nullptr, nullptr, &fragment)) {
            Expect(bare != specialized, "3-D entry changes the module");
        }
    }
    // A T# number conversion runs in the module after the fetch (the old frontend's
    // ApplyReadNumberConversionVec4). SrgbToNorm takes the sRGB curve per channel; the integer
    // Sint8ToSnormNz form converts the SInt texel bits through the odd-value rescale.
    const auto check_conversion = [&](std::string_view what, Gcn::NumberConversion conversion,
                                      ImageSampleClass sample, spv::Op probe, u32 want) {
        const std::vector<GcnInst> insts{MakeImage("IMAGE_SAMPLE_LZ", MimgModifier::Level0), end};
        Spirv::FragmentStageInfo fragment{};
        Spirv::ImageSpecialization entry{};
        entry.slot = image_slot(insts);
        entry.sample = sample;
        entry.num_conversion = conversion;
        fragment.images.push_back(entry);
        std::vector<u32> words;
        Spirv::Error error;
        if (!Generate(insts, Spirv::Stage::Fragment, words, error, nullptr, nullptr, 64, nullptr,
                      nullptr, false, nullptr, nullptr, &fragment)) {
            Expect(false, std::string(what) + ": module generated");
            return;
        }
        Expect(Validate(words), std::string(what) + ": module validates");
        ExpectEq(CountOpcode(words, probe), want, std::string(what) + ": converted channels");
        // The converted value is float; each VGPR word is its bitcast, not the raw texel bits.
        Expect(CountOpcode(words, spv::Op::OpBitcast) >= want,
               std::string(what) + ": converted words bitcast");
    };
    {
        check_conversion("SrgbToNorm", Gcn::NumberConversion::SrgbToNorm, ImageSampleClass::Float,
                         spv::Op::OpFOrdGreaterThan, 4);
    }
    {
        check_conversion("Sint8ToSnormNz", Gcn::NumberConversion::Sint8ToSnormNz,
                         ImageSampleClass::SInt, spv::Op::OpConvertSToF, 4);
    }
    {
        // A runtime sample offset folds into the coordinate through the level-0 extent. An
        // arrayed view's size query carries the layer, so its result has the coordinate arity
        // (1-D array: vec2, 2-D array/cube: vec3), while the offset itself stays spatial.
        GcnInst seed = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
        Src(seed, 0, OperandField::VectorGPR, 5); // undefined v5: a runtime value
        Dst(seed, 0, OperandField::VectorGPR, 0);
        const std::vector<GcnInst> insts{seed, MakeImage("IMAGE_SAMPLE_O", MimgModifier::Offset),
                                         end};
        check("1-D array runtime offset", insts, ImageDim::Dim1D, true, false,
              ImageSampleClass::Float, spv::Dim::Dim1D, true);
        check("2-D array runtime offset", insts, ImageDim::Dim2D, true, false,
              ImageSampleClass::Float, spv::Dim::Dim2D, true);
    }
}

void TestDynamicSamplerReason() {
    // A bindless S# read from VGPRs is not traceable; the refusal must name the plan reason
    // instead of a bare "sampler", which is what the step-6 corpus breakdown needed.
    std::vector<GcnInst> insts;
    for (u32 i = 0; i < 4; ++i) {
        GcnInst lane = Make("V_READFIRSTLANE_B32", Encoding::VOP1, InstCategory::VectorALU);
        Src(lane, 0, OperandField::VectorGPR, i);
        Dst(lane, 0, OperandField::ScalarGPR, 8 + i);
        insts.push_back(lane);
    }
    GcnInst sample = Make("IMAGE_SAMPLE", Encoding::MIMG, InstCategory::VectorMemory);
    sample.control.mimg.dmask = 0xF;
    Src(sample, 0, OperandField::VectorGPR, 0);
    Src(sample, 2, OperandField::ScalarGPR, 4);  // T#
    Src(sample, 3, OperandField::ScalarGPR, 2);  // S# = s8..s11 from the lane reads
    Dst(sample, 0, OperandField::VectorGPR, 4);
    insts.push_back(sample);
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    insts.push_back(end);

    Cfg::Program cfg;
    Cfg::Dominators dominators;
    Cfg::Tree tree;
    Ir::Program ir;
    if (!BuildPipeline(insts, cfg, dominators, tree, ir)) {
        return;
    }
    const Plan::Plan plan = BuildPlanCompat(ir);
    bool dynamic_sampler = false;
    for (const Plan::DynamicUse& use : plan.dynamic) {
        if (use.kind == Plan::ResourceKind::Sampler) {
            dynamic_sampler = true;
            Expect(use.reason == Plan::DynamicReason::Vgpr, "plan sampler reason is vgpr");
        }
    }
    Expect(dynamic_sampler, "plan records a dynamic sampler");
    std::vector<u32> words;
    Spirv::Error error;
    const bool ok =
        GenerateSpirvCompat(ir, cfg, dominators, tree, plan, Spirv::Stage::Fragment, words, &error);
    if (ok || error.reason != "dynamic_resource" || error.detail != "sampler:vgpr") {
        std::printf("bindless sampler: ok=%d reason=%s detail=%s\n", ok ? 1 : 0,
                    error.reason.c_str(), error.detail.c_str());
    }
    Expect(!ok, "bindless sampler is refused");
    Expect(error.reason == "dynamic_resource", "bindless sampler refusal reason");
    Expect(error.detail == "sampler:vgpr", "bindless sampler detail names the plan reason");
}

Gcn::Sampler MakeSampler(std::array<u32, 4> dwords) {
    static_assert(sizeof(dwords) == sizeof(Gcn::Sampler));
    Gcn::Sampler sampler{};
    std::memcpy(&sampler, dwords.data(), sizeof(dwords));
    return sampler;
}

std::array<u32, 4> SamplerDwords(const Gcn::Sampler& sampler) {
    std::array<u32, 4> dwords{};
    std::memcpy(dwords.data(), &sampler, sizeof(dwords));
    return dwords;
}

void TestSamplerEdits() {
    // Each mask is the one trace.cpp recognizes; ClampLastTexel is the and-then-or form and
    // must also clear the clamp field, exactly as ForceLastTexelXyClamp does.
    const u32 base = 0xffffffffu;
    ExpectEq(Plan::ApplySamplerEdits(base, Plan::SamplerEditAnisoOffAtLod0), 0xfffff1ffu,
             "sampler edit: aniso off at LOD 0");
    ExpectEq(Plan::ApplySamplerEdits(base, Plan::SamplerEditClampWrap), 0xfffffe00u,
             "sampler edit: clamp wrap");
    ExpectEq(Plan::ApplySamplerEdits(base, Plan::SamplerEditClampLastTexel), 0xfffffe12u,
             "sampler edit: clamp last texel");
    ExpectEq(Plan::ApplySamplerEdits(base, Plan::SamplerEditClearAniso), 0xfff8f1ffu,
             "sampler edit: clear aniso");
    ExpectEq(Plan::ApplySamplerEdits(base, 0), base, "sampler edit: none");
    ExpectEq(Plan::ApplySamplerEdits(base, Plan::SamplerEditClampWrap |
                                               Plan::SamplerEditClampLastTexel),
             0xfffffe12u, "sampler edit: wrap then last texel");
    ExpectEq(Plan::ApplySamplerEdits(base, Plan::SamplerEditClampLastTexel |
                                               Plan::SamplerEditClampWrap),
             0xfffffe12u, "sampler edit: last texel does not depend on order");

    const std::array<u32, 4> dwords{0xffffffffu, 0x12345678u, 0x9abcdef0u, 0x0fedcba9u};
    const Gcn::Sampler sharp = MakeSampler(dwords);
    const Gcn::Sampler edited = Plan::ApplySamplerEdits(sharp, Plan::SamplerEditClearAniso);
    const std::array<u32, 4> result = SamplerDwords(edited);
    ExpectEq(result[0], 0xfff8f1ffu, "sampler edit: dword 0 rewritten");
    ExpectEq(result[1], dwords[1], "sampler edit: dword 1 unchanged");
    ExpectEq(result[2], dwords[2], "sampler edit: dword 2 unchanged");
    ExpectEq(result[3], dwords[3], "sampler edit: dword 3 unchanged");

    Plan::Resource resource;
    resource.kind = Plan::ResourceKind::Sampler;
    resource.sampler_edits = Plan::SamplerEditClampWrap | Plan::SamplerEditClampLastTexel;
    ExpectEq(SamplerDwords(resource.EditedSampler(sharp))[0], 0xfffffe12u,
             "plan resource: the binder-facing S# carries the edits");
}

GcnInst MakeExp(u32 target, u32 en) {
    GcnInst exp = Make("EXP", Encoding::EXP, InstCategory::Export);
    exp.control.exp.target = u8(target);
    exp.control.exp.en = u8(en);
    for (u32 i = 0; i < 4; ++i) {
        Src(exp, i, OperandField::VectorGPR, i);
    }
    return exp;
}

void TestExportMap() {
    Gcn::VsOutputControl control{};
    control.vs_out_misc_enable = 1;
    control.use_vtx_point_size = 1;
    control.use_vtx_render_target_idx = 1;
    control.use_vtx_viewport_idx = 1;
    control.vs_out_ccdist0_enable = 1;
    control.clip_distance_enable = 0x3;
    control.cull_distance_enable = 0x4;
    const Spirv::VertexExportMap map = Spirv::VertexExportMapFromControl(control);
    Expect(map.position[0][0] == Spirv::ExportSlot{Spirv::ExportOutput::PointSize, 0},
           "export map: misc.x is the point size");
    Expect(map.position[0][1].output == Spirv::ExportOutput::None,
           "export map: the edge flag has no host output");
    Expect(map.position[0][2] == Spirv::ExportSlot{Spirv::ExportOutput::Layer, 0},
           "export map: misc.z is gl_Layer");
    Expect(map.position[0][3] == Spirv::ExportSlot{Spirv::ExportOutput::ViewportIndex, 0},
           "export map: misc.w is gl_ViewportIndex");
    Expect(map.position[1][0] == Spirv::ExportSlot{Spirv::ExportOutput::ClipDistance, 0},
           "export map: first clip distance");
    Expect(map.position[1][1] == Spirv::ExportSlot{Spirv::ExportOutput::ClipDistance, 1},
           "export map: second clip distance");
    Expect(map.position[1][2] == Spirv::ExportSlot{Spirv::ExportOutput::CullDistance, 2},
           "export map: first cull distance");
    Expect(map.position[1][3].output == Spirv::ExportOutput::None,
           "export map: disabled distance component");
    for (const auto& slot : map.position[2]) {
        Expect(slot.output == Spirv::ExportOutput::None, "export map: POS3 unused");
    }

    // The kill flag takes component 2 from the render target index (MapOutputs).
    control.use_vtx_kill_flag = 1;
    const Spirv::VertexExportMap killed = Spirv::VertexExportMapFromControl(control);
    Expect(killed.position[0][2].output == Spirv::ExportOutput::None,
           "export map: kill flag has no host output");

    // A disabled misc vector compacts the first enabled distance vector into POS1, as MapOutputs
    // does; enabling ccdist1 makes that vector carry distance indices 4..7.
    Gcn::VsOutputControl compact{};
    compact.vs_out_ccdist1_enable = 1;
    compact.clip_distance_enable = 0x10;
    const Spirv::VertexExportMap compacted = Spirv::VertexExportMapFromControl(compact);
    Expect(compacted.position[0][0] == Spirv::ExportSlot{Spirv::ExportOutput::ClipDistance, 4},
           "export map: distance vector compacts into POS1");

    const Spirv::VertexExportMap defaults = Spirv::DefaultVertexExportMap();
    Expect(defaults.position[0][0].output == Spirv::ExportOutput::PointSize,
           "default export map: POS1.x is the point size");
    Expect(defaults.position[0][1].output == Spirv::ExportOutput::None &&
               defaults.position[1][0].output == Spirv::ExportOutput::None &&
               defaults.position[2][0].output == Spirv::ExportOutput::None,
           "default export map: no other outputs");
}

void TestExportVmDiscard() {
    // VM marks an export valid only for lanes inside EXEC: the old frontend discards the other
    // lanes at the instruction (frontend/translate/export.cpp). The per-lane v2 module has to
    // demote them as well, but only where the lane's EXEC bit can be zero: the old SSA fold
    // drops the discard when GetExec reaches the prologue's all-ones value, and an
    // unconditional demote would disable the early depth test for the whole pipeline.
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    GcnInst exp = MakeExp(0, 0x1);
    exp.control.exp.vm = 1;

    // Straight-line code never narrows EXEC: every lane is active at the export.
    const std::vector<GcnInst> full_exec{exp, end};
    std::vector<u32> words;
    Spirv::Error error;
    if (!Generate(full_exec, Spirv::Stage::Fragment, words, error)) {
        return;
    }
    Expect(Validate(words), "EXP vm, full EXEC: the module validates");
    ExpectEq(CountOpcode(words, spv::Op::OpDemoteToHelperInvocationEXT), 0,
             "EXP vm, full EXEC: no demote");
    ExpectEq(CountOpcode(words, spv::Op::OpExtension), 0,
             "EXP vm, full EXEC: no demote extension");

    // A SAVEEXEC before the export can mask lanes out: they must not write.
    GcnInst saveexec = Make("S_AND_SAVEEXEC_B64", Encoding::SOP1, InstCategory::ScalarALU);
    Src(saveexec, 0, OperandField::ScalarGPR, 2, ScalarType::Uint64);
    Dst(saveexec, 0, OperandField::ScalarGPR, 0, ScalarType::Uint64);
    const std::vector<GcnInst> narrowed{saveexec, exp, end};
    if (!Generate(narrowed, Spirv::Stage::Fragment, words, error)) {
        Expect(false, "EXP vm, narrowed EXEC: the module builds");
        return;
    }
    Expect(Validate(words), "EXP vm, narrowed EXEC: the module validates");
    ExpectEq(CountOpcode(words, spv::Op::OpDemoteToHelperInvocationEXT), 1,
             "EXP vm, narrowed EXEC: one conditional demote");
    ExpectEq(CountOpcode(words, spv::Op::OpExtension), 1,
             "EXP vm, narrowed EXEC: the demote extension is declared");

    // Without the flag the export is unconditional; a vertex export never discards (the old
    // path gates the discard on the fragment stage).
    const GcnInst plain = MakeExp(0, 0x1);
    const std::vector<GcnInst> plain_insts{plain, end};
    if (Generate(plain_insts, Spirv::Stage::Fragment, words, error)) {
        ExpectEq(CountOpcode(words, spv::Op::OpDemoteToHelperInvocationEXT), 0,
                 "EXP without vm: no demote");
    }
    GcnInst position = MakeExp(12, 0x1);
    position.control.exp.vm = 1;
    const std::vector<GcnInst> vertex_insts{position, end};
    if (Generate(vertex_insts, Spirv::Stage::Vertex, words, error)) {
        ExpectEq(CountOpcode(words, spv::Op::OpDemoteToHelperInvocationEXT), 0,
                 "vertex EXP vm: no fragment discard");
    }
}

void TestVertexExportMap() {
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    {
        // Without a map POS1..3 stay an explicit refusal, not a silent loss.
        const std::vector<GcnInst> insts{MakeExp(13, 0xF), end};
        Cfg::Program cfg;
        Cfg::Dominators dominators;
        Cfg::Tree tree;
        Ir::Program ir;
        if (BuildPipeline(insts, cfg, dominators, tree, ir)) {
            const Plan::Plan plan = BuildPlanCompat(ir);
            std::vector<u32> words;
            Spirv::Error error;
            const bool ok = GenerateSpirvCompat(ir, cfg, dominators, tree, plan,
                                            Spirv::Stage::Vertex, words, &error);
            Expect(!ok, "EXP 13 without a map is refused");
            Expect(error.reason == "export_target" && error.detail == "13",
                   "EXP 13 refusal names the target");
        } else {
            Expect(false, "EXP 13 test: the pipeline did not build");
        }
    }
    {
        // Point size, gl_Layer and gl_ViewportIndex in one POS1 export.
        Spirv::VertexExportMap map;
        map.position[0][0] = {Spirv::ExportOutput::PointSize, 0};
        map.position[0][1] = {Spirv::ExportOutput::Layer, 0};
        map.position[0][2] = {Spirv::ExportOutput::ViewportIndex, 0};
        const std::vector<GcnInst> insts{MakeExp(13, 0xF), end};
        std::vector<u32> words;
        Spirv::Error error;
        if (Generate(insts, Spirv::Stage::Vertex, words, error, nullptr, &map)) {
            Expect(Validate(words), "POS1 point size/layer/viewport: module validates");
        }
    }
    {
        // Clip distances use their map index, cull distances their own built-in.
        Spirv::VertexExportMap map;
        map.position[1][0] = {Spirv::ExportOutput::ClipDistance, 0};
        map.position[1][1] = {Spirv::ExportOutput::ClipDistance, 3};
        map.position[2][0] = {Spirv::ExportOutput::CullDistance, 2};
        const std::vector<GcnInst> insts{MakeExp(14, 0x3), MakeExp(15, 0x1), end};
        std::vector<u32> words;
        Spirv::Error error;
        if (Generate(insts, Spirv::Stage::Vertex, words, error, nullptr, &map)) {
            Expect(Validate(words), "POS2/POS3 clip and cull distances: module validates");
        }
    }
    {
        // A malformed map index is refused instead of writing outside the built-in array.
        Spirv::VertexExportMap map;
        map.position[1][0] = {Spirv::ExportOutput::ClipDistance, 8};
        const std::vector<GcnInst> insts{MakeExp(14, 0x1), end};
        Cfg::Program cfg;
        Cfg::Dominators dominators;
        Cfg::Tree tree;
        Ir::Program ir;
        if (BuildPipeline(insts, cfg, dominators, tree, ir)) {
            const Plan::Plan plan = BuildPlanCompat(ir);
            std::vector<u32> words;
            Spirv::Error error;
            const bool ok = GenerateSpirvCompat(ir, cfg, dominators, tree, plan,
                                            Spirv::Stage::Vertex, words, &error, &map);
            Expect(!ok && error.reason == "export_target",
                   "out-of-range distance index is refused");
        } else {
            Expect(false, "distance index test: the pipeline did not build");
        }
    }
    {
        // The map the runtime has at compile time (BuildRuntimeInfo) must reach v2 as the same
        // POS1..3 map the control register gives; GCN-only flags have no Vulkan output.
        Gcn::VsOutputControl control{};
        control.vs_out_misc_enable = 1;
        control.use_vtx_point_size = 1;
        control.use_vtx_kill_flag = 1;
        control.use_vtx_viewport_idx = 1;
        control.clip_distance_enable = 0x1;
        control.cull_distance_enable = 0x4;
        control.vs_out_ccdist0_enable = 1;
        Shader::RuntimeInfo runtime_info{};
        runtime_info.Initialize(Shader::HwStage::Vertex, Shader::SwStage::Vertex);
        runtime_info.hw.vs.num_outputs = 2;
        runtime_info.hw.vs.outputs[0] = {Shader::Output::PointSize, Shader::Output::KillFlag,
                                         Shader::Output::None, Shader::Output::ViewportIndex};
        runtime_info.hw.vs.outputs[1] = {Shader::Output::ClipDist0, Shader::Output::None,
                                         Shader::Output::CullDist2, Shader::Output::None};
        const auto converted = Vulkan::ShaderV2::ExportMapFromRuntimeInfo(runtime_info);
        const auto expected = Spirv::VertexExportMapFromControl(control);
        Expect(converted == expected,
               "runtime export map matches PA_CL_VS_OUT_CNTL (kill flag dropped)");
    }
}

// Whether a module decorates some variable with a Location.
bool HasLocation(std::span<const u32> words, u32 location) {
    for (const SpvOp& deco : FindOps(words, spv::Op::OpDecorate)) {
        if (deco.count >= 3 && deco.operands[1] == u32(spv::Decoration::Location) &&
            deco.operands[2] == location) {
            return true;
        }
    }
    return false;
}

void TestKhrManualInterpolation() {
    // A Turing-or-later NVIDIA host (and Intel, RADV) has SPV_KHR_fragment_shader_barycentric but
    // not AMD's explicit vertex parameters: the old frontend interpolates by hand there,
    // (P1-P0)*I+P0 and (P2-P0)*J+dst (frontend/translate/vector_interpolation.cpp), from one
    // PerVertexKHR array per input. KHR's barycentrics are three weights, so the GCN I/J pair
    // reads components 1 and 2 (the AMD builtins carry the two directly).
    auto generate = [](bool centroid, bool sample, bool nopersp, std::vector<u32>& words,
                       Spirv::Error& error) {
        GcnInst p1 = Make("V_INTERP_P1_F32", Encoding::VINTRP,
                          InstCategory::VectorInterpolation);
        p1.control.vintrp.attr = 0;
        p1.control.vintrp.chan = 1;
        Src(p1, 0, OperandField::VectorGPR, 0);
        Dst(p1, 0, OperandField::VectorGPR, 4);
        GcnInst p2 = Make("V_INTERP_P2_F32", Encoding::VINTRP,
                          InstCategory::VectorInterpolation);
        p2.control.vintrp.attr = 0;
        p2.control.vintrp.chan = 2;
        Src(p2, 0, OperandField::VectorGPR, 1);
        Dst(p2, 0, OperandField::VectorGPR, 4);
        const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
        const std::vector<GcnInst> insts{p1, p2, end};

        Spirv::FragmentStageInfo fragment;
        fragment.num_inputs = 1;
        fragment.inputs[0].location = 0;
        fragment.persp_center = !centroid && !sample && !nopersp;
        fragment.persp_centroid = centroid;
        fragment.persp_sample = sample;
        fragment.linear_center = nopersp;
        fragment.barycentrics = Spirv::BarycentricMode::Khr;
        fragment.manual_interpolation = true;
        return Generate(insts, Spirv::Stage::Fragment, words, error, nullptr, nullptr, 64,
                        nullptr, nullptr, false, nullptr, nullptr, &fragment);
    };
    {
        std::vector<u32> words;
        Spirv::Error error;
        if (!generate(false, false, false, words, error)) {
            return;
        }
        Expect(Validate(words), "KHR manual interp: module validates");
        Expect(HasCapability(words, spv::Capability::FragmentBarycentricKHR),
               "KHR manual interp: FragmentBarycentricKHR declared");
        Expect(HasBuiltIn(words, spv::BuiltIn::BaryCoordKHR),
               "KHR manual interp: BaryCoordKHR read");
        Expect(HasDecoration(words, spv::Decoration::PerVertexKHR),
               "KHR manual interp: PerVertexKHR array");
        Expect(!HasCapability(words, spv::Capability::InterpolationFunction),
               "KHR manual interp: no interpolation function");
        ExpectEq(CountOpcode(words, spv::Op::OpFSub), 2,
                 "KHR manual interp: (P1-P0) and (P2-P0) both subtracted");
    }
    {
        std::vector<u32> words;
        Spirv::Error error;
        if (!generate(true, false, false, words, error)) {
            return;
        }
        Expect(Validate(words), "KHR centroid interp: module validates");
        Expect(HasBuiltIn(words, spv::BuiltIn::BaryCoordKHR),
               "KHR centroid interp: BaryCoordKHR read");
        Expect(HasCapability(words, spv::Capability::InterpolationFunction),
               "KHR centroid interp: InterpolationFunction declared");
    }
    {
        std::vector<u32> words;
        Spirv::Error error;
        if (!generate(false, true, false, words, error)) {
            return;
        }
        Expect(Validate(words), "KHR sample interp: module validates");
        Expect(HasCapability(words, spv::Capability::InterpolationFunction),
               "KHR sample interp: InterpolationFunction declared");
        Expect(HasCapability(words, spv::Capability::SampleRateShading),
               "KHR sample interp: SampleRateShading declared");
    }
    {
        std::vector<u32> words;
        Spirv::Error error;
        if (!generate(false, false, true, words, error)) {
            return;
        }
        Expect(Validate(words), "KHR no-perspective interp: module validates");
        Expect(HasBuiltIn(words, spv::BuiltIn::BaryCoordNoPerspKHR),
               "KHR no-perspective interp: BaryCoordNoPerspKHR read");
        Expect(!HasBuiltIn(words, spv::BuiltIn::BaryCoordKHR),
               "KHR no-perspective interp: no perspective builtin");
    }
}

void TestVertexClipDistanceEmulation() {
    // A host without the clip-distance built-in (NVIDIA): the four distances are one vec4
    // varying at Location 0 (the old backend's cldist_attr0) and every other output moves one
    // location up. The fragment module reads the same varying (the next test).
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    Spirv::VertexExportMap map;
    map.position[1][0] = {Spirv::ExportOutput::ClipDistance, 0};
    Spirv::VertexStageInfo vertex;
    vertex.clip_distance_emulation = true;
    const std::vector<GcnInst> insts{MakeExp(12, 0xF), MakeExp(14, 0x1), MakeExp(32, 0xF), end};
    std::vector<u32> words;
    Spirv::Error error;
    if (!Generate(insts, Spirv::Stage::Vertex, words, error, nullptr, &map, 64, nullptr, nullptr,
                  false, nullptr, &vertex)) {
        return;
    }
    Expect(Validate(words), "emulated clip distances: vertex module validates");
    Expect(HasLocation(words, 0), "emulated clip distances: the varying at Location 0");
    Expect(HasLocation(words, 1), "emulated clip distances: the parameter moved up one");
    Expect(!HasLocation(words, 2), "emulated clip distances: no unshifted parameter output");
    Expect(!HasCapability(words, spv::Capability::ClipDistance),
           "emulated clip distances: no ClipDistance built-in");
}

void TestFragmentClipDistanceEmulation() {
    // The fragment side of the same host: the input at Location 0 is the four distances, every
    // interpolant moves one location up (SPI_PS_INPUT_CNTL.OFFSET 2 -> Location 3 here) and an
    // invocation outside a plane becomes a helper invocation instead of a whole-pipeline kill.
    GcnInst p2 = Make("V_INTERP_P2_F32", Encoding::VINTRP, InstCategory::VectorInterpolation);
    p2.control.vintrp.attr = 0;
    p2.control.vintrp.chan = 1;
    Src(p2, 0, OperandField::VectorGPR, 0);
    Dst(p2, 0, OperandField::VectorGPR, 4);
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> insts{p2, end};

    Spirv::FragmentStageInfo fragment;
    fragment.num_inputs = 1;
    fragment.inputs[0].location = 2;
    fragment.persp_center = true;
    fragment.barycentrics = Spirv::BarycentricMode::Amd;
    fragment.clip_distance_emulation = true;
    std::vector<u32> words;
    Spirv::Error error;
    if (!Generate(insts, Spirv::Stage::Fragment, words, error, nullptr, nullptr, 64, nullptr,
                  nullptr, false, nullptr, nullptr, &fragment)) {
        return;
    }
    Expect(Validate(words), "emulated clip distances: fragment module validates");
    Expect(HasLocation(words, 0), "emulated clip distances: reads the varying at Location 0");
    Expect(HasLocation(words, 3), "emulated clip distances: offset 2 forms Location 3");
    Expect(!HasLocation(words, 2), "emulated clip distances: nothing stays at offset 2");
    Expect(HasCapability(words, spv::Capability::DemoteToHelperInvocation),
           "emulated clip distances: DemoteToHelperInvocation declared");
    ExpectEq(CountOpcode(words, spv::Op::OpDemoteToHelperInvocationEXT), 1,
             "emulated clip distances: one demote for the four planes");
}

void TestKhrManualMovAndIntegerUse() {
    // A non-flat V_INTERP_MOV_F32 has no host interpolant: the manual path reads the per-vertex
    // array (selector 0 is P1, not P0; the old frontend's (source + 1) % 3).
    {
        GcnInst mov = Make("V_INTERP_MOV_F32", Encoding::VINTRP,
                           InstCategory::VectorInterpolation);
        mov.control.vintrp.attr = 0;
        mov.control.vintrp.chan = 2;
        Src(mov, 0, OperandField::VectorGPR, 0);
        Dst(mov, 0, OperandField::VectorGPR, 4);
        const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
        const std::vector<GcnInst> insts{mov, end};

        Spirv::FragmentStageInfo fragment;
        fragment.num_inputs = 1;
        fragment.inputs[0].location = 0;
        fragment.persp_center = true;
        fragment.barycentrics = Spirv::BarycentricMode::Khr;
        fragment.manual_interpolation = true;
        std::vector<u32> words;
        Spirv::Error error;
        if (!Generate(insts, Spirv::Stage::Fragment, words, error, nullptr, nullptr, 64,
                      nullptr, nullptr, false, nullptr, nullptr, &fragment)) {
            return;
        }
        Expect(Validate(words), "KHR manual MOV: module validates");
        Expect(HasDecoration(words, spv::Decoration::PerVertexKHR),
               "KHR manual MOV: per-vertex array");
        ExpectEq(CountOpcode(words, spv::Op::OpFSub), 1, "KHR manual MOV: P1 - P0");
    }
    // The interpolated VGPR holds raw uint bits: an integer consumer after the manual
    // interpolation must still validate. AsU32 can only bitcast when the emitter noted the float
    // type of its OpFma/OpCompositeExtract result (a Turing NVIDIA host, the reason the game's
    // own shaders reached OpBitwiseAnd with a float operand before this).
    {
        GcnInst p1 = Make("V_INTERP_P1_F32", Encoding::VINTRP,
                          InstCategory::VectorInterpolation);
        p1.control.vintrp.attr = 0;
        p1.control.vintrp.chan = 1;
        Src(p1, 0, OperandField::VectorGPR, 0);
        Dst(p1, 0, OperandField::VectorGPR, 4);
        GcnInst p2 = Make("V_INTERP_P2_F32", Encoding::VINTRP,
                          InstCategory::VectorInterpolation);
        p2.control.vintrp.attr = 0;
        p2.control.vintrp.chan = 1;
        Src(p2, 0, OperandField::VectorGPR, 1);
        Dst(p2, 0, OperandField::VectorGPR, 4);
        GcnInst and_inst = Make("V_AND_B32", Encoding::VOP2, InstCategory::VectorALU);
        Src(and_inst, 0, OperandField::VectorGPR, 4);
        Src(and_inst, 1, OperandField::LiteralConst, 1);
        Dst(and_inst, 0, OperandField::VectorGPR, 5);
        const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
        const std::vector<GcnInst> insts{p1, p2, and_inst, end};

        Spirv::FragmentStageInfo fragment;
        fragment.num_inputs = 1;
        fragment.inputs[0].location = 0;
        fragment.persp_center = true;
        fragment.barycentrics = Spirv::BarycentricMode::Khr;
        fragment.manual_interpolation = true;
        std::vector<u32> words;
        Spirv::Error error;
        if (!Generate(insts, Spirv::Stage::Fragment, words, error, nullptr, nullptr, 64,
                      nullptr, nullptr, false, nullptr, nullptr, &fragment)) {
            return;
        }
        Expect(Validate(words), "KHR manual interp: an integer consumer validates");
        ExpectEq(CountOpcode(words, spv::Op::OpBitwiseAnd), 1,
                 "KHR manual interp: the integer consumer is an OpBitwiseAnd");
    }
}

GcnInst ScalarMask(u32 dst, u32 mask) {
    GcnInst inst = Make("S_AND_B32", Encoding::SOP2, InstCategory::ScalarALU);
    Src(inst, 0, OperandField::ScalarGPR, dst);
    Src(inst, 1, OperandField::LiteralConst, mask);
    Dst(inst, 0, OperandField::ScalarGPR, dst);
    return inst;
}

void TestIntegerInterpolationFix() {
    // A host without fragment-shader barycentrics (Pascal) cannot interpolate an integer
    // attribute exactly: the v2 IR pass scales a truncation of an interpolated input by
    // 1 + 2^-16 (the old backend's interpolated_integer_pass) before the conversion. The scale
    // has to sit between the interpolant and the truncation for the module to keep Bloodborne's
    // instanced objects from flickering. The host interpolates here, so the program's P1 stays a
    // no-op and only P2 writes the attribute.
    constexpr u32 EndPgm = 0xBF810000u;
    constexpr u32 CvtU32F32 = 7;    // VOP1
    constexpr u32 CvtFlrI32F32 = 13; // VOP1: V_FLOOR_F32 then V_CVT_I32_F32
    constexpr u32 MovB32 = 1;       // VOP1
    const auto vintrp = [](u32 opcode, u32 vsrc0, u32 vdst) {
        return (0x32u << 26) | (opcode << 16) | (vsrc0 & 0xFFu) | ((vdst & 0xFFu) << 18);
    };
    const auto vop1 = [](u32 opcode, u32 src0, u32 vdst) {
        return (0x3Fu << 25) | (opcode << 9) | (src0 & 0x1FFu) | ((vdst & 0xFFu) << 17);
    };
    // A VOP1 source's 9-bit field names an SGPR at 0..255 and a VGPR at 256+n; VINTRP's source
    // is VGPR-only and stays 0..255.
    const auto vgpr = [](u32 reg) { return 0x100u | (reg & 0xFFu); };
    const auto translate = [](const std::vector<u32>& code, bool fix, std::vector<u32>& words,
                              Spirv::Error& error) {
        Spirv::FragmentStageInfo fragment;
        fragment.num_inputs = 1;
        fragment.inputs[0].location = 0;
        fragment.persp_center = true;
        fragment.integer_interpolation_fix = fix;
        const GcnV2::Translation out = GcnV2::Translate(
            code, Spirv::Stage::Fragment, nullptr, 64, nullptr, 65535, nullptr, nullptr, nullptr,
            &fragment, 0, false, true, nullptr, nullptr, false, false, false, nullptr, 0, false,
            false);
        words = out.spirv;
        if (!out.ok) {
            error.reason = out.reason;
            error.detail = out.detail;
        }
        return out.ok;
    };

    // P2 interpolation, then V_CVT_U32_F32: one scale, feeding the conversion.
    {
        const std::vector<u32> code{vintrp(1, 0, 4), vop1(CvtU32F32, vgpr(4), 5), EndPgm};
        std::vector<u32> words;
        Spirv::Error error;
        if (!translate(code, true, words, error)) {
            std::printf("FAIL: Pascal integer interp: %s: %s\n", error.reason.c_str(),
                        error.detail.c_str());
            ++failures;
            return;
        }
        Expect(Validate(words), "Pascal integer interp: module validates");
        const auto muls = FindOps(words, spv::Op::OpFMul);
        ExpectEq(u64(muls.size()), 1, "Pascal integer interp: one applied scale");
        const auto converts = FindOps(words, spv::Op::OpConvertFToU);
        ExpectEq(u64(converts.size()), 1, "Pascal integer interp: one conversion");
        if (!muls.empty() && !converts.empty()) {
            const SpvOp& mul = muls[0];
            const SpvOp& convert = converts[0];
            ExpectEq(convert.operands[2], mul.operands[1],
                     "Pascal integer interp: the conversion truncates the scaled value");
            ExpectEq(ConstantWord(words, mul.operands[3]), 0x3F800080ull,
                     "Pascal integer interp: the scale is 1 + 2^-16");
        }
    }
    // The same program without the fix: no scale at all (an AMD host and every non-Pascal host
    // reuse that module).
    {
        const std::vector<u32> code{vintrp(1, 0, 4), vop1(CvtU32F32, vgpr(4), 5), EndPgm};
        std::vector<u32> words;
        Spirv::Error error;
        if (!translate(code, false, words, error)) {
            std::printf("FAIL: integer interp off: %s: %s\n", error.reason.c_str(),
                        error.detail.c_str());
            ++failures;
            return;
        }
        Expect(Validate(words), "integer interp off: module validates");
        ExpectEq(u64(CountOpcode(words, spv::Op::OpFMul)), 0,
                 "integer interp off: no scale in the module");
    }
    // A V_MOV_B32 between the interpolation and the conversion adds the IR's Copy node; the
    // scale must still reach the conversion.
    {
        const std::vector<u32> code{vintrp(1, 0, 4), vop1(MovB32, vgpr(4), 4),
                                    vop1(CvtU32F32, vgpr(4), 5), EndPgm};
        std::vector<u32> words;
        Spirv::Error error;
        if (!translate(code, true, words, error)) {
            std::printf("FAIL: integer interp through MOV: %s: %s\n", error.reason.c_str(),
                        error.detail.c_str());
            ++failures;
            return;
        }
        Expect(Validate(words), "integer interp through MOV: module validates");
        const auto muls = FindOps(words, spv::Op::OpFMul);
        ExpectEq(u64(muls.size()), 1, "integer interp through MOV: one applied scale");
        const auto converts = FindOps(words, spv::Op::OpConvertFToU);
        if (!muls.empty() && !converts.empty()) {
            ExpectEq(converts[0].operands[2], muls[0].operands[1],
                     "integer interp through MOV: scale feeds the conversion");
        }
    }
    // V_CVT_FLR_I32_F32 is V_FLOOR_F32 then V_CVT_I32_F32: the scale goes before the floor, so
    // 2.9999998 floors to 3 and not to 2.
    {
        const std::vector<u32> code{vintrp(1, 0, 4), vop1(CvtFlrI32F32, vgpr(4), 5), EndPgm};
        std::vector<u32> words;
        Spirv::Error error;
        if (!translate(code, true, words, error)) {
            std::printf("FAIL: integer interp floor: %s: %s\n", error.reason.c_str(),
                        error.detail.c_str());
            ++failures;
            return;
        }
        Expect(Validate(words), "integer interp floor: module validates");
        const auto muls = FindOps(words, spv::Op::OpFMul);
        ExpectEq(u64(muls.size()), 1, "integer interp floor: one applied scale");
        const auto floors = FindOps(words, spv::Op::OpExtInst);
        const auto converts = FindOps(words, spv::Op::OpConvertFToS);
        ExpectEq(u64(converts.size()), 1, "integer interp floor: one signed conversion");
        bool floor_scaled = false;
        for (const SpvOp& ext : floors) {
            if (ext.count >= 5 && ext.operands[3] == u32(GLSLstd450Floor) && !muls.empty() &&
                ext.operands[4] == muls[0].operands[1]) {
                floor_scaled = true;
            }
        }
        Expect(floor_scaled, "integer interp floor: the floor reads the scaled value");
        if (!muls.empty() && !converts.empty()) {
            Expect(converts[0].operands[2] != muls[0].operands[1],
                   "integer interp floor: the conversion reads the floor, not the scale");
        }
    }
    // V_INTERP_P1_F32 writes nothing when the host interpolates: its destination keeps the
    // previous value, so a conversion of it must not be scaled. Neither may a value that never
    // came from an interpolation.
    {
        const std::vector<u32> code{vintrp(0, 0, 4), vop1(CvtU32F32, vgpr(4), 5), EndPgm};
        std::vector<u32> words;
        Spirv::Error error;
        if (!translate(code, true, words, error)) {
            std::printf("FAIL: integer interp P1: %s: %s\n", error.reason.c_str(),
                        error.detail.c_str());
            ++failures;
            return;
        }
        Expect(Validate(words), "integer interp P1: module validates");
        ExpectEq(u64(CountOpcode(words, spv::Op::OpFMul)), 0,
                 "integer interp P1: the untouched P1 destination is not scaled");
    }
    {
        const std::vector<u32> code{vop1(MovB32, 242, 4), vop1(CvtU32F32, vgpr(4), 5), EndPgm};
        std::vector<u32> words;
        Spirv::Error error;
        if (!translate(code, true, words, error)) {
            std::printf("FAIL: integer interp constant: %s: %s\n", error.reason.c_str(),
                        error.detail.c_str());
            ++failures;
            return;
        }
        Expect(Validate(words), "integer interp constant: module validates");
        ExpectEq(u64(CountOpcode(words, spv::Op::OpFMul)), 0,
                 "integer interp constant: a non-interpolated value is not scaled");
    }
}

void TestSamplerEditGate() {
    // The step-7 review case: RejectSamplerEdits makes the T# dynamic. The image then has no
    // plan slot, but the dynamic S# must still refuse; the fallback image must not bypass the
    // sampler gate (before the fix the module was generated with a fallback sampler).
    std::vector<GcnInst> insts;
    insts.push_back(ScalarMask(4, 0xfffff1ffu)); // T# dword 0 recognized as an S# edit
    for (u32 i = 0; i < 4; ++i) {
        GcnInst lane = Make("V_READFIRSTLANE_B32", Encoding::VOP1, InstCategory::VectorALU);
        Src(lane, 0, OperandField::VectorGPR, i);
        Dst(lane, 0, OperandField::ScalarGPR, 12 + i); // bindless S# in s12..s15
        insts.push_back(lane);
    }
    GcnInst sample = Make("IMAGE_SAMPLE", Encoding::MIMG, InstCategory::VectorMemory);
    sample.control.mimg.dmask = 0xF;
    Src(sample, 0, OperandField::VectorGPR, 0);
    // MIMG SGPR operands are encoded in groups of four (see mem/image.cpp), so code 1 is the
    // T# at s4 and code 3 the S# at s12, matching the registers written above.
    Src(sample, 2, OperandField::ScalarGPR, 1);  // T# = s4..s11
    Src(sample, 3, OperandField::ScalarGPR, 3);  // S# = s12..s15
    Dst(sample, 0, OperandField::VectorGPR, 4);
    insts.push_back(sample);
    insts.push_back(Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl));

    Cfg::Program cfg;
    Cfg::Dominators dominators;
    Cfg::Tree tree;
    Ir::Program ir;
    if (!BuildPipeline(insts, cfg, dominators, tree, ir)) {
        Expect(false, "sampler gate test: the pipeline did not build");
        return;
    }
    const Plan::Plan plan = BuildPlanCompat(ir);
    bool image_dynamic = false;
    bool sampler_dynamic = false;
    for (const Plan::DynamicUse& use : plan.dynamic) {
        if (use.kind == Plan::ResourceKind::Image &&
            use.reason == Plan::DynamicReason::NonLinear) {
            image_dynamic = true;
        }
        if (use.kind == Plan::ResourceKind::Sampler &&
            use.reason == Plan::DynamicReason::Vgpr) {
            sampler_dynamic = true;
        }
    }
    Expect(image_dynamic, "RejectSamplerEdits makes the T# dynamic");
    Expect(sampler_dynamic, "the bindless S# is dynamic");
    std::vector<u32> words;
    Spirv::Error error;
    const bool ok =
        GenerateSpirvCompat(ir, cfg, dominators, tree, plan, Spirv::Stage::Fragment, words, &error);
    Expect(!ok, "a dynamic image does not bypass the sampler gate");
    Expect(error.reason == "dynamic_resource" && error.detail == "sampler:vgpr",
           "the sampler gate still names the plan reason");
}

void TestSamplerEditsAreKept() {
    // A traced S# with a recognized edit stays a sampler resource: the SPIR-V generator binds
    // its slot, and the plan hands the edit to the future binder instead of rejecting it.
    std::vector<GcnInst> insts;
    insts.push_back(ScalarMask(12, 0xfffff1ffu)); // S# dword 0
    GcnInst sample = Make("IMAGE_SAMPLE", Encoding::MIMG, InstCategory::VectorMemory);
    sample.control.mimg.dmask = 0xF;
    Src(sample, 0, OperandField::VectorGPR, 0);
    Src(sample, 2, OperandField::ScalarGPR, 1);  // T# = s4..s11
    Src(sample, 3, OperandField::ScalarGPR, 3);  // S# = s12..s15, masked above
    Dst(sample, 0, OperandField::VectorGPR, 4);
    insts.push_back(sample);
    insts.push_back(Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl));

    Cfg::Program cfg;
    Cfg::Dominators dominators;
    Cfg::Tree tree;
    Ir::Program ir;
    if (!BuildPipeline(insts, cfg, dominators, tree, ir)) {
        Expect(false, "sampler edit test: the pipeline did not build");
        return;
    }
    const Plan::Plan plan = BuildPlanCompat(ir);
    const Plan::Resource* sampler = nullptr;
    for (const Plan::Resource& resource : plan.resources) {
        if (resource.kind == Plan::ResourceKind::Sampler) {
            sampler = &resource;
        }
    }
    Expect(sampler != nullptr, "an edited S# keeps its plan slot");
    if (sampler != nullptr) {
        ExpectEq(sampler->sampler_edits, Plan::SamplerEditAnisoOffAtLod0,
                 "the plan keeps the recognized S# edit");
    }
    std::vector<u32> words;
    Spirv::Error error;
    const bool ok =
        GenerateSpirvCompat(ir, cfg, dominators, tree, plan, Spirv::Stage::Fragment, words, &error);
    Expect(ok, "an edited S# is not a sampler-gate refusal");
    if (ok) {
        Expect(Validate(words), "edited S# module validates");
    }
}

void TestComputeStage() {
    // A compute program: LDS read, TGID in s2 (two user-data dwords), a workgroup barrier and
    // an LDS write. LocalSize, the entry builtins and the workgroup array all come from the
    // COMPUTE_* state, not from the program bytes.
    GcnInst read = MakeDs("DS_READ_B32", 4);
    Src(read, 0, OperandField::VectorGPR, 0); // V0 = LocalInvocationId.x
    Dst(read, 0, OperandField::VectorGPR, 4);
    GcnInst mov = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(mov, 0, OperandField::ScalarGPR, 2); // s2 = TGID.y (two user-data dwords first)
    Dst(mov, 0, OperandField::VectorGPR, 5);
    GcnInst barrier = Make("S_BARRIER", Encoding::SOPP, InstCategory::FlowControl);
    GcnInst write = MakeDs("DS_WRITE_B32", 4);
    Src(write, 0, OperandField::VectorGPR, 5);
    Src(write, 1, OperandField::VectorGPR, 4);
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> insts{read, mov, barrier, write, end};

    Cfg::Program cfg;
    Cfg::Dominators dominators;
    Cfg::Tree tree;
    Ir::Program ir;
    if (!BuildPipeline(insts, cfg, dominators, tree, ir)) {
        return;
    }
    const Plan::Plan plan = BuildPlanCompat(ir);
    Spirv::ComputeInfo info;
    info.num_thread = {8, 8, 1};
    info.tgid_enable = {false, true, false};
    info.user_data_dwords = 2;
    info.lds_size = 1024;

    std::vector<u32> words;
    Spirv::Error error;
    if (!GenerateSpirvCompat(ir, cfg, dominators, tree, plan, Spirv::Stage::Compute, words, &error,
                         nullptr, 64, &info)) {
        std::printf("FAIL: compute: %s %s\n", error.reason.c_str(), error.detail.c_str());
        ++failures;
        return;
    }
    Expect(Validate(words), "compute: module validates");
    ExpectEq(CountOpcode(words, spv::Op::OpControlBarrier), 1, "compute: one control barrier");
    Expect(HasBuiltIn(words, spv::BuiltIn::LocalInvocationId),
           "compute: LocalInvocationId entry");
    Expect(HasBuiltIn(words, spv::BuiltIn::WorkgroupId), "compute: WorkgroupId entry");
    u32 workgroup_vars = 0;
    for (const SpvOp& var : FindOps(words, spv::Op::OpVariable)) {
        if (var.count >= 3 && var.operands[2] == u32(spv::StorageClass::Workgroup)) {
            ++workgroup_vars;
        }
    }
    ExpectEq(workgroup_vars, 1, "compute: one Workgroup variable");
    u32 local_size = 0;
    for (const SpvOp& mode : FindOps(words, spv::Op::OpExecutionMode)) {
        if (mode.count < 5 || mode.operands[1] != u32(spv::ExecutionMode::LocalSize)) {
            continue;
        }
        ++local_size;
        ExpectEq(mode.operands[2], 8, "compute: LocalSize x");
        ExpectEq(mode.operands[3], 8, "compute: LocalSize y");
        ExpectEq(mode.operands[4], 1, "compute: LocalSize z");
    }
    ExpectEq(local_size, 1, "compute: one LocalSize execution mode");

    // The dispatch's FP32 modes are module content, as in the old backend's modules: without
    // them the driver runs the module in whatever FP mode the previous shader left.
    Spirv::ComputeInfo fp = info;
    fp.float_modes.denorm_flush32 = true;
    fp.float_modes.round_to_zero32 = true;
    fp.float_modes.signed_zero_inf_nan32 = true;
    if (!GenerateSpirvCompat(ir, cfg, dominators, tree, plan, Spirv::Stage::Compute, words, &error,
                         nullptr, 64, &fp)) {
        std::printf("FAIL: compute fp modes: %s %s\n", error.reason.c_str(),
                    error.detail.c_str());
        ++failures;
        return;
    }
    u32 denorm_modes = 0;
    u32 rtz_modes = 0;
    u32 inf_nan_modes = 0;
    for (const SpvOp& mode : FindOps(words, spv::Op::OpExecutionMode)) {
        if (mode.count < 3) {
            continue;
        }
        if (mode.operands[1] == u32(spv::ExecutionMode::DenormFlushToZero) &&
            mode.operands[2] == 32) {
            ++denorm_modes;
        }
        if (mode.operands[1] == u32(spv::ExecutionMode::RoundingModeRTZ) &&
            mode.operands[2] == 32) {
            ++rtz_modes;
        }
        if (mode.operands[1] == u32(spv::ExecutionMode::SignedZeroInfNanPreserve) &&
            mode.operands[2] == 32) {
            ++inf_nan_modes;
        }
    }
    ExpectEq(denorm_modes, 1, "compute: one DenormFlushToZero 32 mode");
    ExpectEq(rtz_modes, 1, "compute: one RoundingModeRTZ 32 mode");
    ExpectEq(inf_nan_modes, 1, "compute: one SignedZeroInfNanPreserve 32 mode");
    Expect(Validate(words), "compute fp modes: module validates");
    ExpectEq(CountOpcode(words, spv::Op::OpExtension), 1,
             "compute fp modes: SPV_KHR_float_controls declared");

    // The modes are module content of a graphics stage too: the old backend declares them for
    // VS/PS from the same registers, so a v2 module without them would run in another mode.
    Spirv::FloatModes graphics_modes;
    graphics_modes.denorm_flush32 = true;
    graphics_modes.signed_zero_inf_nan32 = true;
    // A vertex-stage program of its own: the compute IR above uses LDS, which a vertex stage
    // cannot take.
    GcnInst vmov = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(vmov, 0, OperandField::ScalarGPR, 0);
    Dst(vmov, 0, OperandField::VectorGPR, 0);
    const GcnInst vend = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> vs_insts{vmov, vend};
    Cfg::Program vs_cfg;
    Cfg::Dominators vs_dominators;
    Cfg::Tree vs_tree;
    Ir::Program vs_ir;
    if (!BuildPipeline(vs_insts, vs_cfg, vs_dominators, vs_tree, vs_ir)) {
        Expect(false, "vertex fp modes: the pipeline did not build");
        return;
    }
    const Plan::Plan vs_plan = BuildPlanCompat(vs_ir);
    std::vector<u32> vs_words;
    if (!GenerateSpirvCompat(vs_ir, vs_cfg, vs_dominators, vs_tree, vs_plan, Spirv::Stage::Vertex,
                         vs_words, &error, nullptr, 0, nullptr, nullptr, nullptr, 65535, nullptr,
                         nullptr, 0, false, true, &graphics_modes)) {
        std::printf("FAIL: vertex fp modes: %s %s\n", error.reason.c_str(),
                    error.detail.c_str());
        ++failures;
        return;
    }
    u32 vs_denorm = 0;
    u32 vs_inf_nan = 0;
    for (const SpvOp& mode : FindOps(vs_words, spv::Op::OpExecutionMode)) {
        if (mode.count < 3) {
            continue;
        }
        if (mode.operands[1] == u32(spv::ExecutionMode::DenormFlushToZero) &&
            mode.operands[2] == 32) {
            ++vs_denorm;
        }
        if (mode.operands[1] == u32(spv::ExecutionMode::SignedZeroInfNanPreserve) &&
            mode.operands[2] == 32) {
            ++vs_inf_nan;
        }
    }
    ExpectEq(vs_denorm, 1, "vertex: one DenormFlushToZero 32 mode");
    ExpectEq(vs_inf_nan, 1, "vertex: one SignedZeroInfNanPreserve 32 mode");
    Expect(Validate(vs_words), "vertex fp modes: module validates");

    // The dispatch state is required and is part of the module: without it there is no
    // LocalSize, and the wave contract is the old pipeline's requiredSubgroupSize = 64.
    const bool no_info = GenerateSpirvCompat(ir, cfg, dominators, tree, plan, Spirv::Stage::Compute,
                                         words, &error, nullptr, 64, nullptr);
    Expect(!no_info && error.reason == "compute_info", "compute: missing state is refused");
    const bool wave32 = GenerateSpirvCompat(ir, cfg, dominators, tree, plan, Spirv::Stage::Compute,
                                        words, &error, nullptr, 32, &info);
    Expect(wave32 && Validate(words), "compute: wave32 LDS module validates");
    Spirv::ComputeInfo no_lds = info;
    no_lds.lds_size = 0;
    const bool no_window = GenerateSpirvCompat(ir, cfg, dominators, tree, plan, Spirv::Stage::Compute,
                                           words, &error, nullptr, 64, &no_lds);
    Expect(!no_window && error.reason == "lds_size", "compute: LDS without LDS_SIZE is refused");

    // S_BARRIER in a graphics stage has no workgroup to synchronize and stays a refusal.
    const std::vector<GcnInst> barrier_only{barrier, end};
    Cfg::Program cfg2;
    Cfg::Dominators dominators2;
    Cfg::Tree tree2;
    Ir::Program ir2;
    if (!BuildPipeline(barrier_only, cfg2, dominators2, tree2, ir2)) {
        return;
    }
    const Plan::Plan plan2 = BuildPlanCompat(ir2);
    const bool graphics = GenerateSpirvCompat(ir2, cfg2, dominators2, tree2, plan2,
                                          Spirv::Stage::Vertex, words, &error);
    Expect(!graphics && error.reason == "barrier_stage",
           "S_BARRIER outside compute is refused");
}

void TestSplitComputeWave() {
    const auto barriers = [](std::span<const u32> code, spv::Scope scope) {
        u32 count = 0;
        for (const auto& op : FindOps(code, spv::Op::OpControlBarrier)) {
            if (op.count >= 3 && ConstantWord(code, op.operands[0]) == u32(scope)) ++count;
        }
        return count;
    };
    const auto save = [](const std::vector<u32>& code, const std::string& name) {
        if (const char* dir = std::getenv("BB_TEST_SPIRV_DIR")) {
            std::filesystem::create_directories(dir);
            std::ofstream file{std::filesystem::path{dir} / (name + ".spv"), std::ios::binary};
            file.write(reinterpret_cast<const char*>(code.data()), code.size() * sizeof(u32));
            Expect(bool(file), "split compute: module export succeeds");
        }
    };
    // Exercise cross-half operations with a multidimensional LocalSize and a partial wave.
    // Only LocalInvocationId defines the logical lane; subgroup packing must not define it.
    auto cmp = Make("V_CMP_LT_U32", Encoding::VOPC, InstCategory::VectorALU);
    Src(cmp, 0, OperandField::VectorGPR, 0);
    Src(cmp, 1, OperandField::LiteralConst, 32);
    auto first = Make("V_READFIRSTLANE_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(first, 0, OperandField::VectorGPR, 0);
    Dst(first, 0, OperandField::ScalarGPR, 4);
    auto lane = Make("V_READLANE_B32", Encoding::VOP2, InstCategory::VectorALU);
    Src(lane, 0, OperandField::VectorGPR, 0);
    Src(lane, 1, OperandField::LiteralConst, 40);
    Dst(lane, 0, OperandField::ScalarGPR, 5);
    const auto end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> insts{cmp, first, lane, end};
    Cfg::Program cfg;
    Cfg::Dominators dom;
    Cfg::Tree tree;
    Ir::Program ir;
    if (!BuildPipeline(insts, cfg, dom, tree, ir)) return;
    const auto plan = BuildPlanCompat(ir);
    const std::array<std::array<u32, 3>, 7> sizes{{{8, 8, 1}, {3, 11, 2}, {1, 1, 1},
        {32, 1, 1}, {33, 1, 1}, {96, 1, 1}, {128, 1, 1}}};
    for (const auto size : sizes) {
        Spirv::ComputeInfo info;
        info.num_thread = size;
        std::vector<u32> words;
        Spirv::Error error;
        const bool ok = GenerateSpirvCompat(ir, cfg, dom, tree, plan, Spirv::Stage::Compute,
                                        words, &error, nullptr, 32, &info);
        if (!ok) std::printf("split compute refusal: %s %s\n", error.reason.c_str(), error.detail.c_str());
        Expect(ok, "split compute: ballot and cross-half reads generate");
        if (ok) {
            Expect(Validate(words), "split compute: module validates");
            Expect(HasBuiltIn(words, spv::BuiltIn::LocalInvocationId), "split compute: linear local ID");
            Expect(!HasBuiltIn(words, spv::BuiltIn::SubgroupLocalInvocationId), "split compute: no subgroup packing dependency");
            const u32 threads = size[0] * size[1] * size[2];
            ExpectEq(barriers(words, spv::Scope::Workgroup), threads > 32 ? 1 : 0,
                     "split compute: only initialisation synchronises all waves");
            Expect((threads > 32 && CountOpcode(words, spv::Op::OpAtomicLoad) != 0) ||
                   (threads <= 32 && CountOpcode(words, spv::Op::OpLoopMerge) == 0),
                   "split compute: pairs wait on their counter, a single subgroup never spins");
            save(words, "exchange-" + std::to_string(threads));
        }
    }
    std::vector<u32> words;
    Spirv::Error error;
    Expect(!GenerateSpirvCompat(ir, cfg, dom, tree, plan, Spirv::Stage::Vertex,
                            words, &error, nullptr, 32) && error.reason == "wave32_readlane",
           "graphics wave32: explicit cross-half read is refused");

    auto init = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(init, 0, OperandField::LiteralConst, 0);
    Dst(init, 0, OperandField::VectorGPR, 0);
    auto shrink = Make("S_AND_B64", Encoding::SOP2, InstCategory::ScalarALU);
    Src(shrink, 0, OperandField::ExecLo, 0);
    Src(shrink, 1, OperandField::VccLo, 0);
    Dst(shrink, 0, OperandField::ExecLo, 0);
    auto add = Make("V_ADD_I32", Encoding::VOP2, InstCategory::VectorALU);
    Src(add, 0, OperandField::LiteralConst, 1);
    Src(add, 1, OperandField::VectorGPR, 0);
    Dst(add, 0, OperandField::VectorGPR, 0);
    const std::vector<GcnInst> loop{init, cmp, shrink, add, Branch("S_CBRANCH_EXECNZ", -4), end};
    if (BuildPipeline(loop, cfg, dom, tree, ir)) {
        const auto loop_plan = BuildPlanCompat(ir);
        for (const auto stage : {Spirv::Stage::Vertex, Spirv::Stage::Fragment}) {
            Expect(GenerateSpirvCompat(ir, cfg, dom, tree, loop_plan, stage, words, &error, nullptr, 32) && Validate(words),
                   "graphics32: EXEC and VGPR loop phis stay valid");
        }
        Spirv::ComputeInfo loop_info;
        loop_info.num_thread = {128, 1, 1};
        const bool loop_ok = GenerateSpirvCompat(ir, cfg, dom, tree, loop_plan, Spirv::Stage::Compute,
                                             words, &error, nullptr, 32, &loop_info);
        Expect(loop_ok && Validate(words), "split compute: collective in loop header validates");
        if (loop_ok) save(words, "loop-128");
    }

    auto word = Make("S_ANDN2_B32", Encoding::SOP2, InstCategory::ScalarALU);
    Src(word, 0, OperandField::ExecLo, 0);
    Src(word, 1, OperandField::VccLo, 0);
    Dst(word, 0, OperandField::ScalarGPR, 8);
    // For a partial subgroup VCC=live and EXEC=low32 helpers. The only remaining bits
    // are absent/helper-only; SCC must not keep the waterfall loop alive for those bits.
    const std::vector<GcnInst> low_loop{init, cmp, word, Branch("S_CBRANCH_SCC1", -2), end};
    if (BuildPipeline(low_loop, cfg, dom, tree, ir)) {
        const auto low_plan = BuildPlanCompat(ir);
        Expect(GenerateSpirvCompat(ir, cfg, dom, tree, low_plan, Spirv::Stage::Fragment,
                               words, &error, nullptr, 32) && Validate(words),
               "fragment32: B32 saved mask SCC loop validates");

    }

    // VCC can hold scalar data; its high word is not necessarily a wave mask. This
    // counter must advance on wave32 too, or the loop's zero < 5 never becomes false.
    auto counter_init = Make("S_MOV_B32", Encoding::SOP1, InstCategory::ScalarALU);
    Src(counter_init, 0, OperandField::LiteralConst, 0);
    Dst(counter_init, 0, OperandField::VccHi, 0);
    auto counter_add = Make("S_ADD_U32", Encoding::SOP2, InstCategory::ScalarALU);
    Src(counter_add, 0, OperandField::VccHi, 0);
    Src(counter_add, 1, OperandField::LiteralConst, 1);
    Dst(counter_add, 0, OperandField::VccHi, 0);
    auto counter_cmp = Make("S_CMP_LT_U32", Encoding::SOPC, InstCategory::ScalarALU);
    Src(counter_cmp, 0, OperandField::VccHi, 0);
    Src(counter_cmp, 1, OperandField::LiteralConst, 5);
    const std::vector<GcnInst> counter{counter_init, counter_add, counter_cmp,
                                     Branch("S_CBRANCH_SCC1", -3), end};
    if (BuildPipeline(counter, cfg, dom, tree, ir)) {
        const auto counter_plan = BuildPlanCompat(ir);
        for (const u32 width : {32u, 64u}) {
            const bool ok = GenerateSpirvCompat(ir, cfg, dom, tree, counter_plan,
                                            Spirv::Stage::Fragment, words, &error, nullptr, width);
            Expect(ok && Validate(words), "scalar VCC counter: loop validates");
            bool varying_counter = false;
            if (ok) {
                for (const auto& op : FindOps(words, spv::Op::OpULessThan)) {
                    if (ConstantWord(words, op.operands[3]) == 5 &&
                        ConstantWord(words, op.operands[2]) != 0) varying_counter = true;
                }
            }
            Expect(varying_counter, "scalar VCC counter: high word is not replaced by zero");
        }
    }

    // Different waves may take different scalar branches. Exchange waits only for its pair.
    const std::vector<GcnInst> controlled{Branch("S_CBRANCH_SCC1", 1), cmp, first, end};
    if (!BuildPipeline(controlled, cfg, dom, tree, ir)) return;
    const auto controlled_plan = BuildPlanCompat(ir);
    Spirv::ComputeInfo info;
    info.num_thread = {64, 1, 1};
    Expect(GenerateSpirvCompat(ir, cfg, dom, tree, controlled_plan, Spirv::Stage::Compute,
                           words, &error, nullptr, 32, &info) && Validate(words),
           "split compute: one-wave scalar control validates");
    info.num_thread = {128, 1, 1};
    Expect(GenerateSpirvCompat(ir, cfg, dom, tree, controlled_plan, Spirv::Stage::Compute,
                           words, &error, nullptr, 32, &info) && Validate(words),
           "split compute: multi-wave scalar control validates");

    auto scalar_cmp = Make("S_CMP_LT_U32", Encoding::SOPC, InstCategory::ScalarALU);
    Src(scalar_cmp, 0, OperandField::ScalarGPR, 4);
    Src(scalar_cmp, 1, OperandField::LiteralConst, 64);
    auto other_cmp = cmp;
    Src(other_cmp, 1, OperandField::LiteralConst, 96);
    // v0 is local invocation x: wave0 reads 0 into s4, wave1 reads 64. Each branch has
    // its own ballot and cross-half read, with different numbers of rendezvous.
    const std::vector<GcnInst> arms{first, scalar_cmp, Branch("S_CBRANCH_SCC1", 3),
        cmp, first, Branch("S_BRANCH", 2), other_cmp, lane, end};
    if (!BuildPipeline(arms, cfg, dom, tree, ir)) return;
    const auto arms_plan = BuildPlanCompat(ir);
    for (const u32 threads : {66u, 128u}) {
        info.num_thread = {threads, 1, 1};
        const bool ok = GenerateSpirvCompat(ir, cfg, dom, tree, arms_plan, Spirv::Stage::Compute,
                                        words, &error, nullptr, 32, &info);
        Expect(ok && Validate(words), "split compute: two waves in different collective arms validate");
        if (ok) {
            ExpectEq(barriers(words, spv::Scope::Workgroup), 1,
                     "split compute: divergent waves share only the entry barrier");
            save(words, "branches-" + std::to_string(threads));
        }
    }
    info.num_thread = {128, 1, 1};
    Expect(GenerateSpirvCompat(ir, cfg, dom, tree, arms_plan, Spirv::Stage::Compute,
                           words, &error, nullptr, 64, &info) && Validate(words),
           "native64: multi-wave scalar control still validates");
    ExpectEq(CountOpcode(words, spv::Op::OpAtomicLoad), 0, "native64: no pair counters");
    // A future lowering must not silently use a varying predicate as scalar wave control.
    bool changed = false;
    for (auto& value : ir.values) {
        if (value.kind == Ir::ValueKind::Inst && value.var == Ir::GcnReg::Scc()) {
            value.uniform = false;
            changed = true;
        }
    }
    Expect(changed && !GenerateSpirvCompat(ir, cfg, dom, tree, arms_plan, Spirv::Stage::Compute,
                                      words, &error, nullptr, 32, &info) &&
           error.reason == "wave32_workgroup_control",
           "split compute: varying scalar control fails closed");
}

void TestComputeLoopHeaderSelection() {
    // A block is both a loop header and an If header with a different selection merge:
    // 0 cmp; 1 if -> 3 (then) else 2; 2 else arm -> 5; 3 then arm; 4 -> 5; 5 if -> 1
    // (back edge), else 6; 6 join; 7 end. The loop's merge is 6, the If at block 1 joins at 5:
    // SPIR-V allows one merge instruction per block, so the header must end with OpLoopMerge and
    // a branch into a split label that holds the block's instructions and its OpSelectionMerge.
    GcnInst cmp = Make("S_CMP_EQ_U32", Encoding::SOPC, InstCategory::ScalarALU);
    Src(cmp, 0, OperandField::ScalarGPR, 0);
    Src(cmp, 1, OperandField::ScalarGPR, 0);
    GcnInst header = Branch("S_CBRANCH_SCC1", 1); // 1 -> 3, else 2
    GcnInst else_mov = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(else_mov, 0, OperandField::LiteralConst, 1);
    Dst(else_mov, 0, OperandField::VectorGPR, 0);
    GcnInst else_skip = Branch("S_BRANCH", 2); // 2 -> 5
    GcnInst then_mov = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(then_mov, 0, OperandField::LiteralConst, 2);
    Dst(then_mov, 0, OperandField::VectorGPR, 1);
    GcnInst then_join = Branch("S_BRANCH", 0); // 4 -> 5
    GcnInst back = Branch("S_CBRANCH_SCC0", -5); // 5 -> 1, else 6
    GcnInst join = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(join, 0, OperandField::LiteralConst, 3);
    Dst(join, 0, OperandField::VectorGPR, 2);
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> insts{cmp,  header, else_mov, else_skip, then_mov,
                                     then_join, back, join, end};
    Cfg::Program cfg;
    Cfg::Dominators dominators;
    Cfg::Tree tree;
    Ir::Program ir;
    if (!BuildPipeline(insts, cfg, dominators, tree, ir)) {
        return;
    }
    const Plan::Plan plan = BuildPlanCompat(ir);
    Spirv::ComputeInfo info;
    info.num_thread = {64, 1, 1};
    info.tgid_enable = {false, false, false};
    info.user_data_dwords = 2;
    info.lds_size = 0;
    std::vector<u32> words;
    Spirv::Error error;
    if (!GenerateSpirvCompat(ir, cfg, dominators, tree, plan, Spirv::Stage::Compute, words, &error,
                         nullptr, 64, &info)) {
        std::printf("FAIL: loop header selection: %s %s\n", error.reason.c_str(),
                    error.detail.c_str());
        ++failures;
        return;
    }
    Expect(Validate(words), "loop header selection: module validates");
    ExpectEq(CountOpcode(words, spv::Op::OpLoopMerge), 1,
             "loop header selection: one loop merge");
    Expect(CountOpcode(words, spv::Op::OpSelectionMerge) >= 1,
           "loop header selection: the split block declares its selection");
    // Under split compute the Loop node also wants a body label for this header. Both owners
    // must share one label: a second allocation leaves an OpName-only, undefined label and
    // spirv-val rejects the module (seen with Bloodborne's 16x1x1 compute program).
    Spirv::ComputeInfo split_info = info;
    split_info.num_thread = {16, 1, 1};
    const bool split_ok = GenerateSpirvCompat(ir, cfg, dominators, tree, plan,
                                          Spirv::Stage::Compute, words, &error, nullptr, 32,
                                          &split_info);
    Expect(split_ok && Validate(words), "split compute: loop header selection validates");
}

void TestComputePagedBuffer() {
    // BB_LAYER_MEMORY: a plan buffer slot the binder marks paged holds the 32-byte PagedRecord;
    // the module follows the BDA page table instead of addressing a bound V# range.
    GcnInst load = Make("BUFFER_LOAD_DWORD", Encoding::MUBUF, InstCategory::VectorMemory);
    load.control.mubuf.count = 1;
    load.control.mubuf.offset = 0;
    Src(load, 0, OperandField::VectorGPR, 0);
    Src(load, 1, OperandField::VectorGPR, 4);
    Src(load, 2, OperandField::ScalarGPR, 4);
    Src(load, 3, OperandField::ScalarGPR, 8);
    Dst(load, 0, OperandField::VectorGPR, 4);
    GcnInst store = Make("BUFFER_STORE_DWORD", Encoding::MUBUF, InstCategory::VectorMemory);
    store.control.mubuf.count = 1;
    store.control.mubuf.offset = 0;
    Src(store, 0, OperandField::VectorGPR, 0);
    Src(store, 1, OperandField::VectorGPR, 5);
    Src(store, 2, OperandField::ScalarGPR, 4);
    Src(store, 3, OperandField::ScalarGPR, 8);
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> insts{load, store, end};
    Cfg::Program cfg;
    Cfg::Dominators dominators;
    Cfg::Tree tree;
    Ir::Program ir;
    if (!BuildPipeline(insts, cfg, dominators, tree, ir)) {
        return;
    }
    const Plan::Plan plan = BuildPlanCompat(ir);
    u32 ordinal = 0;
    u32 paged_ordinal = ~0u;
    for (const auto& resource : plan.resources) {
        if (resource.kind != Plan::ResourceKind::Buffer &&
            resource.kind != Plan::ResourceKind::Gds) {
            continue;
        }
        if (resource.kind == Plan::ResourceKind::Buffer && paged_ordinal == ~0u) {
            paged_ordinal = ordinal;
        }
        ++ordinal;
    }
    Expect(paged_ordinal != ~0u, "paged buffer: the plan has a buffer slot");
    if (paged_ordinal == ~0u) {
        return;
    }
    Spirv::ComputeInfo info;
    info.num_thread = {64, 1, 1};
    info.tgid_enable = {false, false, false};
    info.user_data_dwords = 8;
    info.lds_size = 0;
    info.sparse_page_shift = 12;
    info.bda_pagetable_binding = Shader::AbiV2::BdaPageTableBinding;
    info.paged_buffer_mask = u64{1} << paged_ordinal;
    std::vector<u32> words;
    Spirv::Error error;
    if (!GenerateSpirvCompat(ir, cfg, dominators, tree, plan, Spirv::Stage::Compute, words, &error,
                         nullptr, 64, &info)) {
        std::printf("FAIL: paged buffer: %s %s\n", error.reason.c_str(), error.detail.c_str());
        ++failures;
        return;
    }
    Expect(Validate(words), "paged buffer: module validates");
    Expect(HasCapability(words, spv::Capability::PhysicalStorageBufferAddresses),
           "paged buffer: physical addressing for the page table");
    Expect(HasDescriptorBinding(words, 0, Shader::AbiV2::BdaPageTableBinding),
           "paged buffer: the page table is bound at its reserved binding");
    Expect(CountOpcode(words, spv::Op::OpConvertUToPtr) >= 2,
           "paged buffer: load and store convert a page table entry");
    Expect(CountOpcode(words, spv::Op::OpStore) >= 1, "paged buffer: the store is lowered");
}

void TestComputeStorageImageAtomic() {
    // A compute storage image with a concrete R32ui format: IMAGE_STORE writes uvec4 and
    // IMAGE_ATOMIC_ADD takes an OpImageTexelPointer on the same image variable.
    GcnInst mov = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(mov, 0, OperandField::LiteralConst, 1);
    Dst(mov, 0, OperandField::VectorGPR, 4);
    GcnInst store = MakeImage("IMAGE_STORE", MimgModifier::Level0);
    GcnInst atomic = MakeImage("IMAGE_ATOMIC_ADD", MimgModifier::Level0);
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> insts{mov, store, atomic, end};
    Cfg::Program cfg;
    Cfg::Dominators dominators;
    Cfg::Tree tree;
    Ir::Program ir;
    if (!BuildPipeline(insts, cfg, dominators, tree, ir)) {
        return;
    }
    const Plan::Plan plan = BuildPlanCompat(ir);
    u32 slot = Plan::NoSlot;
    for (const auto& resource : plan.resources) {
        if (resource.kind == Plan::ResourceKind::Image) {
            slot = resource.slot;
            break;
        }
    }
    Expect(slot != Plan::NoSlot, "storage atomic: the plan has an image slot");
    if (slot == Plan::NoSlot) {
        return;
    }
    Spirv::ComputeInfo info;
    info.num_thread = {64, 1, 1};
    info.tgid_enable = {false, false, false};
    info.user_data_dwords = 8;
    info.lds_size = 0;
    Spirv::ImageSpecialization spec{};
    spec.slot = slot;
    spec.sample = Spirv::ImageSampleClass::UInt;
    spec.format = Spirv::ImageFormatClass::R32Uint;
    info.images.push_back(spec);
    std::vector<u32> words;
    Spirv::Error error;
    if (!GenerateSpirvCompat(ir, cfg, dominators, tree, plan, Spirv::Stage::Compute, words, &error,
                         nullptr, 64, &info)) {
        std::printf("FAIL: storage atomic: %s %s\n", error.reason.c_str(), error.detail.c_str());
        ++failures;
        return;
    }
    Expect(Validate(words), "storage atomic: module validates");
    ExpectEq(CountOpcode(words, spv::Op::OpImageWrite), 1, "storage atomic: one image write");
    ExpectEq(CountOpcode(words, spv::Op::OpImageTexelPointer), 1,
             "storage atomic: one texel pointer");
    ExpectEq(CountOpcode(words, spv::Op::OpAtomicIAdd), 1, "storage atomic: one OpAtomicIAdd");
    const auto images = FindOps(words, spv::Op::OpTypeImage);
    Expect(!images.empty() && images[0].count >= 8 &&
               images[0].operands[7] == u32(spv::ImageFormat::R32ui),
           "storage atomic: the image declares R32ui");
}

void TestComputeImageExec() {
    // A partial EXEC with an image write must remain predicated when split compute turns
    // lane regions into selects. Inactive invocations may otherwise overwrite live texels.
    const auto end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    auto cmp = Make("V_CMP_LT_U32", Encoding::VOPC, InstCategory::VectorALU);
    Src(cmp, 0, OperandField::VectorGPR, 0);
    Src(cmp, 1, OperandField::LiteralConst, 33);
    auto save = Make("S_AND_SAVEEXEC_B64", Encoding::SOP1, InstCategory::ScalarALU);
    Src(save, 0, OperandField::VccLo, 0, ScalarType::Uint64);
    Dst(save, 0, OperandField::ScalarGPR, 40, ScalarType::Uint64);
    for (const u32 kind : {0u, 1u, 2u}) {
        const bool atomic = kind != 0;
        auto image = MakeImage(atomic ? "IMAGE_ATOMIC_ADD" : "IMAGE_STORE",
                               MimgModifier::Level0);
        image.control.mimg.glc = kind == 2; // returning and non-returning atomics
        for (const bool loop : {false, true}) {
            const std::vector<GcnInst> insts = loop
                ? std::vector<GcnInst>{cmp, save, image, Branch("S_CBRANCH_SCC0", -2), end}
                : std::vector<GcnInst>{cmp, save, Branch("S_CBRANCH_EXECZ", 1), image, end};
            Cfg::Program cfg;
            Cfg::Dominators dom;
            Cfg::Tree tree;
            Ir::Program ir;
            if (!BuildPipeline(insts, cfg, dom, tree, ir)) return;
            const auto plan = BuildPlanCompat(ir);
            u32 slot = Plan::NoSlot;
            for (const auto& resource : plan.resources) {
                if (resource.kind == Plan::ResourceKind::Image) slot = resource.slot;
            }
            Expect(slot != Plan::NoSlot, "image EXEC: image resource discovered");
            for (const auto& mem : ir.mem) {
                if (mem.kind == Ir::MemKind::ImageStore || mem.kind == Ir::MemKind::ImageAtomic)
                    Expect(mem.exec_arg != Ir::NoArg, "image EXEC: side effect carries EXEC");
            }
            for (const auto format : {Spirv::ImageFormatClass::R32Uint,
                                      Spirv::ImageFormatClass::R32Sint}) {
                Spirv::ComputeInfo info;
                info.num_thread = {64, 1, 1};
                info.images.push_back({.slot = slot,
                    .sample = format == Spirv::ImageFormatClass::R32Uint
                        ? Spirv::ImageSampleClass::UInt : Spirv::ImageSampleClass::SInt,
                    .format = format});
                for (const u32 width : {32u, 64u}) {
                    std::vector<u32> words;
                    Spirv::Error error;
                    const bool ok = GenerateSpirvCompat(ir, cfg, dom, tree, plan, Spirv::Stage::Compute,
                                                    words, &error, nullptr, width, &info);
                    if (!ok) std::printf("image EXEC: %s %s\n", error.reason.c_str(), error.detail.c_str());
                    Expect(ok && Validate(words), "image EXEC: partial-mask module validates");
                    if (!ok) continue;
                    // Follow the side effect's block back to its conditional predecessor. Its
                    // false edge must bypass the access and reach the same merge as its true edge.
                    std::vector<u32> pointers;
                    for (const auto& op : FindOps(words, spv::Op::OpImageTexelPointer))
                        pointers.push_back(op.operands[1]);
                    u32 label = 0;
                    u32 effect_block = 0;
                    for (size_t at = 5; at < words.size(); at += words[at] >> 16) {
                        const auto opcode = spv::Op(words[at] & 0xffff);
                        if (opcode == spv::Op::OpLabel) label = words[at + 1];
                        if (opcode == spv::Op::OpImageWrite ||
                            (opcode == spv::Op::OpAtomicIAdd &&
                             std::ranges::find(pointers, words[at + 3]) != pointers.end()))
                            effect_block = label;
                    }
                    bool guarded = false;
                    for (const auto& branch : FindOps(words, spv::Op::OpBranchConditional)) {
                        if (branch.operands[1] != effect_block) continue;
                        bool in_effect = false;
                        for (size_t at = 5; at < words.size(); at += words[at] >> 16) {
                            const auto opcode = spv::Op(words[at] & 0xffff);
                            if (opcode == spv::Op::OpLabel)
                                in_effect = words[at + 1] == effect_block;
                            if (in_effect && opcode == spv::Op::OpBranch &&
                                words[at + 1] == branch.operands[2]) guarded = true;
                        }
                    }
                    Expect(effect_block != 0 && guarded,
                           "image EXEC: inactive edge bypasses the image side effect");
                }
            }
        }
    }
}

void TestComputeSharedStoreExec() {
    // Reduction tails keep stale addresses in lanes outside EXEC. A store must have a
    // real conditional edge even when split compute flattens the surrounding lane region.
    const auto end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    auto cmp = Make("V_CMP_LT_U32", Encoding::VOPC, InstCategory::VectorALU);
    Src(cmp, 0, OperandField::VectorGPR, 0);
    Src(cmp, 1, OperandField::LiteralConst, 18);
    auto save = Make("S_AND_SAVEEXEC_B64", Encoding::SOP1, InstCategory::ScalarALU);
    Src(save, 0, OperandField::VccLo, 0, ScalarType::Uint64);
    Dst(save, 0, OperandField::ScalarGPR, 40, ScalarType::Uint64);
    for (const u32 kind : {0u, 1u, 2u}) {
        const bool dual = kind == 2;
        auto store = MakeDs(dual ? "DS_WRITE2_B32" : kind == 1 ? "DS_WRITE_B64" : "DS_WRITE_B32",
                            kind == 1 ? 8 : 4);
        store.control.ds.dual = dual;
        store.control.ds.offset1 = dual ? 1 : 0;
        Src(store, 0, OperandField::VectorGPR, 0);
        Src(store, 1, OperandField::VectorGPR, 2);
        if (dual) Src(store, 2, OperandField::VectorGPR, 3);
        for (const bool loop : {false, true}) {
            const std::vector<GcnInst> insts = loop
                ? std::vector<GcnInst>{cmp, save, store, Branch("S_CBRANCH_SCC0", -2), end}
                : std::vector<GcnInst>{cmp, save, Branch("S_CBRANCH_EXECZ", 1), store, end};
            Cfg::Program cfg;
            Cfg::Dominators dom;
            Cfg::Tree tree;
            Ir::Program ir;
            if (!BuildPipeline(insts, cfg, dom, tree, ir)) return;
            for (const auto& mem : ir.mem) {
                if (mem.kind == Ir::MemKind::SharedStore)
                    Expect(mem.exec_arg != Ir::NoArg, "LDS EXEC: store carries EXEC");
            }
            const auto plan = BuildPlanCompat(ir);
            for (const auto shape : {std::array<u32, 3>{64, 1, 1},
                                      std::array<u32, 3>{32, 18, 1}}) {
                Spirv::ComputeInfo info;
                info.num_thread = shape;
                info.lds_size = 4096;
                for (const u32 width : {32u, 64u}) {
                    std::vector<u32> words;
                    Spirv::Error error;
                    const bool ok = GenerateSpirvCompat(ir, cfg, dom, tree, plan, Spirv::Stage::Compute,
                                                    words, &error, nullptr, width, &info);
                    if (!ok) std::printf("LDS EXEC: %s %s\n", error.reason.c_str(), error.detail.c_str());
                    Expect(ok && Validate(words), "LDS EXEC: partial-mask module validates");
                    if (!ok) continue;
                    u32 lds = 0;
                    for (const auto& op : FindOps(words, spv::Op::OpName)) {
                        if (std::strcmp(reinterpret_cast<const char*>(op.operands + 1), "lds") == 0)
                            lds = op.operands[0];
                    }
                    std::vector<u32> pointers;
                    for (const auto& op : FindOps(words, spv::Op::OpAccessChain)) {
                        if (op.operands[2] == lds) pointers.push_back(op.operands[1]);
                    }
                    u32 label = 0;
                    u32 stores = 0;
                    for (size_t at = 5; at < words.size(); at += words[at] >> 16) {
                        const auto opcode = spv::Op(words[at] & 0xffff);
                        if (opcode == spv::Op::OpLabel) label = words[at + 1];
                        if (opcode != spv::Op::OpStore ||
                            std::ranges::find(pointers, words[at + 1]) == pointers.end()) continue;
                        ++stores;
                        bool guarded = false;
                        for (const auto& branch : FindOps(words, spv::Op::OpBranchConditional)) {
                            if (branch.operands[1] != label) continue;
                            for (size_t next = at; next < words.size(); next += words[next] >> 16) {
                                const auto next_op = spv::Op(words[next] & 0xffff);
                                if (next_op == spv::Op::OpLabel) break;
                                if (next_op == spv::Op::OpBranch && words[next + 1] == branch.operands[2])
                                    guarded = true;
                            }
                        }
                        Expect(guarded, "LDS EXEC: inactive edge bypasses every store word");
                    }
                    ExpectEq(stores, kind == 0 ? 1 : 2, "LDS EXEC: every store word is present");
                }
            }
        }
    }
}

void TestSharedExitMerge() {
    // Two selections both end at the virtual exit; the second gets the split merge. Its arms
    // are S_ENDPGM blocks, which have no successor and must still leave the construct through
    // the declared merge rather than jumping straight to the function exit.
    GcnInst cmp = Make("S_CMP_EQ_U32", Encoding::SOPC, InstCategory::ScalarALU);
    Src(cmp, 0, OperandField::ScalarGPR, 0);
    Src(cmp, 1, OperandField::ScalarGPR, 0);
    GcnInst outer = Branch("S_CBRANCH_SCC1", 1); // 1 -> 3, else 2
    const GcnInst end1 = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    GcnInst cmp2 = Make("S_CMP_EQ_U32", Encoding::SOPC, InstCategory::ScalarALU);
    Src(cmp2, 0, OperandField::ScalarGPR, 1);
    Src(cmp2, 1, OperandField::ScalarGPR, 1);
    GcnInst inner = Branch("S_CBRANCH_SCC1", 1); // 4 -> 6, else 5
    const GcnInst end2 = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const GcnInst end3 = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> insts{cmp, outer, end1, cmp2, inner, end2, end3};
    std::vector<u32> words;
    Spirv::Error error;
    if (Generate(insts, Spirv::Stage::Vertex, words, error)) {
        Expect(Validate(words), "shared exit merge with ENDPGM arms: module validates");
    }
}

void TestSharedLoopHeaderMerge() {
    // Two selections join at the header of their enclosing loop (both arms continue). The
    // second construct gets a split merge, but its arms are continue edges and are not
    // redirected through it; the loop header phi must not name an unreachable split parent.
    GcnInst init = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(init, 0, OperandField::LiteralConst, 0);
    Dst(init, 0, OperandField::VectorGPR, 0);
    GcnInst cmp = Make("S_CMP_EQ_U32", Encoding::SOPC, InstCategory::ScalarALU);
    Src(cmp, 0, OperandField::ScalarGPR, 0);
    Src(cmp, 1, OperandField::ScalarGPR, 0);
    GcnInst quit = Branch("S_CBRANCH_SCC0", 8); // 2 -> 11, else 3
    GcnInst cmp_a = Make("S_CMP_EQ_U32", Encoding::SOPC, InstCategory::ScalarALU);
    Src(cmp_a, 0, OperandField::ScalarGPR, 1);
    Src(cmp_a, 1, OperandField::ScalarGPR, 1);
    GcnInst branch_a = Branch("S_CBRANCH_SCC1", 1); // 4 -> 6, else 5
    GcnInst cont_a = Branch("S_BRANCH", -4);        // 5 -> 2
    GcnInst add = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(add, 0, OperandField::LiteralConst, 42);
    Dst(add, 0, OperandField::VectorGPR, 0);
    GcnInst cmp_b = Make("S_CMP_EQ_U32", Encoding::SOPC, InstCategory::ScalarALU);
    Src(cmp_b, 0, OperandField::ScalarGPR, 2);
    Src(cmp_b, 1, OperandField::ScalarGPR, 2);
    GcnInst branch_b = Branch("S_CBRANCH_SCC1", 1); // 8 -> 10, else 9
    GcnInst cont_b = Branch("S_BRANCH", -8);        // 9 -> 2
    GcnInst cont_b2 = Branch("S_BRANCH", -9);       // 10 -> 2
    GcnInst use = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(use, 0, OperandField::VectorGPR, 0);
    Dst(use, 0, OperandField::VectorGPR, 1);
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> insts{init, cmp,   quit,   cmp_a, branch_a, cont_a,
                                     add,  cmp_b, branch_b, cont_b, cont_b2, use,
                                     end};
    std::vector<u32> words;
    Spirv::Error error;
    if (Generate(insts, Spirv::Stage::Vertex, words, error)) {
        Expect(Validate(words), "shared loop-header merge: module validates");
    }
}

void TestBufferAtomics() {
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    {
        // GLC=1: the old value is written to the vdata VGPR; a later move uses it, so a missing
        // result would surface as a forward reference rather than a silently dead register.
        GcnInst add = Make("BUFFER_ATOMIC_ADD", Encoding::MUBUF, InstCategory::VectorMemory);
        add.control.mubuf.count = 1;
        add.control.mubuf.size = 4;
        add.control.mubuf.glc = 1;
        Src(add, 0, OperandField::VectorGPR, 0);  // vaddr
        Src(add, 1, OperandField::VectorGPR, 4);  // vdata -> old value
        Src(add, 2, OperandField::ScalarGPR, 4);  // V#
        Src(add, 3, OperandField::ScalarGPR, 8);  // soffset
        GcnInst use = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
        Src(use, 0, OperandField::VectorGPR, 4);
        Dst(use, 0, OperandField::VectorGPR, 5);
        const std::vector<GcnInst> insts{add, use, end};
        std::vector<u32> words;
        Spirv::Error error;
        if (Generate(insts, Spirv::Stage::Fragment, words, error)) {
            Expect(Validate(words), "buffer atomic add: module validates");
            ExpectEq(CountOpcode(words, spv::Op::OpAtomicIAdd), 1,
                     "buffer atomic add: one OpAtomicIAdd");
            const auto ops = FindOps(words, spv::Op::OpAtomicIAdd);
            Expect(!ops.empty() && ops[0].count >= 5 &&
                       ConstantWord(words, ops[0].operands[3]) == u32(spv::Scope::Device),
                   "buffer atomic add: device scope");
        }
    }
    {
        // GLC=0 has no result word; the atomic must still be emitted for its side effect.
        GcnInst umin = Make("BUFFER_ATOMIC_UMIN", Encoding::MUBUF, InstCategory::VectorMemory);
        umin.control.mubuf.count = 1;
        umin.control.mubuf.size = 4;
        umin.control.mubuf.glc = 0;
        Src(umin, 0, OperandField::VectorGPR, 0);
        Src(umin, 1, OperandField::VectorGPR, 4);
        Src(umin, 2, OperandField::ScalarGPR, 4);
        Src(umin, 3, OperandField::ScalarGPR, 8);
        const std::vector<GcnInst> insts{umin, end};
        std::vector<u32> words;
        Spirv::Error error;
        if (Generate(insts, Spirv::Stage::Vertex, words, error)) {
            Expect(Validate(words), "buffer atomic umin without glc: module validates");
            ExpectEq(CountOpcode(words, spv::Op::OpAtomicUMin), 1,
                     "buffer atomic umin: one OpAtomicUMin");
        }
    }
    {
        // CMPSWAP: VGPR[vdata] is the new value and VGPR[vdata+1] the comparator. Distinct
        // literals make the SPIR-V operand order observable.
        GcnInst value_mov = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
        Src(value_mov, 0, OperandField::LiteralConst, 7);
        Dst(value_mov, 0, OperandField::VectorGPR, 4);
        GcnInst cmp_mov = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
        Src(cmp_mov, 0, OperandField::LiteralConst, 9);
        Dst(cmp_mov, 0, OperandField::VectorGPR, 5);
        GcnInst cmpswap =
            Make("BUFFER_ATOMIC_CMPSWAP", Encoding::MUBUF, InstCategory::VectorMemory);
        cmpswap.control.mubuf.count = 1;
        cmpswap.control.mubuf.size = 4;
        cmpswap.control.mubuf.glc = 1;
        Src(cmpswap, 0, OperandField::VectorGPR, 0);
        Src(cmpswap, 1, OperandField::VectorGPR, 4);
        Src(cmpswap, 2, OperandField::ScalarGPR, 4);
        Src(cmpswap, 3, OperandField::ScalarGPR, 8);
        const std::vector<GcnInst> insts{value_mov, cmp_mov, cmpswap, end};
        std::vector<u32> words;
        Spirv::Error error;
        if (Generate(insts, Spirv::Stage::Fragment, words, error)) {
            Expect(Validate(words), "buffer atomic cmpswap: module validates");
            const auto ops = FindOps(words, spv::Op::OpAtomicCompareExchange);
            Expect(!ops.empty() && ops[0].count >= 7 &&
                       ConstantWord(words, ops[0].operands[6]) == 7 &&
                       ConstantWord(words, ops[0].operands[7]) == 9,
                   "buffer atomic cmpswap: (value, comparator) order");
        }
    }
    {
        // The _X2 form is a 64-bit atomic; without int64 atomics it must be refused.
        GcnInst add = Make("BUFFER_ATOMIC_ADD_X2", Encoding::MUBUF, InstCategory::VectorMemory);
        add.control.mubuf.count = 2;
        add.control.mubuf.size = 8;
        add.control.mubuf.glc = 1;
        Src(add, 0, OperandField::VectorGPR, 0);
        Src(add, 1, OperandField::VectorGPR, 4);
        Src(add, 2, OperandField::ScalarGPR, 4);
        Src(add, 3, OperandField::ScalarGPR, 8);
        const std::vector<GcnInst> insts{add, end};
        Cfg::Program cfg;
        Cfg::Dominators dominators;
        Cfg::Tree tree;
        Ir::Program ir;
        if (!BuildPipeline(insts, cfg, dominators, tree, ir)) {
            return;
        }
        const Plan::Plan plan = BuildPlanCompat(ir);
        std::vector<u32> words;
        Spirv::Error error;
        const bool ok = GenerateSpirvCompat(ir, cfg, dominators, tree, plan, Spirv::Stage::Fragment,
                                        words, &error);
        Expect(!ok && error.reason == "buffer_atomic",
               "buffer atomic x2 without int64 atomics is refused");
    }
}

void TestAtomicExecGuard() {
    // The v2 register writeback is masked by EXEC, so a payload moved under a narrowed mask is
    // an OpSelect of the value and the old (undefined) register. An atomic outside that mask
    // would add that garbage for the inactive lanes: the inFAMOUS append counter was corrupted
    // exactly this way. The atomic belongs in a branch on the lane's EXEC bit and its old value
    // merges back as zero for the lanes that did not run it.
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    GcnInst save = Make("S_AND_SAVEEXEC_B64", Encoding::SOP1, InstCategory::ScalarALU);
    Src(save, 0, OperandField::ScalarGPR, 2, ScalarType::Uint64);
    Dst(save, 0, OperandField::ScalarGPR, 0);
    GcnInst payload = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(payload, 0, OperandField::LiteralConst, 1);
    Dst(payload, 0, OperandField::VectorGPR, 4);
    GcnInst add = Make("BUFFER_ATOMIC_ADD", Encoding::MUBUF, InstCategory::VectorMemory);
    add.control.mubuf.count = 1;
    add.control.mubuf.size = 4;
    add.control.mubuf.glc = 1;
    Src(add, 0, OperandField::VectorGPR, 0);  // vaddr
    Src(add, 1, OperandField::VectorGPR, 4);  // vdata: the addend and the old value
    Src(add, 2, OperandField::ScalarGPR, 4);  // V#
    Src(add, 3, OperandField::ScalarGPR, 8);  // soffset
    GcnInst use = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(use, 0, OperandField::VectorGPR, 4);
    Dst(use, 0, OperandField::VectorGPR, 5);

    // The atomic's old value has to reach the register through an OpPhi: the active lane's
    // result from the guarded block and a defined zero for the lane that did not run it.
    const auto merged_with_zero = [](std::span<const u32> words, spv::Op opcode) {
        std::vector<u32> zeros;
        for (const SpvOp& constant : FindOps(words, spv::Op::OpConstant)) {
            if (constant.count >= 3 && constant.operands[2] == 0) {
                zeros.push_back(constant.operands[1]);
            }
        }
        for (const SpvOp& atomic : FindOps(words, opcode)) {
            const u32 result = atomic.operands[1];
            for (const SpvOp& phi : FindOps(words, spv::Op::OpPhi)) {
                bool has_result = false;
                bool has_zero = false;
                for (u32 i = 2; i + 1 < phi.count; i += 2) {
                    has_result |= phi.operands[i] == result;
                    has_zero |= std::find(zeros.begin(), zeros.end(), phi.operands[i]) !=
                                zeros.end();
                }
                if (has_result && has_zero) {
                    return true;
                }
            }
        }
        return false;
    };

    {
        const std::vector<GcnInst> insts{save, payload, add, use, end};
        std::vector<u32> words;
        Spirv::Error error;
        if (Generate(insts, Spirv::Stage::Fragment, words, error)) {
            Expect(Validate(words), "atomic under EXEC: module validates");
            // The guard on the lane's EXEC bit; with BB_V2_LANE_REGIONS (default) the moves around
            // it run in a lane region of their own, a second branch.
            Expect(CountOpcode(words, spv::Op::OpBranchConditional) >= 1,
                   "atomic under EXEC: a guarded branch");
            ExpectEq(CountOpcode(words, spv::Op::OpAtomicIAdd), 1,
                     "atomic under EXEC: one OpAtomicIAdd");
            Expect(merged_with_zero(words, spv::Op::OpAtomicIAdd),
                   "atomic under EXEC: the old value merges with zero");
        }
    }
    {
        // LDS atomics share the hole: an inactive lane still executes the Workgroup atomic with
        // its old payload unless the emitter masks it.
        GcnInst lds_payload = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
        Src(lds_payload, 0, OperandField::LiteralConst, 1);
        Dst(lds_payload, 0, OperandField::VectorGPR, 1);
        GcnInst shared = MakeDs("DS_ADD_RTN_U32", 4);
        Src(shared, 0, OperandField::VectorGPR, 0);
        Src(shared, 1, OperandField::VectorGPR, 1);
        Dst(shared, 0, OperandField::VectorGPR, 4);
        GcnInst lds_use = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
        Src(lds_use, 0, OperandField::VectorGPR, 4);
        Dst(lds_use, 0, OperandField::VectorGPR, 5);
        Spirv::ComputeInfo compute;
        compute.num_thread = {8, 8, 1};
        compute.tgid_enable = {false, false, false};
        compute.user_data_dwords = 0;
        compute.lds_size = 1024;
        const std::vector<GcnInst> insts{save, lds_payload, shared, lds_use, end};
        std::vector<u32> words;
        Spirv::Error error;
        if (Generate(insts, Spirv::Stage::Compute, words, error, nullptr, nullptr, 64,
                     &compute)) {
            Expect(Validate(words), "shared atomic under EXEC: module validates");
            Expect(CountOpcode(words, spv::Op::OpBranchConditional) >= 1,
                   "shared atomic under EXEC: a guarded branch");
            Expect(merged_with_zero(words, spv::Op::OpAtomicIAdd),
                   "shared atomic under EXEC: the old value merges with zero");
        }
    }
    {
        // Straight-line code never narrows EXEC (the analysis leaves the block uniform), so no
        // mask is emitted and the guard would only cost a branch.
        const std::vector<GcnInst> insts{payload, add, use, end};
        std::vector<u32> words;
        Spirv::Error error;
        if (Generate(insts, Spirv::Stage::Fragment, words, error)) {
            Expect(Validate(words), "atomic under full EXEC: module validates");
            ExpectEq(CountOpcode(words, spv::Op::OpBranchConditional), 0,
                     "atomic under full EXEC: no guard");
            ExpectEq(CountOpcode(words, spv::Op::OpPhi), 0,
                     "atomic under full EXEC: no phi");
        }
    }
}

/// Whether any lane region of the IR contains `op`. Regions are the IR range between
/// LaneRegionBegin and LaneRegionEnd of one block.
bool LaneRegionContains(const Ir::Program& ir, Ir::Op op) {
    for (const Ir::Block& block : ir.blocks) {
        bool open = false;
        for (const Ir::Inst& inst : block.insts) {
            if (inst.op == Ir::Op::LaneRegionBegin) {
                open = true;
            } else if (inst.op == Ir::Op::LaneRegionEnd) {
                open = false;
            } else if (open && inst.op == op) {
                return true;
            }
        }
    }
    return false;
}

u32 CountLaneRegions(const Ir::Program& ir) {
    u32 count = 0;
    for (const Ir::Block& block : ir.blocks) {
        count += u32(std::ranges::count_if(
            block.insts, [](const Ir::Inst& inst) { return inst.op == Ir::Op::LaneRegionBegin; }));
    }
    return count;
}

/// Whether `cfg_block` is a back edge's target (its own dominator of a predecessor), the same
/// test the IR emitter uses to keep a lane region out of a loop header.
bool IsLoopHeaderBlock(const Cfg::Program& cfg, const Cfg::Dominators& dominators, u32 block) {
    if (block >= cfg.blocks.size()) {
        return false;
    }
    for (const u32 pred : cfg.blocks[block].pred) {
        if (pred < dominators.reachable.size() && dominators.reachable[pred] != 0 &&
            dominators.Dominates(block, pred)) {
            return true;
        }
    }
    return false;
}

void TestLaneRegionImplicitCarry() {
    // V2 (the VOP2 encoding) writes the carry of V_SUB_I32 into VCC without a destination slot:
    // the decoder keeps it in dst[1] but dst_count stays 1, and the translator reproduces the
    // carry with a subgroup ballot. A ballot inside the region's per-lane branch runs in
    // non-uniform control flow (undefined in Vulkan), so the carry stays out of the region.
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    GcnInst save = Make("S_AND_SAVEEXEC_B64", Encoding::SOP1, InstCategory::ScalarALU);
    Src(save, 0, OperandField::ScalarGPR, 2, ScalarType::Uint64);
    Dst(save, 0, OperandField::ScalarGPR, 0);
    GcnInst move = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(move, 0, OperandField::LiteralConst, 1);
    Dst(move, 0, OperandField::VectorGPR, 0);
    GcnInst sub = Make("V_SUB_I32", Encoding::VOP2, InstCategory::VectorALU);
    Src(sub, 0, OperandField::VectorGPR, 0);
    Src(sub, 1, OperandField::VectorGPR, 1);
    Dst(sub, 0, OperandField::VectorGPR, 2);
    // The implicit carry: dst[1] is a VCC destination the encoding does not name.
    sub.dst[1].field = OperandField::VccLo;
    sub.dst[1].type = ScalarType::Uint64;
    sub.dst[1].code = u32(OperandField::VccLo);
    GcnInst use = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(use, 0, OperandField::VectorGPR, 2);
    Dst(use, 0, OperandField::VectorGPR, 3);
    const std::vector<GcnInst> insts{save, move, sub, use, end};

    Cfg::Program cfg;
    Cfg::Dominators dominators;
    Cfg::Tree tree;
    Ir::Program ir;
    if (!BuildPipeline(insts, cfg, dominators, tree, ir)) {
        return;
    }
    Expect(!LaneRegionContains(ir, Ir::Op::Ballot),
           "implicit VCC carry: its ballot stays outside the lane region");
    Expect(!LaneRegionContains(ir, Ir::Op::ReadLane),
           "implicit VCC carry: no cross-lane read in a region");
    if (Game::V2DeferLaneSelect() && Game::V2LaneRegions()) {
        Expect(CountLaneRegions(ir) != 0, "implicit VCC carry: the moves still form regions");
    }

    std::vector<u32> words;
    Spirv::Error error;
    if (!Generate(insts, Spirv::Stage::Vertex, words, error)) {
        return;
    }
    Expect(Validate(words), "implicit VCC carry: module validates");
}

void TestLaneRegionLoopHeader() {
    // The loop header keeps OpLoopMerge; a region started there would move the header's
    // terminator into the region's merge block and leave the back edge without a loop header
    // (spirv-val: "back-edges can only be formed between a block and a loop header"). The
    // header's stretch keeps the deferred selects instead.
    GcnInst save = Make("S_AND_SAVEEXEC_B64", Encoding::SOP1, InstCategory::ScalarALU);
    Src(save, 0, OperandField::ScalarGPR, 2, ScalarType::Uint64);
    Dst(save, 0, OperandField::ScalarGPR, 0);
    GcnInst header = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(header, 0, OperandField::LiteralConst, 1);
    Dst(header, 0, OperandField::VectorGPR, 0);
    GcnInst branch = Branch("S_CBRANCH_SCC1", 1); // 8 -> 16, else 12
    GcnInst back = Branch("S_BRANCH", -3);        // 12 -> 4 (the header)
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> insts{save, header, branch, back, end};

    Cfg::Program cfg;
    Cfg::Dominators dominators;
    Cfg::Tree tree;
    Ir::Program ir;
    if (!BuildPipeline(insts, cfg, dominators, tree, ir)) {
        return;
    }
    u32 header_block = Ir::NoBlock;
    for (u32 b = 0; b < cfg.blocks.size(); ++b) {
        if (IsLoopHeaderBlock(cfg, dominators, b)) {
            header_block = b;
            break;
        }
    }
    Expect(header_block != Ir::NoBlock, "loop header region: the test program has a loop");
    const u32 ir_header = header_block < ir.block_of_cfg.size() ? ir.block_of_cfg[header_block]
                                                                : Ir::NoBlock;
    if (ir_header != Ir::NoBlock) {
        ExpectEq(std::ranges::count_if(ir.blocks[ir_header].insts,
                                       [](const Ir::Inst& inst) {
                                           return inst.op == Ir::Op::LaneRegionBegin;
                                       }),
                 0, "loop header region: no region starts in the loop header");
    }

    std::vector<u32> words;
    Spirv::Error error;
    if (!Generate(insts, Spirv::Stage::Vertex, words, error)) {
        return;
    }
    Expect(Validate(words), "loop header region: module validates");
}

void TestSharedAtomics() {
    // DS atomics are LDS-only: Workgroup scope, the workgroup array from LDS_SIZE. The _RTN
    // form returns the old value (and a later move uses it), the plain form has none.
    GcnInst add = MakeDs("DS_ADD_RTN_U32", 4);
    Src(add, 0, OperandField::VectorGPR, 0);
    Src(add, 1, OperandField::VectorGPR, 1);
    Dst(add, 0, OperandField::VectorGPR, 4);
    GcnInst use = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(use, 0, OperandField::VectorGPR, 4);
    Dst(use, 0, OperandField::VectorGPR, 6);
    GcnInst min = MakeDs("DS_MIN_I32", 4);
    Src(min, 0, OperandField::VectorGPR, 2);
    Src(min, 1, OperandField::VectorGPR, 3);
    Dst(min, 0, OperandField::VectorGPR, 5);
    GcnInst plain = MakeDs("DS_AND_B32", 4);
    Src(plain, 0, OperandField::VectorGPR, 2);
    Src(plain, 1, OperandField::VectorGPR, 3);
    // CMPST keeps the comparator in src[1] and the new value in src[2]; distinct literals make
    // the SPIR-V operand order observable.
    GcnInst cmp_mov = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(cmp_mov, 0, OperandField::LiteralConst, 9);
    Dst(cmp_mov, 0, OperandField::VectorGPR, 2);
    GcnInst value_mov = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(value_mov, 0, OperandField::LiteralConst, 7);
    Dst(value_mov, 0, OperandField::VectorGPR, 3);
    GcnInst cmpst_inst = MakeDs("DS_CMPST_RTN_B32", 4);
    Src(cmpst_inst, 0, OperandField::VectorGPR, 0);
    Src(cmpst_inst, 1, OperandField::VectorGPR, 2);
    Src(cmpst_inst, 2, OperandField::VectorGPR, 3);
    Dst(cmpst_inst, 0, OperandField::VectorGPR, 5);
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> insts{add, use, min, plain, cmp_mov, value_mov, cmpst_inst, end};

    Cfg::Program cfg;
    Cfg::Dominators dominators;
    Cfg::Tree tree;
    Ir::Program ir;
    if (!BuildPipeline(insts, cfg, dominators, tree, ir)) {
        return;
    }
    const Plan::Plan plan = BuildPlanCompat(ir);
    Spirv::ComputeInfo info;
    info.num_thread = {8, 8, 1};
    info.tgid_enable = {false, false, false};
    info.user_data_dwords = 0;
    info.lds_size = 1024;
    std::vector<u32> words;
    Spirv::Error error;
    if (!GenerateSpirvCompat(ir, cfg, dominators, tree, plan, Spirv::Stage::Compute, words, &error,
                         nullptr, 64, &info)) {
        std::printf("FAIL: shared atomics: %s %s\n", error.reason.c_str(), error.detail.c_str());
        ++failures;
        return;
    }
    Expect(Validate(words), "shared atomics: module validates");
    ExpectEq(CountOpcode(words, spv::Op::OpAtomicIAdd), 1, "shared atomics: one OpAtomicIAdd");
    ExpectEq(CountOpcode(words, spv::Op::OpAtomicSMin), 1, "shared atomics: one OpAtomicSMin");
    ExpectEq(CountOpcode(words, spv::Op::OpAtomicAnd), 1, "shared atomics: one OpAtomicAnd");
    for (const auto& [opcode, name] : std::array<std::pair<spv::Op, const char*>, 3>{
             std::pair{spv::Op::OpAtomicIAdd, "add"}, std::pair{spv::Op::OpAtomicSMin, "min"},
             std::pair{spv::Op::OpAtomicAnd, "and"}}) {
        const auto ops = FindOps(words, opcode);
        Expect(!ops.empty() && ops[0].count >= 5 &&
                   ConstantWord(words, ops[0].operands[3]) == u32(spv::Scope::Workgroup),
               std::string("shared atomics: ") + name + " has workgroup scope");
    }
    // LDS atomics outside compute have no workgroup to address.
    const auto graphics = [&](Spirv::Stage stage, Spirv::Error& e) {
        std::vector<u32> out;
        return GenerateSpirvCompat(ir, cfg, dominators, tree, plan, stage, out, &e);
    };
    Spirv::Error graphics_error;
    Expect(!graphics(Spirv::Stage::Vertex, graphics_error) &&
               graphics_error.reason == "shared_atomic",
           "shared atomics: graphics stage is refused");
    const auto cmpst_ops = FindOps(words, spv::Op::OpAtomicCompareExchange);
    ExpectEq(CountOpcode(words, spv::Op::OpAtomicCompareExchange), 1,
             "shared atomics: one OpAtomicCompareExchange");
    Expect(!cmpst_ops.empty() && cmpst_ops[0].count >= 7 &&
               ConstantWord(words, cmpst_ops[0].operands[6]) == 7 &&
               ConstantWord(words, cmpst_ops[0].operands[7]) == 9,
           "shared atomics: CMPST passes (value, comparator)");
}

void TestDataShareCounter() {
    // The GCN idiom from the corpus: set M0 from user data (here a literal), then DS_APPEND,
    // then V_MBCNT_HI/LO over EXEC to turn the wave-wide counter into a per-lane index. The
    // append/consume must add the active-lane count once per wave, not once per invocation.
    GcnInst m0 = Make("S_MOV_B32", Encoding::SOP1, InstCategory::ScalarALU);
    Src(m0, 0, OperandField::LiteralConst, 0x00010000u);
    Dst(m0, 0, OperandField::M0, 0);

    GcnInst append = MakeDs("DS_APPEND", 4, 0x04);
    Dst(append, 0, OperandField::VectorGPR, 0);

    GcnInst mbcnt_hi = Make("V_MBCNT_HI_U32_B32", Encoding::VOP2, InstCategory::VectorALU);
    Src(mbcnt_hi, 0, OperandField::ExecHi, 0);
    Src(mbcnt_hi, 1, OperandField::VectorGPR, 0);
    Dst(mbcnt_hi, 0, OperandField::VectorGPR, 2);
    GcnInst mbcnt_lo = Make("V_MBCNT_LO_U32_B32", Encoding::VOP2, InstCategory::VectorALU);
    Src(mbcnt_lo, 0, OperandField::ExecLo, 0);
    Src(mbcnt_lo, 1, OperandField::VectorGPR, 2);
    Dst(mbcnt_lo, 0, OperandField::VectorGPR, 3);

    GcnInst consume = MakeDs("DS_CONSUME", 4, 0x08);
    Dst(consume, 0, OperandField::VectorGPR, 1);
    GcnInst use = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(use, 0, OperandField::VectorGPR, 1);
    Dst(use, 0, OperandField::VectorGPR, 4);
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> insts{m0, append, mbcnt_hi, mbcnt_lo, consume, use, end};

    Cfg::Program cfg;
    Cfg::Dominators dominators;
    Cfg::Tree tree;
    Ir::Program ir;
    if (!BuildPipeline(insts, cfg, dominators, tree, ir)) {
        return;
    }
    const Plan::Plan plan = BuildPlanCompat(ir);
    u32 gds_slot = Plan::NoSlot;
    u32 gds_usage = 0;
    for (u32 slot = 0; slot < plan.resources.size(); ++slot) {
        if (plan.resources[slot].kind == Plan::ResourceKind::Gds) {
            gds_slot = slot;
            gds_usage = plan.resources[slot].usage;
        }
    }
    Expect(gds_slot != Plan::NoSlot, "GDS counter: plan has a GDS slot");
    Expect((gds_usage & (Plan::UsageAtomic | Plan::UsageRead | Plan::UsageWrite)) ==
               (Plan::UsageAtomic | Plan::UsageRead | Plan::UsageWrite),
           "GDS counter: slot is atomic read and write");
    ExpectEq(plan.gds_uses, 2, "GDS counter: both instructions use the GDS slot");

    Spirv::ComputeInfo info;
    info.num_thread = {64, 1, 1};
    info.tgid_enable = {false, false, false};
    info.user_data_dwords = 0;
    info.lds_size = 0;
    std::vector<u32> words;
    Spirv::Error error;
    if (!GenerateSpirvCompat(ir, cfg, dominators, tree, plan, Spirv::Stage::Compute, words, &error,
                         nullptr, 64, &info)) {
        std::printf("FAIL: GDS counter: %s %s\n", error.reason.c_str(), error.detail.c_str());
        ++failures;
        return;
    }
    Expect(Validate(words), "GDS counter: module validates");
    ExpectEq(CountOpcode(words, spv::Op::OpAtomicIAdd), 1, "GDS counter: one OpAtomicIAdd");
    ExpectEq(CountOpcode(words, spv::Op::OpAtomicISub), 1, "GDS counter: one OpAtomicISub");
    // One ballot per GDS instruction, plus the entry EXEC: a compute wave starts with the lanes
    // it was launched with (ballot(true) in the entry block), not with all 64.
    ExpectEq(CountOpcode(words, spv::Op::OpGroupNonUniformBallot), 3,
             "GDS counter: one ballot per instruction and the entry EXEC");
    ExpectEq(CountOpcode(words, spv::Op::OpGroupNonUniformBallotBitCount), 2,
             "GDS counter: one bit count per instruction");
    ExpectEq(CountOpcode(words, spv::Op::OpGroupNonUniformShuffle), 2,
             "GDS counter: old value is shuffled from lane 0 per instruction");
    const auto shuffles = FindOps(words, spv::Op::OpGroupNonUniformShuffle);
    Expect(!shuffles.empty() && shuffles[0].count >= 5 &&
               ConstantWord(words, shuffles[0].operands[4]) == 0,
           "GDS counter: shuffle index is lane 0, defined for an empty ballot");
    const auto adds = FindOps(words, spv::Op::OpAtomicIAdd);
    Expect(!adds.empty() && adds[0].count >= 5 &&
               ConstantWord(words, adds[0].operands[3]) == u32(spv::Scope::Device),
           "GDS counter: device scope");

    // The GDS slot is a storage buffer of its own, at its plan slot; the binder uses the same
    // resource kind to attach the GDS buffer.
    bool bound = false;
    for (const SpvOp& var : FindOps(words, spv::Op::OpVariable)) {
        if (var.count < 3 || var.operands[2] != u32(spv::StorageClass::StorageBuffer)) {
            continue;
        }
        for (const SpvOp& deco : FindOps(words, spv::Op::OpDecorate)) {
            if (deco.count >= 3 && deco.operands[0] == var.operands[1] &&
                deco.operands[1] == u32(spv::Decoration::Binding) &&
                deco.operands[2] == gds_slot) {
                bound = true;
            }
        }
    }
    Expect(bound, "GDS counter: counter buffer is bound at its plan slot");

    // Graphics uses a logical wave32: count and MBCNT agree within the physical subgroup.
    const bool wave32 = GenerateSpirvCompat(ir, cfg, dominators, tree, plan, Spirv::Stage::Vertex,
                                        words, &error, nullptr, 32, &info);
    Expect(wave32 && Validate(words), "GDS counter: graphics wave32 module validates");

    info.num_thread = {64, 1, 1};
    Expect(GenerateSpirvCompat(ir, cfg, dominators, tree, plan, Spirv::Stage::Compute,
                           words, &error, nullptr, 32, &info) && Validate(words),
           "GDS counter: split wave64 append/consume validates");

    Expect(!GenerateSpirvCompat(ir, cfg, dominators, tree, plan, Spirv::Stage::Fragment,
                            words, &error, nullptr, 32) && error.reason == "wave32_fragment_gds",
           "GDS counter: fragment helper election is refused in wave32");

    // The ordered form has stronger ordering than the relaxed counter update; it must stay a
    // refusal even though the plain append/consume now lower.
    GcnInst ordered = MakeDs("DS_ORDERED_COUNT", 4, 0x04);
    Dst(ordered, 0, OperandField::VectorGPR, 0);
    const std::vector<GcnInst> ordered_insts{m0, ordered, end};
    Cfg::Program ordered_cfg;
    Cfg::Dominators ordered_dominators;
    Cfg::Tree ordered_tree;
    Ir::Program ordered_ir;
    if (!BuildPipeline(ordered_insts, ordered_cfg, ordered_dominators, ordered_tree,
                       ordered_ir)) {
        return;
    }
    const Plan::Plan ordered_plan = BuildPlanCompat(ordered_ir);
    const bool ordered_ok =
        GenerateSpirvCompat(ordered_ir, ordered_cfg, ordered_dominators, ordered_tree, ordered_plan,
                        Spirv::Stage::Compute, words, &error, nullptr, 64, &info);
    Expect(!ordered_ok && error.reason == "gds_counter",
           "GDS counter: DS_ORDERED_COUNT is refused");
}

void TestFpClass() {
    GcnInst mov = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(mov, 0, OperandField::LiteralConst, 0x7fc00000u, ScalarType::Float32);
    Dst(mov, 0, OperandField::VectorGPR, 0, ScalarType::Float32);
    GcnInst cmp = Make("V_CMP_CLASS_F32", Encoding::VOPC, InstCategory::VectorALU);
    Src(cmp, 0, OperandField::VectorGPR, 0, ScalarType::Float32);
    Src(cmp, 1, OperandField::LiteralConst, 0x3);
    Dst(cmp, 1, OperandField::VccLo, u32(OperandField::VccLo), ScalarType::Uint64);
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> insts{mov, cmp, end};
    std::vector<u32> words;
    Spirv::Error error;
    if (Generate(insts, Spirv::Stage::Fragment, words, error)) {
        Expect(Validate(words), "V_CMP_CLASS_F32: module validates");
    }
}

} // namespace

void TestGeometryStage() {
    // The geometry stage reads its input vertices from the ES ring (the scalar offset selects the
    // component bucket, the offset VGPR the vertex), writes the GS-VS ring the copy shader maps to
    // outputs, and emits/cuts with S_SENDMSG. ring_access_elimination.cpp's GeometryStage makes
    // the same split, so the mapping below is the old frontend's.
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
        Src(store, 1, OperandField::VectorGPR, 2);
        Src(store, 2, OperandField::ScalarGPR, 8);
        Src(store, 3, OperandField::ScalarGPR, 0);
        return store;
    };
    const auto vertex = [](u32 vgpr, u32 index) {
        GcnInst mov = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
        Src(mov, 0, OperandField::LiteralConst, index << 2);
        Dst(mov, 0, OperandField::VectorGPR, vgpr);
        return mov;
    };
    // s0 = 4 << 8 = 1024: bucket 4, i.e. parameter 0; s1 = 1 << 8: bucket 1, i.e. position.y.
    // Inline positive integers are encoded as 128 + value.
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
    emit.control.sopp.simm = 2 | (2 << 4); // message GS, operation Emit
    GcnInst cut = Make("S_SENDMSG", Encoding::SOPP, InstCategory::FlowControl);
    cut.control.sopp.simm = 2 | (1 << 4); // message GS, operation Cut
    GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> insts{param_bucket, position_bucket, vertex(1, 2), vertex(3, 1),
                                     ring_load(1, 2, 0),  ring_load(3, 4, 1), ring_store(0),
                                     ring_store(12),      emit,                cut,
                                     end};

    const Spirv::GeometryOutput outputs[] = {
        {0, 0, 0, true},    // ring offset 0 = the first output vertex's position.x
        {192, 0, 1, false}, // ring offset 192 = parameter 0, component 1
    };
    Spirv::GeometryInfo info;
    info.input_vertices = 3;
    info.output_vertices = 3;
    info.ring_vertices = 3;
    info.dwords_per_vertex = 16;
    info.outputs = outputs;

    std::vector<u32> words;
    Spirv::Error error;
    if (!Generate(insts, Spirv::Stage::Geometry, words, error, nullptr, nullptr, 64, nullptr,
                  &info)) {
        return;
    }
    Expect(Validate(words), "geometry: module validates");
    ExpectEq(CountOpcode(words, spv::Op::OpEmitVertex), 1, "geometry: one EmitVertex");
    ExpectEq(CountOpcode(words, spv::Op::OpEndPrimitive), 1, "geometry: one EndPrimitive");
    u32 inputs = 0;
    u32 geometry_capability = 0;
    for (size_t at = 5; at < words.size();) {
        const u32 length = words[at] >> 16;
        if (length == 0 || at + length > words.size()) {
            break;
        }
        const u32 opcode = words[at] & 0xffffu;
        if (opcode == u32(spv::Op::OpVariable) && length >= 4 &&
            words[at + 3] == u32(spv::StorageClass::Input)) {
            ++inputs;
        }
        if (opcode == u32(spv::Op::OpCapability) && length >= 2 &&
            words[at + 1] == u32(spv::Capability::Geometry)) {
            ++geometry_capability;
        }
        at += length;
    }
    ExpectEq(inputs, 2, "geometry: gl_in and one parameter input");
    ExpectEq(geometry_capability, 1, "geometry: Geometry capability declared");

    // Without the draw state there is no topology, output count or ring map: refuse instead of
    // guessing where the store lands.
    std::vector<u32> refused_words;
    Spirv::Error refused_error;
    const bool gave_module = Generate(insts, Spirv::Stage::Geometry, refused_words, refused_error,
                                      nullptr, nullptr, 64, nullptr, nullptr, true);
    Expect(!gave_module, "geometry: refused without GeometryInfo");
    Expect(refused_error.reason == "geometry_state", "geometry: reason geometry_state");
}

void TestDomainStage() {
    // The domain program's V0/V1 are the tessellation coordinates; V2 is the patch id (0) and
    // V3 the primitive id. One LDS read uses an address that folds into the per-patch region
    // (patch_const_base + 16), the other a control-point address built from the coordinate,
    // which stays dynamic. EXP writes a parameter location (the vertex-class output block).
    GcnInst mov = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(mov, 0, OperandField::LiteralConst, 528); // 512 (patch_const_base) + 16 (attribute 1)
    Dst(mov, 0, OperandField::VectorGPR, 0);
    GcnInst patch_read = MakeDs("DS_READ_B32", 4);
    Src(patch_read, 0, OperandField::VectorGPR, 0);
    Dst(patch_read, 0, OperandField::VectorGPR, 4);
    GcnInst point_read = MakeDs("DS_READ_B32", 4, 0x10);
    Src(point_read, 0, OperandField::VectorGPR, 1);
    Dst(point_read, 0, OperandField::VectorGPR, 5);
    GcnInst primitive = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(primitive, 0, OperandField::VectorGPR, 3); // V3 = gl_PrimitiveID
    Dst(primitive, 0, OperandField::VectorGPR, 6);
    GcnInst exp = MakeExp(32, 0x1);
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> insts{mov, patch_read, point_read, primitive, exp, end};

    Spirv::TessellationInfo tess;
    tess.constants.ls_stride = 128;
    tess.constants.hs_cp_stride = 128;
    tess.constants.num_patches = 1;
    tess.constants.hs_output_base = 0;
    tess.constants.patch_const_size = 480;
    tess.constants.patch_const_base = 512;
    tess.constants.patch_output_size = 512;
    tess.input_control_points = 4;
    tess.output_control_points = 4;

    std::vector<u32> words;
    Spirv::Error error;
    if (!Generate(insts, Spirv::Stage::Domain, words, error, nullptr, nullptr, 64, nullptr,
                  nullptr, false, &tess)) {
        return;
    }
    Expect(Validate(words), "domain: module validates");
    Expect(HasBuiltIn(words, spv::BuiltIn::TessCoord), "domain: gl_TessCoord input");
    Expect(HasBuiltIn(words, spv::BuiltIn::PrimitiveId), "domain: gl_PrimitiveID input");
    u32 model = 0xFFFFFFFFu;
    for (const SpvOp& op : FindOps(words, spv::Op::OpEntryPoint)) {
        model = op.operands[0];
    }
    ExpectEq(model, u32(spv::ExecutionModel::TessellationEvaluation),
             "domain: execution model");
    // The per-patch attribute is a Patch-decorated variable; the patch interface is arraysed at
    // location 0 (one location per 16-byte attribute).
    bool patch = false;
    for (const SpvOp& deco : FindOps(words, spv::Op::OpDecorate)) {
        if (deco.operands[1] == u32(spv::Decoration::Patch)) {
            patch = true;
        }
    }
    Expect(patch, "domain: per-patch variable decorated Patch");

    // Without the constants there is no way to tell a control point from a per-patch
    // attribute, and guessing the strides would silently move every read.
    std::vector<u32> refused_words;
    Spirv::Error refused_error;
    const bool gave_module = Generate(insts, Spirv::Stage::Domain, refused_words, refused_error,
                                      nullptr, nullptr, 64, nullptr, nullptr, true);
    Expect(!gave_module, "domain: refused without TessellationInfo");
    Expect(refused_error.reason == "tess_state", "domain: refusal reason tess_state");
}

void TestStageInfoCompleteness() {
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const auto decorations = [](const std::vector<u32>& words, spv::Decoration decoration,
                                std::vector<u32>* literals) {
        u32 count = 0;
        for (const SpvOp& op : FindOps(words, spv::Op::OpDecorate)) {
            if (op.count >= 2 && op.operands[1] == u32(decoration)) {
                ++count;
                if (literals != nullptr && op.count >= 3) {
                    literals->push_back(op.operands[2]);
                }
            }
        }
        return count;
    };

    // Dual-source blending is output 0's two indices, not two locations.
    {
        const std::vector<GcnInst> insts{MakeExp(0, 0xF), MakeExp(1, 0xF), end};
        Spirv::FragmentStageInfo fragment{};
        fragment.dual_source_blending = true;
        std::vector<u32> words;
        Spirv::Error error;
        if (Generate(insts, Spirv::Stage::Fragment, words, error, nullptr, nullptr, 64, nullptr,
                     nullptr, false, nullptr, nullptr, &fragment)) {
            Expect(Validate(words), "dual source: module validates");
            std::vector<u32> indices;
            ExpectEq(decorations(words, spv::Decoration::Index, &indices), 2u,
                     "dual source: both sources carry Index");
            Expect(std::find(indices.begin(), indices.end(), 0u) != indices.end() &&
                       std::find(indices.begin(), indices.end(), 1u) != indices.end(),
                   "dual source: Index 0 and Index 1");
            ExpectEq(decorations(words, spv::Decoration::Location, nullptr), 2u,
                     "dual source: both sources share Location 0");
        } else {
            Expect(false, "dual source: the module was generated");
        }
        std::vector<u32> plain;
        if (Generate(insts, Spirv::Stage::Fragment, plain, error)) {
            ExpectEq(decorations(plain, spv::Decoration::Index, nullptr), 0u,
                     "no dual source: locations only");
        }
    }

    // The user clip planes are gl_ClipDistance the epilogue writes from the position before the
    // depth/window transforms; a program that exports its own distances keeps them.
    {
        const std::vector<GcnInst> insts{MakeExp(12, 0xF), end};
        Spirv::VertexStageInfo vertex{};
        std::vector<u32> base;
        Spirv::Error error;
        if (!Generate(insts, Spirv::Stage::Vertex, base, error, nullptr, nullptr, 64, nullptr,
                      nullptr, false, nullptr, &vertex)) {
            Expect(false, "user clip planes: the plane-less module was generated");
            return;
        }
        std::vector<u32> builtins;
        decorations(base, spv::Decoration::BuiltIn, &builtins);
        Expect(std::find(builtins.begin(), builtins.end(), u32(spv::BuiltIn::ClipDistance)) ==
                   builtins.end(),
               "user clip planes: no gl_ClipDistance without a mask");

        Spirv::VertexStageInfo planes = vertex;
        planes.user_clip_plane_mask = 0x5;
        planes.user_clip_planes[0] = {0x3f800000u, 0u, 0u, 0u}; // (1, 0, 0, 0)
        planes.user_clip_planes[2] = {0u, 0x3f800000u, 0u, 0u};
        std::vector<u32> words;
        if (Generate(insts, Spirv::Stage::Vertex, words, error, nullptr, nullptr, 64, nullptr,
                     nullptr, false, nullptr, &planes)) {
            Expect(Validate(words), "user clip planes: module validates");
            std::vector<u32> used;
            decorations(words, spv::Decoration::BuiltIn, &used);
            Expect(std::find(used.begin(), used.end(), u32(spv::BuiltIn::ClipDistance)) !=
                       used.end(),
                   "user clip planes: gl_ClipDistance is declared");
            ExpectEq(CountAccessChainsTo(words, spv::StorageClass::Output),
                     CountAccessChainsTo(base, spv::StorageClass::Output) + 2u,
                     "user clip planes: one store per enabled plane");
        } else {
            Expect(false, "user clip planes: the masked module was generated");
        }

        // The same two planes on a program that exports ClipDist0 itself: no second writer.
        Spirv::VertexExportMap map;
        map.position[1][0] = {Spirv::ExportOutput::ClipDistance, 0};
        const std::vector<GcnInst> own{MakeExp(12, 0xF), MakeExp(14, 0x1), end};
        Spirv::VertexStageInfo own_vertex = planes;
        own_vertex.user_clip_plane_mask = 0;
        std::vector<u32> own_base;
        std::vector<u32> own_words;
        if (Generate(own, Spirv::Stage::Vertex, own_base, error, nullptr, &map, 64, nullptr,
                     nullptr, false, nullptr, &own_vertex) &&
            Generate(own, Spirv::Stage::Vertex, own_words, error, nullptr, &map, 64, nullptr,
                     nullptr, false, nullptr, &planes)) {
            std::vector<u32> own_builtins;
            decorations(own_words, spv::Decoration::BuiltIn, &own_builtins);
            Expect(std::find(own_builtins.begin(), own_builtins.end(),
                             u32(spv::BuiltIn::ClipDistance)) != own_builtins.end(),
                   "exported distances: gl_ClipDistance is declared");
            ExpectEq(CountAccessChainsTo(own_words, spv::StorageClass::Output),
                     CountAccessChainsTo(own_base, spv::StorageClass::Output),
                     "exported distances: the user planes add no second writer");
        } else {
            Expect(false, "exported distances: the module was generated");
        }
    }

    // A forced sampler changes the emitted code: the coordinates are normalized by a size query
    // and the RGB of the sample is decoded from sRGB.
    {
        const std::vector<GcnInst> insts{MakeImage("IMAGE_SAMPLE_LZ", MimgModifier::Level0), end};
        Cfg::Program cfg;
        Cfg::Dominators dominators;
        Cfg::Tree tree;
        Ir::Program ir;
        u32 slot = Plan::NoSlot;
        if (!BuildPipeline(insts, cfg, dominators, tree, ir)) {
            Expect(false, "sampler specialization: the pipeline did not build");
            return;
        }
        const Plan::Plan plan = BuildPlanCompat(ir);
        for (const Plan::Resource& resource : plan.resources) {
            if (resource.kind == Plan::ResourceKind::Sampler) {
                slot = resource.slot;
            }
        }
        Expect(slot != Plan::NoSlot, "sampler specialization: plan sampler slot");
        Spirv::FragmentStageInfo fragment{};
        fragment.samplers.push_back({slot, true, true});
        std::vector<u32> words;
        Spirv::Error error;
        if (slot != Plan::NoSlot &&
            Generate(insts, Spirv::Stage::Fragment, words, error, nullptr, nullptr, 64, nullptr,
                     nullptr, false, nullptr, nullptr, &fragment)) {
            Expect(Validate(words), "sampler specialization: module validates");
            ExpectEq(CountOpcode(words, spv::Op::OpImageQuerySizeLod), 1u,
                     "force_unnormalized: the extent is queried once");
            u32 pow = 0;
            for (const SpvOp& op : FindOps(words, spv::Op::OpExtInst)) {
                if (op.count >= 4 && op.operands[3] == GLSLstd450Pow) {
                    ++pow;
                }
            }
            ExpectEq(pow, 3u, "force_degamma: the three colour channels are decoded");
            // The old frontend replaces the converted sample with the degamma of the raw one
            // (resource_patching_pass.cpp:805-807): the T# conversion must not compose with it.
            Spirv::FragmentStageInfo degamma_conversion{};
            degamma_conversion.samplers.push_back({slot, true, true});
            u32 image_slot = Plan::NoSlot;
            for (const Plan::Resource& resource : plan.resources) {
                if (resource.kind == Plan::ResourceKind::Image) {
                    image_slot = resource.slot;
                }
            }
            Expect(image_slot != Plan::NoSlot, "force_degamma with a T# conversion: image slot");
            Spirv::ImageSpecialization image_entry{};
            image_entry.slot = image_slot;
            image_entry.num_conversion = Gcn::NumberConversion::UnormToUbnorm;
            degamma_conversion.images.push_back(image_entry);
            std::vector<u32> both_words;
            if (Generate(insts, Spirv::Stage::Fragment, both_words, error, nullptr, nullptr, 64,
                         nullptr, nullptr, false, nullptr, nullptr, &degamma_conversion)) {
                Expect(Validate(both_words), "force_degamma with a T# conversion: validates");
                ExpectEq(CountOpcode(both_words, spv::Op::OpFSub), 0u,
                         "force_degamma replaces the T# conversion (v1 order)");
            } else {
                Expect(false, "force_degamma with a T# conversion: the module was generated");
            }
            // Control: without the degamma sampler the same T# conversion does compose (four
            // channels, four 2x-1 OpFSub), so the assertion above is not vacuous.
            Spirv::FragmentStageInfo conversion_only{};
            conversion_only.images.push_back(image_entry);
            std::vector<u32> conversion_words;
            if (Generate(insts, Spirv::Stage::Fragment, conversion_words, error, nullptr, nullptr,
                         64, nullptr, nullptr, false, nullptr, nullptr, &conversion_only)) {
                ExpectEq(CountOpcode(conversion_words, spv::Op::OpFSub), 4u,
                         "without force_degamma the T# conversion applies");
            } else {
                Expect(false, "T# conversion without degamma: the module was generated");
            }
        } else {
            Expect(false, "sampler specialization: the module was generated");
        }
        std::vector<u32> bare;
        if (Generate(insts, Spirv::Stage::Fragment, bare, error)) {
            Expect(bare != words, "sampler specialization: the module differs from the plain one");
        }
    }
}

void TestVertexStageInputs() {
    // A vertex program that reads v4, the first VGPR of one fetch attribute: the module reads
    // the input variable the pipeline declares at the attribute's location.
    GcnInst mov = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(mov, 0, OperandField::VectorGPR, 4);
    Dst(mov, 0, OperandField::VectorGPR, 5);
    GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> attr_insts{mov, end};

    Spirv::VertexStageInfo vertex;
    vertex.num_input_vgprs = 3;
    vertex.attributes.push_back({
        .location = 0,
        .dest_vgpr = 4,
        .number_format = ::Gcn::NumberFormat::Float,
        .number_conversion = ::Gcn::NumberConversion::None,
        .swizzle = ::Gcn::CompMapping{.r = ::Gcn::CompSwizzle::Red,
                                      .g = ::Gcn::CompSwizzle::Green,
                                      .b = ::Gcn::CompSwizzle::Blue,
                                      .a = ::Gcn::CompSwizzle::Alpha},
    });
    std::vector<u32> attr_words;
    Spirv::Error attr_error;
    if (!Generate(attr_insts, Spirv::Stage::Vertex, attr_words, attr_error, nullptr, nullptr, 64,
                  nullptr, nullptr, false, nullptr, &vertex)) {
        return;
    }
    Expect(Validate(attr_words), "vertex inputs: attribute module validates");
    bool located = false;
    for (const SpvOp& deco : FindOps(attr_words, spv::Op::OpDecorate)) {
        if (deco.operands[1] == u32(spv::Decoration::Location) && deco.operands[2] == 0) {
            located = true;
        }
    }
    Expect(located, "vertex inputs: attribute at the fetch attribute's semantic");
    // The vertex index is written by the prologue, not read as a draw parameter here, and a
    // module that does not read one must not require shaderDrawParameters.
    ExpectEq(CountOpcode(attr_words, spv::Op::OpExtension), 0u,
             "vertex inputs: no draw-parameters extension without a draw parameter read");

    // dst_sel 2 is reserved but representable in the V#; the old ApplySwizzle reads it as 0.0
    // (a lane of the constant vector). The module must not index the input past its vec4.
    Spirv::VertexStageInfo reserved = vertex;
    reserved.attributes[0].swizzle = ::Gcn::CompMapping{.r = ::Gcn::CompSwizzle(2),
                                                        .g = ::Gcn::CompSwizzle(2),
                                                        .b = ::Gcn::CompSwizzle(2),
                                                        .a = ::Gcn::CompSwizzle(2)};
    std::vector<u32> reserved_words;
    Spirv::Error reserved_error;
    if (!Generate(attr_insts, Spirv::Stage::Vertex, reserved_words, reserved_error, nullptr,
                  nullptr, 64, nullptr, nullptr, false, nullptr, &reserved)) {
        return;
    }
    Expect(Validate(reserved_words), "vertex inputs: reserved dst_sel validates");
    ExpectEq(CountAccessChainsTo(reserved_words, spv::StorageClass::Input), 0u,
             "vertex inputs: reserved dst_sel reads a constant, not an out-of-range component");

    // A program that reads v0 with a base vertex subtracts it, which is the Vulkan draw
    // parameter: the capability and the extension appear with that read.
    GcnInst index_mov = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(index_mov, 0, OperandField::VectorGPR, 0);
    Dst(index_mov, 0, OperandField::VectorGPR, 6);
    const std::vector<GcnInst> index_insts{index_mov, end};
    Spirv::VertexStageInfo base = vertex;
    base.attributes.clear();
    base.subtract_base_vertex = true;
    base.base_vertex_sgpr = 8;
    std::vector<u32> index_words;
    Spirv::Error index_error;
    if (!Generate(index_insts, Spirv::Stage::Vertex, index_words, index_error, nullptr, nullptr, 64,
                  nullptr, nullptr, false, nullptr, &base)) {
        return;
    }
    Expect(Validate(index_words), "vertex inputs: base vertex module validates");
    ExpectEq(CountOpcode(index_words, spv::Op::OpExtension), 1u,
             "vertex inputs: draw-parameters extension with a base vertex");
}

void TestVertexMotion() {
    // A vertex program that exports gl_Position and runs with object motion vectors selected.
    // The epilogue stores the final position in the session's positions buffer and loads the
    // previous frame's one by buffer device address, then writes the two extra varyings the
    // old fragment module reads (MotionVectors::CurrentLocation/PreviousLocation).
    GcnInst mov = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(mov, 0, OperandField::LiteralConst, 0x3f800000);
    Dst(mov, 0, OperandField::VectorGPR, 4);
    GcnInst exp = MakeExp(12, 0x1); // gl_Position.x
    Src(exp, 0, OperandField::VectorGPR, 4);
    GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> insts{mov, exp, end};

    Spirv::VertexStageInfo vertex;
    vertex.num_input_vgprs = 3;
    vertex.motion_vectors = true;
    vertex.motion_params_address = 0x100000;
    vertex.motion_positions_address = 0x200000;
    std::vector<u32> words;
    Spirv::Error error;
    if (!Generate(insts, Spirv::Stage::Vertex, words, error, nullptr, nullptr, 64, nullptr,
                  nullptr, false, nullptr, &vertex)) {
        return;
    }
    Expect(Validate(words), "vertex motion: module validates");
    bool physical_model = false;
    for (const SpvOp& model : FindOps(words, spv::Op::OpMemoryModel)) {
        physical_model = model.operands[0] == u32(spv::AddressingModel::PhysicalStorageBuffer64) &&
                         model.operands[1] == u32(spv::MemoryModel::GLSL450);
    }
    Expect(physical_model, "vertex motion: physical storage buffer addressing");
    bool bda_capability = false;
    for (const SpvOp& capability : FindOps(words, spv::Op::OpCapability)) {
        if (capability.operands[0] == u32(spv::Capability::PhysicalStorageBufferAddresses)) {
            bda_capability = true;
        }
    }
    Expect(bda_capability, "vertex motion: PhysicalStorageBufferAddresses capability");
    Expect(CountOpcode(words, spv::Op::OpExtension) == 1,
           "vertex motion: the physical storage buffer extension alone");
    Expect(CountOpcode(words, spv::Op::OpAtomicExchange) == 4,
           "vertex motion: one atomic store per component");
    Expect(CountOpcode(words, spv::Op::OpPhi) == 1,
           "vertex motion: one phi selects the loaded previous position");
    bool current = false;
    bool previous = false;
    for (const SpvOp& deco : FindOps(words, spv::Op::OpDecorate)) {
        if (deco.operands[1] != u32(spv::Decoration::Location)) {
            continue;
        }
        current |= deco.operands[2] == ::Shader::MotionVectors::CurrentLocation;
        previous |= deco.operands[2] == ::Shader::MotionVectors::PreviousLocation;
    }
    Expect(current, "vertex motion: current position varying");
    Expect(previous, "vertex motion: previous position varying");

    // The same program without motion: the two varyings and the address arithmetic are absent,
    // so a non-motion module pays nothing for the feature.
    Spirv::VertexStageInfo plain = vertex;
    plain.motion_vectors = false;
    plain.motion_params_address = 0;
    plain.motion_positions_address = 0;
    std::vector<u32> plain_words;
    Spirv::Error plain_error;
    if (!Generate(insts, Spirv::Stage::Vertex, plain_words, plain_error, nullptr, nullptr, 64,
                  nullptr, nullptr, false, nullptr, &plain)) {
        return;
    }
    Expect(Validate(plain_words), "vertex motion: plain module validates");
    Expect(CountOpcode(plain_words, spv::Op::OpAtomicExchange) == 0,
           "vertex motion: no motion stores without the flag");
    Expect(CountOpcode(plain_words, spv::Op::OpExtension) == 0,
           "vertex motion: no BDA extension without the flag");
}

void TestVertexSceneJitter() {
    constexpr u64 JitterAddr = 0x1000'0040ull;
    // Scene3D vertex program: exports fetch attributes v4..v7 as Pos0 (w is non-constant, z != w).
    GcnInst exp_scene = MakeExp(12, 0xf);
    for (u32 i = 0; i < 4; ++i) {
        Src(exp_scene, i, OperandField::VectorGPR, 4 + i);
    }
    GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> scene_insts{exp_scene, end};

    Spirv::VertexStageInfo vertex;
    vertex.num_input_vgprs = 3;
    vertex.attributes.push_back({
        .location = 0,
        .dest_vgpr = 4,
        .number_format = ::Gcn::NumberFormat::Float,
        .number_conversion = ::Gcn::NumberConversion::None,
        .swizzle = ::Gcn::CompMapping{.r = ::Gcn::CompSwizzle::Red,
                                      .g = ::Gcn::CompSwizzle::Green,
                                      .b = ::Gcn::CompSwizzle::Blue,
                                      .a = ::Gcn::CompSwizzle::Alpha},
    });
    vertex.scene_jitter = true;
    vertex.scene_jitter_address = JitterAddr;

    std::vector<u32> words;
    Spirv::Error error;
    if (!Generate(scene_insts, Spirv::Stage::Vertex, words, error, nullptr, nullptr, 64, nullptr,
                  nullptr, false, nullptr, &vertex)) {
        return;
    }
    Expect(Validate(words), "scene jitter: Scene3D module validates");
    const auto find_u64_ptr_offset = [&](u64 target_addr) -> size_t {
        u32 u64_type = 0;
        std::vector<u32> addr_ids;
        for (size_t at = 5; at < words.size();) {
            const u32 count = words[at] >> 16;
            const spv::Op op = spv::Op(words[at] & 0xffffu);
            if (count == 0 || at + count > words.size()) {
                break;
            }
            if (op == spv::Op::OpTypeInt && count >= 4 && words[at + 2] == 64 &&
                words[at + 3] == 0) {
                u64_type = words[at + 1];
            } else if (op == spv::Op::OpConstant && count >= 5 && words[at + 1] == u64_type) {
                const u64 val = u64(words[at + 3]) | (u64(words[at + 4]) << 32);
                if (val == target_addr) {
                    addr_ids.push_back(words[at + 2]);
                }
            } else if (op == spv::Op::OpConvertUToPtr && count >= 4 &&
                       std::ranges::find(addr_ids, words[at + 3]) != addr_ids.end()) {
                return at;
            }
            at += count;
        }
        return size_t(-1);
    };
    Expect(find_u64_ptr_offset(JitterAddr) != size_t(-1),
           "scene jitter: Scene3D loads X offset by BDA");
    Expect(find_u64_ptr_offset(JitterAddr + 4u) != size_t(-1),
           "scene jitter: Scene3D loads Y offset by BDA");

    // Combined with object motion: EmitVertexMotion stores unjittered gl_Position before jitter
    // loads BDA offsets and shifts gl_Position.xy.
    Spirv::VertexStageInfo combo = vertex;
    combo.motion_vectors = true;
    combo.motion_params_address = 0x100000;
    combo.motion_positions_address = 0x200000;
    std::vector<u32> combo_words;
    Spirv::Error combo_error;
    if (!Generate(scene_insts, Spirv::Stage::Vertex, combo_words, combo_error, nullptr, nullptr, 64,
                  nullptr, nullptr, false, nullptr, &combo)) {
        return;
    }
    Expect(Validate(combo_words), "scene jitter: Scene3D + object motion module validates");
    size_t last_atomic = 0;
    size_t first_jitter_ptr = size_t(-1);
    {
        u32 u64_type = 0;
        std::vector<u32> addr_ids;
        for (size_t at = 5; at < combo_words.size();) {
            const u32 count = combo_words[at] >> 16;
            const spv::Op op = spv::Op(combo_words[at] & 0xffffu);
            if (count == 0 || at + count > combo_words.size()) {
                break;
            }
            if (op == spv::Op::OpTypeInt && count >= 4 && combo_words[at + 2] == 64 &&
                combo_words[at + 3] == 0) {
                u64_type = combo_words[at + 1];
            } else if (op == spv::Op::OpConstant && count >= 5 && combo_words[at + 1] == u64_type) {
                const u64 val = u64(combo_words[at + 3]) | (u64(combo_words[at + 4]) << 32);
                if (val == JitterAddr) {
                    addr_ids.push_back(combo_words[at + 2]);
                }
            } else if (op == spv::Op::OpAtomicExchange) {
                last_atomic = at;
            } else if (first_jitter_ptr == size_t(-1) && op == spv::Op::OpConvertUToPtr &&
                       count >= 4 &&
                       std::ranges::find(addr_ids, combo_words[at + 3]) != addr_ids.end()) {
                first_jitter_ptr = at;
            }
            at += count;
        }
    }
    Expect(last_atomic > 0 && first_jitter_ptr != size_t(-1) && last_atomic < first_jitter_ptr,
           "scene jitter: object motion captures unjittered clip position before jitter shift");

    // FullscreenPass (Pos0.w == 1.0f, no attributes): jitter must NOT be emitted.
    GcnInst mov_one = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(mov_one, 0, OperandField::LiteralConst, 0x3f800000);
    Dst(mov_one, 0, OperandField::VectorGPR, 8);
    GcnInst exp_fs = MakeExp(12, 0xf);
    for (u32 i = 0; i < 4; ++i) {
        Src(exp_fs, i, OperandField::VectorGPR, 8);
    }
    const std::vector<GcnInst> fs_insts{mov_one, exp_fs, end};
    Spirv::VertexStageInfo fs_vertex;
    fs_vertex.num_input_vgprs = 3;
    fs_vertex.scene_jitter = true;
    fs_vertex.scene_jitter_address = JitterAddr;
    std::vector<u32> fs_words;
    Spirv::Error fs_error;
    if (!Generate(fs_insts, Spirv::Stage::Vertex, fs_words, fs_error, nullptr, nullptr, 64,
                  nullptr, nullptr, false, nullptr, &fs_vertex)) {
        return;
    }
    Expect(Validate(fs_words), "scene jitter: FullscreenPass module validates");
    Expect(CountOpcode(fs_words, spv::Op::OpConvertUToPtr) == 0,
           "scene jitter: FullscreenPass emits no jitter BDA load");

    // Clip-disabled Scene3D: jitter must NOT be emitted.
    Spirv::VertexStageInfo clip_off = vertex;
    clip_off.clip_disabled = true;
    std::vector<u32> clip_words;
    Spirv::Error clip_error;
    if (!Generate(scene_insts, Spirv::Stage::Vertex, clip_words, clip_error, nullptr, nullptr, 64,
                  nullptr, nullptr, false, nullptr, &clip_off)) {
        return;
    }
    Expect(Validate(clip_words), "scene jitter: clip-disabled Scene3D validates");
    Expect(CountOpcode(clip_words, spv::Op::OpConvertUToPtr) == 0,
           "scene jitter: clip-disabled Scene3D emits no jitter BDA load");
}

// A mod injection's `vertex_pos` (docs/mods/injections.md): the first float fetch attribute's xyz
// through the program's own VGPR path. The module must validate with and without an attribute,
// and the injection must change the module (one more push-constant block, the position reads).
void TestInjectionVertexPosition() {
    GcnInst mov = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(mov, 0, OperandField::LiteralConst, 0x3f800000);
    Dst(mov, 0, OperandField::VectorGPR, 8);
    GcnInst exp = MakeExp(12, 0xf);
    for (u32 i = 0; i < 4; ++i) {
        Src(exp, i, OperandField::VectorGPR, 8);
    }
    GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> insts{mov, exp, end};

    Inject::Program trample;
    std::string parse_error;
    std::array<float, 16> params{};
    Expect(Inject::Parse("vec3 away = vertex_pos - mod_params[0].xyz;\n"
                         "float push = clamp(1.0 - length(away) / mod_params[0].w, 0.0, 1.0);\n"
                         "vec3 dir = normalize(away + 0.001);\n"
                         "clip.xyz += dir * push * clip.w * 0.5;\n",
                         params, trample, parse_error),
           parse_error);

    Spirv::VertexStageInfo vertex;
    vertex.num_input_vgprs = 3;
    Spirv::VertexInputAttribute attribute;
    attribute.location = 0;
    attribute.dest_vgpr = 4;
    vertex.attributes.push_back(attribute);

    std::vector<u32> plain_words, words;
    Spirv::Error error;
    if (!Generate(insts, Spirv::Stage::Vertex, plain_words, error, nullptr, nullptr, 64, nullptr,
                  nullptr, false, nullptr, &vertex)) {
        return;
    }
    if (!Generate(insts, Spirv::Stage::Vertex, words, error, nullptr, nullptr, 64, nullptr,
                  nullptr, false, nullptr, &vertex, nullptr, false, &trample)) {
        return;
    }
    Expect(Validate(words), "injection vertex_pos: module validates");
    Expect(words.size() > plain_words.size(), "injection vertex_pos: the injection adds code");
    Expect(CountOpcode(words, spv::Op::OpExtInst) >= 2,
           "injection vertex_pos: length/normalize/clamp are emitted");

    // A vertex program with no float attribute: vertex_pos is the zero vector, not a failure.
    Spirv::VertexStageInfo bare;
    bare.num_input_vgprs = 3;
    std::vector<u32> bare_words;
    if (Generate(insts, Spirv::Stage::Vertex, bare_words, error, nullptr, nullptr, 64, nullptr,
                 nullptr, false, nullptr, &bare, nullptr, false, &trample)) {
        Expect(Validate(bare_words), "injection vertex_pos: no attribute still validates");
    }
}

// The shipped Step 2 example (tests/mods/grass-trample) through the real emitter: its file and
// manifest are read as the mod loader does, and the module must pass spirv-val. The CPU semantics
// of the same program are checked in shader-inject-test.
void TestGrassTrampleAsset() {
    const std::filesystem::path source = SourceDir();
    Expect(!source.empty(), "grass-trample: the checkout is found");
    if (source.empty()) {
        return;
    }
    const std::filesystem::path folder = source / "tests" / "mods" / "grass-trample";
    std::array<float, 16> params{};
    Expect(Inject::ReadParams(ReadText(folder / "mod.toml"), params),
           "grass-trample: mod.toml supplies the injection params");
    const std::string text = ReadText(folder / "shaders" / "@grass.vs.inject.glsl");
    Expect(!text.empty(), "grass-trample: the injection is readable");
    Inject::Program program;
    std::string parse_error;
    Expect(Inject::Parse(text, params, program, parse_error), parse_error);

    GcnInst mov = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(mov, 0, OperandField::LiteralConst, 0x3f800000);
    Dst(mov, 0, OperandField::VectorGPR, 8);
    GcnInst exp = MakeExp(12, 0xf);
    for (u32 i = 0; i < 4; ++i) {
        Src(exp, i, OperandField::VectorGPR, 8);
    }
    GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> insts{mov, exp, end};

    Spirv::VertexStageInfo vertex;
    vertex.num_input_vgprs = 3;
    Spirv::VertexInputAttribute attribute;
    attribute.location = 0;
    attribute.dest_vgpr = 4;
    vertex.attributes.push_back(attribute);

    std::vector<u32> words;
    Spirv::Error error;
    if (!Generate(insts, Spirv::Stage::Vertex, words, error, nullptr, nullptr, 64, nullptr,
                  nullptr, false, nullptr, &vertex, nullptr, false, &program)) {
        return;
    }
    Expect(Validate(words), "grass-trample: the emitted module passes spirv-val");
    Expect(CountOpcode(words, spv::Op::OpExtInst) >= 4,
           "grass-trample: the sway's sin/cos are emitted");
    Expect(CountOpcode(words, spv::Op::OpAccessChain) >= 4,
           "grass-trample: the four mod_params vectors are read");
}

// A minimal hull program: the module is a TessellationControl stage whose patch size comes from
// the draw's tessellation constants, so it must declare them and refuse to guess without them.
void TestHullStage() {
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const std::vector<GcnInst> insts{end};

    Spirv::TessellationInfo tess;
    tess.constants.ls_stride = 128;
    tess.constants.hs_cp_stride = 128;
    tess.constants.num_patches = 1;
    tess.constants.patch_const_size = 32;
    tess.constants.patch_const_base = 512;
    tess.constants.patch_output_size = 512;
    tess.input_control_points = 3;
    tess.output_control_points = 4;

    std::vector<u32> words;
    Spirv::Error error;
    if (!Generate(insts, Spirv::Stage::Hull, words, error, nullptr, nullptr, 64, nullptr, nullptr,
                  false, &tess)) {
        return;
    }
    Expect(Validate(words), "hull: module validates");
    u32 model = 0xFFFFFFFFu;
    for (const SpvOp& op : FindOps(words, spv::Op::OpEntryPoint)) {
        model = op.operands[0];
    }
    ExpectEq(model, u32(spv::ExecutionModel::TessellationControl), "hull: execution model");
    bool output_vertices = false;
    for (const SpvOp& op : FindOps(words, spv::Op::OpExecutionMode)) {
        if (op.operands[1] == u32(spv::ExecutionMode::OutputVertices)) {
            output_vertices = true;
            ExpectEq(op.operands[2], tess.output_control_points,
                     "hull: OutputVertices is the draw's control-point count");
        }
    }
    Expect(output_vertices, "hull: OutputVertices declared");

    // The LDS strides decide which control point an address names; without the constants a
    // module would read the wrong one, so the program is refused instead.
    std::vector<u32> refused_words;
    Spirv::Error refused_error;
    const bool gave_module = Generate(insts, Spirv::Stage::Hull, refused_words, refused_error,
                                      nullptr, nullptr, 64, nullptr, nullptr, true);
    Expect(!gave_module, "hull: refused without TessellationInfo");
    Expect(refused_error.reason == "tess_state", "hull: refusal reason tess_state");
}

// BB_V2_MULTISTAGE: up to four software stages share Set 0 and the push block's buffer-offset
// bytes, so every per-stage number a module emits has to be disjoint. A colliding resource
// binding reads another stage's descriptor, and a colliding buffer-offset index overwrites
// another stage's sub-alignment bytes.
void TestMultistageSet0Bindings() {
    constexpr std::array<u32, 5> slots{Shader::AbiV2::StageSlotFragment,
                                       Shader::AbiV2::StageSlotTessellationControl,
                                       Shader::AbiV2::StageSlotTessellationEval,
                                       Shader::AbiV2::StageSlotGeometry,
                                       Shader::AbiV2::StageSlotVertex};
    const auto disjoint = [](const auto& ranges, std::string_view what) {
        for (size_t first = 0; first < ranges.size(); ++first) {
            for (size_t second = first + 1; second < ranges.size(); ++second) {
                const auto& [first_lo, first_hi] = ranges[first];
                const auto& [second_lo, second_hi] = ranges[second];
                Expect(first_hi < second_lo || second_hi < first_lo, what);
            }
        }
    };
    // One range per stage: every slot the old backend can use (buffers, images, samplers).
    constexpr u32 slots_per_stage = Shader::NUM_BUFFERS + Shader::NUM_IMAGES +
                                    Shader::NUM_SAMPLERS;
    // The same stages as software stages: the module's user-data binding is keyed by SwStage.
    constexpr std::array<Shader::SwStage, 5> sw_stages{
        Shader::SwStage::Fragment, Shader::SwStage::TessellationControl,
        Shader::SwStage::TessellationEval, Shader::SwStage::Geometry, Shader::SwStage::Vertex};
    std::array<std::pair<u32, u32>, slots.size()> resources{};
    std::array<std::pair<u32, u32>, slots.size()> tables{};
    std::array<u32, slots.size()> user_data{};
    for (size_t index = 0; index < slots.size(); ++index) {
        const u32 base = Shader::AbiV2::ResourceBindingForSlot(slots[index], 0);
        resources[index] = {base, base + slots_per_stage - 1};
        const u32 table = Shader::AbiV2::ConstantTableBindingForSlot(slots[index], 0);
        tables[index] = {table, table + Shader::AbiV2::ConstantTableBindingStride - 1};
        user_data[index] = Vulkan::ShaderV2::UserDataBinding(u32(sw_stages[index]));
    }
    disjoint(resources, "multistage: resource bindings of the five stages do not overlap");
    disjoint(tables, "multistage: constant-table bindings of the five stages do not overlap");
    for (size_t first = 0; first < user_data.size(); ++first) {
        for (size_t second = first + 1; second < user_data.size(); ++second) {
            Expect(user_data[first] != user_data[second],
                   "multistage: user-data bindings of the five stages differ");
        }
    }
    // The push block's offset array: eight buffers of each stage must not share a byte. The
    // index is the buffer's ordinal inside its stage (BufferOffsetIndex), so the loop variable
    // is that ordinal.
    std::array<bool, Shader::NUM_BUFFERS> taken{};
    for (size_t stage = 0; stage < slots.size(); ++stage) {
        for (u32 ordinal = 0; ordinal < Shader::AbiV2::MultistageBufferOffsetSlice; ++ordinal) {
            const u32 index = Shader::AbiV2::BufferOffsetIndex(slots[stage], ordinal);
            Expect(index < Shader::NUM_BUFFERS, "multistage: buffer-offset index in range");
            Expect(!taken[index], "multistage: buffer-offset index used by one stage only");
            taken[index] = true;
        }
    }
    Expect(Shader::AbiV2::MultistageBufferOffsetsFit(Shader::AbiV2::StageSlotFragment,
                                                     Shader::AbiV2::MultistageBufferOffsetSlice),
           "multistage: a fragment stage of eight buffers fits its slice");
    Expect(!Shader::AbiV2::MultistageBufferOffsetsFit(Shader::AbiV2::StageSlotTessellationEval,
                                                      Shader::AbiV2::MultistageBufferOffsetSlice + 1),
           "multistage: a ninth buffer of a tessellation stage is refused");
}

#include "gcn_ready_cases.h"

void TestTableWritableAndFormattedModule() {
    // (a) TableCompatible capability flags and dynamic Buffer refusal.
    {
        Plan::Plan plan;
        Plan::Resource r{};
        r.slot = 0;
        r.kind = Plan::ResourceKind::Buffer;
        r.usage = Plan::UsageLoad | Plan::UsageStore;
        plan.resources.push_back(r);
        Expect(!Spirv::TableCompatible(plan, false, false),
               "table compat: writable buffer refused by default");
        Expect(Spirv::TableCompatible(plan, true, false),
               "table compat: allow_writable accepts store buffer");
        plan.dynamic.push_back(Plan::DynamicUse{Plan::ResourceKind::Buffer,
                                                Plan::DynamicReason::None, 1});
        Expect(!Spirv::TableCompatible(plan, true, false),
               "table compat: dynamic Buffer refuses allow_writable");
    }
    {
        Plan::Plan plan;
        Plan::Resource r{};
        r.slot = 0;
        r.kind = Plan::ResourceKind::Buffer;
        r.usage = Plan::UsageLoad | Plan::UsageAtomic;
        plan.resources.push_back(r);
        Expect(!Spirv::TableCompatible(plan, false, false),
               "table compat: atomic buffer refused by default");
        Expect(Spirv::TableCompatible(plan, true, false),
               "table compat: allow_writable accepts atomic buffer");
    }
    {
        Plan::Plan plan;
        Plan::Resource r{};
        r.slot = 0;
        r.kind = Plan::ResourceKind::Buffer;
        r.usage = Plan::UsageLoad | Plan::UsageFormatted;
        plan.resources.push_back(r);
        Expect(!Spirv::TableCompatible(plan, false, false),
               "table compat: formatted buffer refused by default");
        Expect(Spirv::TableCompatible(plan, false, true),
               "table compat: allow_formatted accepts formatted buffer");
    }

    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);

    // (b) V2Table BUFFER_STORE_DWORD, BUFFER_STORE_BYTE, BUFFER_STORE_SHORT.
    for (const auto& [name, size] : {std::pair{"BUFFER_STORE_DWORD", 4u},
                                     std::pair{"BUFFER_STORE_BYTE", 1u},
                                     std::pair{"BUFFER_STORE_SHORT", 2u}}) {
        const GcnInst store = MakeBufferStore(name, size);
        const std::vector<GcnInst> insts{store, end};
        Cfg::Program cfg;
        Cfg::Dominators dominators;
        Cfg::Tree tree;
        Ir::Program ir;
        if (!BuildPipeline(insts, cfg, dominators, tree, ir)) {
            return;
        }
        const Plan::Plan plan = BuildPlanCompat(ir);
        Expect(Spirv::TableCompatible(plan, /*allow_writable=*/true, /*allow_formatted=*/false),
               std::string(name) + " table: plan compatible");
        std::vector<u32> words;
        Spirv::Error error;
        const bool ok =
            GenerateSpirvCompat(ir, cfg, dominators, tree, plan, Spirv::Stage::Fragment, words,
                            &error, nullptr, 64, nullptr, nullptr, nullptr, 65535, nullptr,
                            nullptr, 0, false, true, nullptr, nullptr, nullptr, /*table=*/true);
        const std::string what = std::string(name) + " table: ";
        Expect(ok, what + "SPIR-V generation succeeds");
        if (ok) {
            Expect(Validate(words), what + "module validates");
            Expect(HasCapability(words, spv::Capability::PhysicalStorageBufferAddresses),
                   what + "declares PhysicalStorageBufferAddresses");
            Expect(HasDescriptorBinding(words, Shader::AbiV2::TableSet,
                                        Shader::AbiV2::TableBinding),
                   what + "binds V2Table");
            Expect(!HasDescriptorBinding(words, 0, 0), what + "no set-0 StorageBuffer");
            Expect(CountOpcode(words, spv::Op::OpSelectionMerge) >= 1,
                   what + "has bounds guard selection merge");
            if (size == 1 || size == 2) {
                Expect(HasCapability(words, size == 1 ? spv::Capability::StorageBuffer8BitAccess
                                                      : spv::Capability::StorageBuffer16BitAccess),
                       what + "declares 8/16-bit storage capability");
            }
        }
    }

    // (c) V2Table BUFFER_ATOMIC_ADD with GLC=1.
    {
        GcnInst add = Make("BUFFER_ATOMIC_ADD", Encoding::MUBUF, InstCategory::VectorMemory);
        add.control.mubuf.count = 1;
        add.control.mubuf.size = 4;
        add.control.mubuf.glc = 1;
        Src(add, 0, OperandField::VectorGPR, 0);
        Src(add, 1, OperandField::VectorGPR, 4);
        Src(add, 2, OperandField::ScalarGPR, 4);
        Src(add, 3, OperandField::ScalarGPR, 8);
        GcnInst use = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
        Src(use, 0, OperandField::VectorGPR, 4);
        Dst(use, 0, OperandField::VectorGPR, 5);
        const std::vector<GcnInst> insts{add, use, end};
        Cfg::Program cfg;
        Cfg::Dominators dominators;
        Cfg::Tree tree;
        Ir::Program ir;
        if (!BuildPipeline(insts, cfg, dominators, tree, ir)) {
            return;
        }
        const Plan::Plan plan = BuildPlanCompat(ir);
        Expect(Spirv::TableCompatible(plan, /*allow_writable=*/true, /*allow_formatted=*/false),
               "table atomic: plan compatible");
        std::vector<u32> words;
        Spirv::Error error;
        const bool ok =
            GenerateSpirvCompat(ir, cfg, dominators, tree, plan, Spirv::Stage::Fragment, words,
                            &error, nullptr, 64, nullptr, nullptr, nullptr, 65535, nullptr,
                            nullptr, 0, false, true, nullptr, nullptr, nullptr, /*table=*/true);
        Expect(ok, "table atomic add: SPIR-V generation succeeds");
        if (ok) {
            Expect(Validate(words), "table atomic add: module validates");
            ExpectEq(CountOpcode(words, spv::Op::OpAtomicIAdd), 1,
                     "table atomic add: one OpAtomicIAdd");
            Expect(CountOpcode(words, spv::Op::OpPhi) >= 1,
                   "table atomic add: OpPhi merges OOB zero");
            Expect(!HasDescriptorBinding(words, 0, 0), "table atomic add: no set-0 StorageBuffer");
        }
    }

    // (d) V2Table formatted load & store (16_16_16_16 unorm and 8_8 unorm).
    for (const auto& [dfmt, nfmt, label] :
         {std::tuple{u16(12), u16(0), "16_16_16_16 unorm"},
          std::tuple{u16(3), u16(0), "8_8 unorm"}}) {
        GcnInst load = MakeFormatAccess("BUFFER_LOAD_FORMAT_XYZW", 4);
        Dst(load, 0, OperandField::VectorGPR, 4);
        const GcnInst store = MakeFormatAccess("BUFFER_STORE_FORMAT_XYZW", 4);
        const std::vector<GcnInst> insts{load, store, end};
        Cfg::Program cfg;
        Cfg::Dominators dominators;
        Cfg::Tree tree;
        Ir::Program ir;
        if (!BuildPipeline(insts, cfg, dominators, tree, ir)) {
            return;
        }
        Plan::Plan plan = BuildPlanCompat(ir);
        const Gcn::Buffer sharp = FormatSharp(dfmt, nfmt);
        const Plan::BufferFormatFetcher fetch =
            [&sharp](const Plan::Resource&, Gcn::Buffer& out) {
                out = sharp;
                return true;
            };
        std::string fmt_err;
        Expect(Plan::ResolveBufferFormats(plan, fetch, &fmt_err),
               std::string("table formatted ") + label + ": format resolves");
        Expect(Spirv::TableCompatible(plan, /*allow_writable=*/true, /*allow_formatted=*/true),
               std::string("table formatted ") + label + ": plan compatible");
        std::vector<u32> words;
        Spirv::Error error;
        const bool ok =
            GenerateSpirvCompat(ir, cfg, dominators, tree, plan, Spirv::Stage::Fragment, words,
                            &error, nullptr, 64, nullptr, nullptr, nullptr, 65535, nullptr,
                            nullptr, 0, false, true, nullptr, nullptr, nullptr, /*table=*/true);
        const std::string what = std::string("table formatted ") + label + ": ";
        Expect(ok, what + "SPIR-V generation succeeds");
        if (ok) {
            Expect(Validate(words), what + "module validates");
            Expect(!HasDescriptorBinding(words, 0, 0), what + "no set-0 StorageBuffer");
        }
    }

    // (e) Straight-line vs loop-header store in GcnV2::Translate: fallback to set-0 on loop store.
    {
        const std::array<u32, 3> straight{0xE0701000u, 0x80010100u, 0xBF810000u};
        const GcnV2::Translation out = GcnV2::Translate(
            straight, Spirv::Stage::Fragment, nullptr, 64, nullptr, 65535, nullptr, nullptr,
            nullptr, nullptr, 0xF0u, false, true, nullptr, nullptr, false, /*table=*/true,
            /*table_draw_id=*/false, nullptr, 0, /*table_writable=*/true, false);
        Expect(out.ok, "translate straight table store: succeeds");
        Expect(out.table, "translate straight table store: keeps V2Table");
        if (out.ok) {
            Expect(Validate(out.spirv), "translate straight table store: validates");
        }
    }
    {
        const std::array<u32, 5> loop_store{0xBF060000u, 0xE0701000u, 0x80010100u, 0xBF85FFFDu,
                                            0xBF810000u};
        const GcnV2::Translation out = GcnV2::Translate(
            loop_store, Spirv::Stage::Fragment, nullptr, 64, nullptr, 65535, nullptr, nullptr,
            nullptr, nullptr, 0xF0u, false, true, nullptr, nullptr, false, /*table=*/true,
            /*table_draw_id=*/false, nullptr, 0, /*table_writable=*/true, false);
        Expect(out.ok, "translate loop table store: fallback succeeds");
        Expect(!out.table, "translate loop table store: falls back off V2Table");
        if (out.ok) {
            Expect(Validate(out.spirv), "translate loop table store: fallback validates");
            Expect(HasDescriptorBinding(out.spirv, 0, 0),
                   "translate loop table store: keeps set-0 StorageBuffer");
        }
    }

    // (f) V2Table LoadTableSubDword (8/16-bit signed & unsigned loads).
    for (const auto& [name, size, is_signed, cap] :
         {std::tuple{"BUFFER_LOAD_UBYTE", 1u, false, spv::Capability::StorageBuffer8BitAccess},
          std::tuple{"BUFFER_LOAD_SBYTE", 1u, true, spv::Capability::StorageBuffer8BitAccess},
          std::tuple{"BUFFER_LOAD_USHORT", 2u, false, spv::Capability::StorageBuffer16BitAccess},
          std::tuple{"BUFFER_LOAD_SSHORT", 2u, true, spv::Capability::StorageBuffer16BitAccess}}) {
        GcnInst load = Make(name, Encoding::MUBUF, InstCategory::VectorMemory);
        load.control.mubuf.count = 1;
        load.control.mubuf.size = size;
        load.control.mubuf.offset = 0;
        Src(load, 0, OperandField::VectorGPR, 0);
        Src(load, 1, OperandField::VectorGPR, 4);
        Src(load, 2, OperandField::ScalarGPR, 4);
        Src(load, 3, OperandField::ScalarGPR, 8);
        Dst(load, 0, OperandField::VectorGPR, 4);
        (void)is_signed;
        const std::vector<GcnInst> insts{load, end};
        Cfg::Program cfg;
        Cfg::Dominators dominators;
        Cfg::Tree tree;
        Ir::Program ir;
        if (!BuildPipeline(insts, cfg, dominators, tree, ir)) {
            return;
        }
        const Plan::Plan plan = BuildPlanCompat(ir);
        Expect(Spirv::TableCompatible(plan, /*allow_writable=*/false, /*allow_formatted=*/false),
               std::string(name) + " table: plan compatible");
        std::vector<u32> words;
        Spirv::Error error;
        const bool ok =
            GenerateSpirvCompat(ir, cfg, dominators, tree, plan, Spirv::Stage::Fragment, words,
                            &error, nullptr, 64, nullptr, nullptr, nullptr, 65535, nullptr,
                            nullptr, 0, false, true, nullptr, nullptr, nullptr, /*table=*/true);
        const std::string what = std::string(name) + " table: ";
        Expect(ok, what + "SPIR-V generation succeeds");
        if (ok) {
            Expect(Validate(words), what + "module validates");
            Expect(HasCapability(words, cap), what + "declares 8/16-bit storage capability");
            Expect(HasDescriptorBinding(words, Shader::AbiV2::TableSet,
                                        Shader::AbiV2::TableBinding),
                   what + "binds V2Table");
            Expect(!HasDescriptorBinding(words, 0, 0), what + "no set-0 StorageBuffer");
        }
    }

    // (g) Broadened table_writable fallback in GcnV2::Translate: a non-table_loop_store table
    // failure (here `table_row_location` when location 29 collides with draw-id table row) falls
    // back to set-0 StorageBuffer instead of failing translation.
    {
        Spirv::FragmentStageInfo fragment;
        fragment.persp_center = true;
        fragment.barycentrics = Spirv::BarycentricMode::Amd;
        fragment.num_inputs = 1;
        fragment.inputs[0].location = Shader::AbiV2::TableRowLocation;
        const std::array<u32, 4> interp_and_store{0xC8110000u, 0xE0701000u, 0x80010100u,
                                                  0xBF810000u};
        const GcnV2::Translation out = GcnV2::Translate(
            interp_and_store, Spirv::Stage::Fragment, nullptr, 64, nullptr, 65535, nullptr, nullptr,
            nullptr, &fragment, 0xF0u, false, true, nullptr, nullptr, false, /*table=*/true,
            /*table_draw_id=*/true, nullptr, 0, /*table_writable=*/true, false);
        Expect(out.ok, "translate table_writable generic fallback: succeeds");
        Expect(!out.table, "translate table_writable generic fallback: falls back off V2Table");
        Expect(!out.table_draw_id,
               "translate table_writable generic fallback: clears table_draw_id");
        if (out.ok) {
            Expect(Validate(out.spirv), "translate table_writable generic fallback: validates");
            Expect(HasDescriptorBinding(out.spirv, 0, 0),
                   "translate table_writable generic fallback: keeps set-0 StorageBuffer");
        }
    }
}

void TestAutoWave32() {
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const auto check_requires = [&](const std::vector<GcnInst>& insts, Spirv::Stage stage,
                                    bool expected_wave64, const char* label,
                                    const Spirv::ComputeInfo* compute = nullptr) {
        Cfg::Program cfg;
        Cfg::Dominators dominators;
        Cfg::Tree tree;
        Ir::Program ir;
        if (!BuildPipeline(insts, cfg, dominators, tree, ir)) {
            Expect(false, std::string(label) + ": BuildPipeline");
            return;
        }
        const Plan::Plan plan = BuildPlanCompat(ir);
        Expect(RequiresWave64Compat(ir, plan, stage) == expected_wave64,
               std::string(label) + (expected_wave64 ? ": RequiresWave64 == true"
                                                     : ": RequiresWave64 == false"));
        if (!expected_wave64) {
            std::vector<u32> words;
            Spirv::Error error;
            const bool ok =
                GenerateSpirvCompat(ir, cfg, dominators, tree, plan, stage, words, &error, nullptr,
                                /*subgroup_size=*/32, compute);
            Expect(ok, std::string(label) + ": SPIR-V generation at subgroup_size=32 succeeds");
            if (ok) {
                Expect(Validate(words),
                       std::string(label) + ": SPIR-V at subgroup_size=32 validates");
            }
        }
    };

    // 1. Simple VS/PS/CS without wave masks -> Wave32-safe (!RequiresWave64) + validates at 32.
    {
        GcnInst add = Make("V_ADD_F32", Encoding::VOP2, InstCategory::VectorALU);
        Src(add, 0, OperandField::VectorGPR, 0);
        Src(add, 1, OperandField::VectorGPR, 1);
        Dst(add, 0, OperandField::VectorGPR, 2);
        GcnInst exp = Make("EXP", Encoding::EXP, InstCategory::Export);
        exp.control.exp.target = 12; // POS0
        exp.control.exp.en = 0xF;
        Src(exp, 0, OperandField::VectorGPR, 2);
        Src(exp, 1, OperandField::VectorGPR, 2);
        Src(exp, 2, OperandField::VectorGPR, 2);
        Src(exp, 3, OperandField::VectorGPR, 2);
        check_requires({add, exp, end}, Spirv::Stage::Vertex, false, "auto_wave32 simple VS");
    }
    {
        // PS4 OrbShdr leading marker (`s_mov_b32 vcc_hi, 9`) + ALU + `EXP mrt0 ... done vm`.
        GcnInst orb = Make("S_MOV_B32", Encoding::SOP1, InstCategory::ScalarALU);
        Src(orb, 0, OperandField::LiteralConst, 9);
        Dst(orb, 0, OperandField::VccHi, 0);
        GcnInst mul = Make("V_MUL_F32", Encoding::VOP2, InstCategory::VectorALU);
        Src(mul, 0, OperandField::VectorGPR, 0);
        Src(mul, 1, OperandField::VectorGPR, 1);
        Dst(mul, 0, OperandField::VectorGPR, 2);
        GcnInst exp = Make("EXP", Encoding::EXP, InstCategory::Export);
        exp.control.exp.target = 0; // MRT0
        exp.control.exp.en = 0xF;
        exp.control.exp.done = 1;
        exp.control.exp.vm = 1;
        Src(exp, 0, OperandField::VectorGPR, 2);
        Src(exp, 1, OperandField::VectorGPR, 2);
        Src(exp, 2, OperandField::VectorGPR, 2);
        Src(exp, 3, OperandField::VectorGPR, 2);
        check_requires({orb, mul, exp, end}, Spirv::Stage::Fragment, false,
                       "auto_wave32 simple PS");
    }
    {
        GcnInst load = Make("BUFFER_LOAD_DWORD", Encoding::MUBUF, InstCategory::VectorMemory);
        load.control.mubuf.count = 1;
        load.control.mubuf.size = 4;
        Src(load, 0, OperandField::VectorGPR, 0);
        Src(load, 1, OperandField::VectorGPR, 1);
        Src(load, 2, OperandField::ScalarGPR, 4);
        Src(load, 3, OperandField::ScalarGPR, 8);
        Dst(load, 0, OperandField::VectorGPR, 1);
        GcnInst store = Make("BUFFER_STORE_DWORD", Encoding::MUBUF, InstCategory::VectorMemory);
        store.control.mubuf.count = 1;
        store.control.mubuf.size = 4;
        Src(store, 0, OperandField::VectorGPR, 0);
        Src(store, 1, OperandField::VectorGPR, 1);
        Src(store, 2, OperandField::ScalarGPR, 4);
        Src(store, 3, OperandField::ScalarGPR, 8);
        Spirv::ComputeInfo compute{};
        compute.num_thread = {64, 1, 1};
        check_requires({load, store, end}, Spirv::Stage::Compute, false, "auto_wave32 simple CS",
                       &compute);
    }

    // 2. Ballot / V_CMP -> RequiresWave64 == true.
    {
        GcnInst cmp = Make("V_CMP_EQ_U32", Encoding::VOPC, InstCategory::VectorALU);
        Src(cmp, 0, OperandField::VectorGPR, 0);
        Src(cmp, 1, OperandField::VectorGPR, 1);
        Dst(cmp, 0, OperandField::VccLo, 0, ScalarType::Uint64);
        check_requires({cmp, end}, Spirv::Stage::Fragment, true, "auto_wave32 Ballot/V_CMP");
    }

    // 3. ReadLane and ReadFirstLane -> RequiresWave64 == true.
    {
        GcnInst rl = Make("V_READLANE_B32", Encoding::VOP2, InstCategory::VectorALU);
        Src(rl, 0, OperandField::VectorGPR, 0);
        Src(rl, 1, OperandField::LiteralConst, 0);
        Dst(rl, 0, OperandField::ScalarGPR, 0);
        check_requires({rl, end}, Spirv::Stage::Fragment, true, "auto_wave32 ReadLane");
    }
    {
        GcnInst rfl = Make("V_READFIRSTLANE_B32", Encoding::VOP1, InstCategory::VectorALU);
        Src(rfl, 0, OperandField::VectorGPR, 0);
        Dst(rfl, 0, OperandField::ScalarGPR, 0);
        check_requires({rfl, end}, Spirv::Stage::Fragment, true, "auto_wave32 ReadFirstLane");
    }

    // 4. DS_SWIZZLE_B32 -> RequiresWave64 == true.
    {
        GcnInst swz = MakeDs("DS_SWIZZLE_B32", 4);
        swz.control.ds.offset0 = 0x1F;
        swz.control.ds.offset1 = 0x80;
        Src(swz, 0, OperandField::VectorGPR, 0);
        Dst(swz, 0, OperandField::VectorGPR, 1);
        check_requires({swz, end}, Spirv::Stage::Fragment, true, "auto_wave32 DS_SWIZZLE_B32");
    }

    // 5. V_MBCNT_HI_U32_B32 -> RequiresWave64 == true.
    {
        GcnInst mb = Make("V_MBCNT_HI_U32_B32", Encoding::VOP3, InstCategory::VectorALU);
        Src(mb, 0, OperandField::ScalarGPR, 0);
        Src(mb, 1, OperandField::VectorGPR, 0);
        Dst(mb, 0, OperandField::VectorGPR, 1);
        check_requires({mb, end}, Spirv::Stage::Fragment, true, "auto_wave32 V_MBCNT_HI_U32_B32");
    }

    // 6. Unbarriered shared memory cross-lane in Compute -> RequiresWave64 == true.
    {
        GcnInst write = MakeDs("DS_WRITE_B32", 4);
        Src(write, 0, OperandField::VectorGPR, 0);
        Src(write, 1, OperandField::VectorGPR, 1);
        GcnInst read = MakeDs("DS_READ_B32", 4);
        Src(read, 0, OperandField::VectorGPR, 2);
        Dst(read, 0, OperandField::VectorGPR, 3);
        Spirv::ComputeInfo compute{};
        compute.num_thread = {64, 1, 1};
        compute.lds_size = 256;
        check_requires({write, read, end}, Spirv::Stage::Compute, true,
                       "auto_wave32 unbarriered shared cross-lane CS", &compute);
    }

    // 7. S_WQM_B64 (QuadMask) to SGPR or EXEC -> RequiresWave64 == true.
    {
        GcnInst wqm = Make("S_WQM_B64", Encoding::SOP1, InstCategory::ScalarALU);
        Src(wqm, 0, OperandField::ScalarGPR, 2, ScalarType::Uint64);
        Dst(wqm, 0, OperandField::ScalarGPR, 0, ScalarType::Uint64);
        check_requires({wqm, end}, Spirv::Stage::Fragment, true, "auto_wave32 S_WQM_B64 SGPR");
    }
    {
        GcnInst wqm_exec = Make("S_WQM_B64", Encoding::SOP1, InstCategory::ScalarALU);
        Src(wqm_exec, 0, OperandField::ExecLo, 0, ScalarType::Uint64);
        Dst(wqm_exec, 0, OperandField::ExecLo, 0, ScalarType::Uint64);
        check_requires({wqm_exec, end}, Spirv::Stage::Fragment, true, "auto_wave32 S_WQM_B64 EXEC");
    }

    // 8. V_WRITELANE_B32 (WriteLane) -> RequiresWave64 == true.
    {
        GcnInst wl = Make("V_WRITELANE_B32", Encoding::VOP2, InstCategory::VectorALU);
        Src(wl, 0, OperandField::ScalarGPR, 0);
        Src(wl, 1, OperandField::LiteralConst, 0);
        Dst(wl, 0, OperandField::VectorGPR, 0);
        check_requires({wl, end}, Spirv::Stage::Fragment, true, "auto_wave32 WriteLane");
    }

    // 9. DS_APPEND and DS_CONSUME -> RequiresWave64 == true.
    {
        GcnInst app = MakeDs("DS_APPEND", 4);
        Dst(app, 0, OperandField::VectorGPR, 0);
        check_requires({app, end}, Spirv::Stage::Fragment, true, "auto_wave32 DS_APPEND");
    }
    {
        GcnInst con = MakeDs("DS_CONSUME", 4);
        Dst(con, 0, OperandField::VectorGPR, 0);
        check_requires({con, end}, Spirv::Stage::Fragment, true, "auto_wave32 DS_CONSUME");
    }

    // 10. S_BARRIER in Compute without LDS -> RequiresWave64 == true.
    {
        GcnInst bar = Make("S_BARRIER", Encoding::SOPP, InstCategory::FlowControl);
        Spirv::ComputeInfo compute{};
        compute.num_thread = {64, 1, 1};
        check_requires({bar, end}, Spirv::Stage::Compute, true,
                       "auto_wave32 S_BARRIER in CS without LDS", &compute);
    }

    // 11. Divergent block (S_AND_SAVEEXEC_B64 + EXP vm) -> RequiresWave64 == true.
    {
        GcnInst save = Make("S_AND_SAVEEXEC_B64", Encoding::SOP1, InstCategory::ScalarALU);
        Src(save, 0, OperandField::ScalarGPR, 0, ScalarType::Uint64);
        Dst(save, 0, OperandField::ScalarGPR, 2, ScalarType::Uint64);
        GcnInst exp = Make("EXP", Encoding::EXP, InstCategory::Export);
        exp.control.exp.target = 0;
        exp.control.exp.en = 0xF;
        exp.control.exp.done = 1;
        exp.control.exp.vm = 1;
        Src(exp, 0, OperandField::VectorGPR, 0);
        Src(exp, 1, OperandField::VectorGPR, 0);
        Src(exp, 2, OperandField::VectorGPR, 0);
        Src(exp, 3, OperandField::VectorGPR, 0);
        check_requires({save, exp, end}, Spirv::Stage::Fragment, true,
                       "auto_wave32 divergent SAVEEXEC + EXP vm");
    }

    // 12. V_CNDMASK_B32 (LaneSelect) and V_ADDC_U32 (LaneMask) -> RequiresWave64 == true.
    {
        GcnInst cnd = Make("V_CNDMASK_B32", Encoding::VOP2, InstCategory::VectorALU);
        Src(cnd, 0, OperandField::VectorGPR, 0);
        Src(cnd, 1, OperandField::VectorGPR, 1);
        Src(cnd, 2, OperandField::VccLo, 0, ScalarType::Uint64);
        Dst(cnd, 0, OperandField::VectorGPR, 2);
        check_requires({cnd, end}, Spirv::Stage::Fragment, true,
                       "auto_wave32 V_CNDMASK_B32 LaneSelect");
    }
    {
        GcnInst addc = Make("V_ADDC_U32", Encoding::VOP2, InstCategory::VectorALU);
        Src(addc, 0, OperandField::VectorGPR, 0);
        Src(addc, 1, OperandField::VectorGPR, 1);
        Src(addc, 2, OperandField::VccLo, 0, ScalarType::Uint64);
        Dst(addc, 0, OperandField::VectorGPR, 2);
        Dst(addc, 1, OperandField::VccLo, 0, ScalarType::Uint64);
        check_requires({addc, end}, Spirv::Stage::Fragment, true,
                       "auto_wave32 V_ADDC_U32 LaneMask");
    }

    // 13. Vccz / Execz branching -> RequiresWave64 == true.
    {
        GcnInst br = Branch("S_CBRANCH_VCCZ", 1);
        GcnInst mov = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
        Src(mov, 0, OperandField::LiteralConst, 1);
        Dst(mov, 0, OperandField::VectorGPR, 0);
        check_requires({br, mov, end}, Spirv::Stage::Fragment, true,
                       "auto_wave32 S_CBRANCH_VCCZ");
    }
    {
        GcnInst br = Branch("S_CBRANCH_EXECZ", 1);
        GcnInst mov = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
        Src(mov, 0, OperandField::LiteralConst, 1);
        Dst(mov, 0, OperandField::VectorGPR, 0);
        check_requires({br, mov, end}, Spirv::Stage::Fragment, true,
                       "auto_wave32 S_CBRANCH_EXECZ");
    }

    // 14. Tessellation stages (Local / Hull / Domain) with shared_uses (and Hull S_BARRIER) ->
    //     lowered to patch I/O, so RequiresWave64 == false.
    {
        GcnInst write = MakeDs("DS_WRITE_B32", 4);
        Src(write, 0, OperandField::VectorGPR, 0);
        Src(write, 1, OperandField::VectorGPR, 1);
        GcnInst bar = Make("S_BARRIER", Encoding::SOPP, InstCategory::FlowControl);
        GcnInst read = MakeDs("DS_READ_B32", 4);
        Src(read, 0, OperandField::VectorGPR, 0);
        Dst(read, 0, OperandField::VectorGPR, 2);
        const std::vector<GcnInst> tess_insts{write, bar, read, end};
        for (const auto& [st, name] : {std::pair{Spirv::Stage::Local, "Local"},
                                       std::pair{Spirv::Stage::Hull, "Hull"},
                                       std::pair{Spirv::Stage::Domain, "Domain"}}) {
            Cfg::Program cfg;
            Cfg::Dominators dominators;
            Cfg::Tree tree;
            Ir::Program ir;
            Expect(BuildPipeline(tess_insts, cfg, dominators, tree, ir),
                   std::string("auto_wave32 tess ") + name + ": BuildPipeline");
            const Plan::Plan plan = BuildPlanCompat(ir);
            Expect(plan.shared_uses != 0,
                   std::string("auto_wave32 tess ") + name + ": shared_uses != 0");
            Expect(!RequiresWave64Compat(ir, plan, st),
                   std::string("auto_wave32 tess ") + name + ": RequiresWave64 == false");
        }
    }

    // 15. Irreducible CFG state-machine fallback (order_fallback) -> RequiresWave64 == true.
    {
        GcnInst enter = Branch("S_CBRANCH_SCC0", 1); // 0 -> 8, else 4
        GcnInst set = Make("S_MOV_B32", Encoding::SOP1, InstCategory::ScalarALU);
        Src(set, 0, OperandField::LiteralConst, 1);
        Dst(set, 0, OperandField::ScalarGPR, 0);
        GcnInst join = Branch("S_BRANCH", 0); // 8 -> 12
        GcnInst read = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
        Src(read, 0, OperandField::ScalarGPR, 0);
        Dst(read, 0, OperandField::VectorGPR, 1);
        GcnInst back = Branch("S_CBRANCH_SCC1", -4); // 16 -> 4, else 20
        check_requires({enter, set, join, read, back, end}, Spirv::Stage::Fragment, true,
                       "auto_wave32 order_fallback state machine");
    }

    // 16. Stage eligibility mask and profile subgroup size interaction
    //     (BB_V2_WAVE=fragment=64 vs BB_EMULATE_NV_LIMITS=1 / BB_V2_WAVE=32).
    {
        Vulkan::ShaderV2::SetAutoWave32Stages(0x21u); // Fragment (0) + Compute (5)
        Expect(Vulkan::ShaderV2::AutoWave32StageSupported(u32(Shader::SwStage::Fragment)),
               "auto_wave32 stage mask 0x21: Fragment supported");
        Expect(!Vulkan::ShaderV2::AutoWave32StageSupported(u32(Shader::SwStage::Vertex)),
               "auto_wave32 stage mask 0x21: Vertex not supported");
        Expect(Vulkan::ShaderV2::AutoWave32StageSupported(u32(Shader::SwStage::Compute)),
               "auto_wave32 stage mask 0x21: Compute supported");

        // Simulating BB_V2_WAVE=fragment=64 (fragment excluded from mask -> 0x20):
        Vulkan::ShaderV2::SetAutoWave32Stages(0x20u);
        Expect(!Vulkan::ShaderV2::AutoWave32StageSupported(u32(Shader::SwStage::Fragment)),
               "auto_wave32 BB_V2_WAVE=fragment=64 mask 0x20: Fragment disabled");
        Expect(Vulkan::ShaderV2::AutoWave32StageSupported(u32(Shader::SwStage::Compute)),
               "auto_wave32 BB_V2_WAVE=fragment=64 mask 0x20: Compute still enabled");

        // Simulating BB_EMULATE_NV_LIMITS=1 / BB_V2_WAVE=32 (mask = 0):
        Vulkan::ShaderV2::SetAutoWave32Stages(0u);
        Expect(!Vulkan::ShaderV2::AutoWave32StageSupported(u32(Shader::SwStage::Fragment)),
               "auto_wave32 NV_LIMITS/BB_V2_WAVE=32 mask 0x0: Fragment auto-Wave32 disabled");
        Expect(!Vulkan::ShaderV2::AutoWave32StageSupported(u32(Shader::SwStage::Compute)),
               "auto_wave32 NV_LIMITS/BB_V2_WAVE=32 mask 0x0: Compute auto-Wave32 disabled");
    }
}

void TestLocalPredicate() {
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);

    // Helper: build IR (optionally running EliminateLocalBallots), check Wave64, and validate
    // SPIR-V at both subgroup_size=64 and subgroup_size=32.
    const auto check_case = [&](const std::vector<GcnInst>& insts, bool run_elim, bool wave32_local,
                                bool expect_wave64, int expect_ballots, std::string_view label) {
        Cfg::Program cfg;
        Cfg::Dominators dominators;
        Cfg::Tree tree;
        Ir::Program ir;
        Expect(BuildPipeline(insts, cfg, dominators, tree, ir),
               std::string(label) + ": BuildPipeline");
        if (run_elim) {
            Ir::EliminateLocalBallots(ir);
        }
        const Plan::Plan plan = BuildPlanCompat(ir);
        setenv("BB_V2_AUTO_WAVE32_LOCAL", wave32_local ? "1" : "0", 1);
        const bool req_w64 = RequiresWave64Compat(ir, plan, Spirv::Stage::Fragment);
        unsetenv("BB_V2_AUTO_WAVE32_LOCAL");
        ExpectEq(req_w64 ? 1 : 0, expect_wave64 ? 1 : 0,
                 std::string(label) + ": RequiresWave64");

        for (const u32 sg_size : {64u, 32u}) {
            std::vector<u32> words;
            Spirv::Error error;
            const bool ok =
                GenerateSpirvCompat(ir, cfg, dominators, tree, plan, Spirv::Stage::Fragment, words,
                                &error, nullptr, sg_size);
            Expect(ok, std::string(label) + " sg=" + std::to_string(sg_size) + ": SPIR-V ok (" +
                           error.reason + ")");
            if (ok) {
                Expect(Validate(words),
                       std::string(label) + " sg=" + std::to_string(sg_size) + ": spirv-val");
                if (expect_ballots >= 0) {
                    // At subgroup_size=32, the prologue emits 1 OpGroupNonUniformBallot for
                    // live_mask_ (spirv_generate.cpp).
                    const int want = sg_size == 32 ? expect_ballots + 1 : expect_ballots;
                    ExpectEq(CountOpcode(words, spv::Op::OpGroupNonUniformBallot), want,
                             std::string(label) + " sg=" + std::to_string(sg_size) +
                                 ": OpGroupNonUniformBallot count");
                }
            }
        }
    };

    // 1. V_CMP_LT_F32 -> V_CNDMASK_B32: EliminateLocalBallots removes Ballot completely.
    {
        GcnInst cmp = Make("V_CMP_LT_F32", Encoding::VOPC, InstCategory::VectorALU);
        Src(cmp, 0, OperandField::VectorGPR, 0);
        Src(cmp, 1, OperandField::VectorGPR, 1);
        Dst(cmp, 0, OperandField::VccLo, 0, ScalarType::Uint64);

        GcnInst cnd = Make("V_CNDMASK_B32", Encoding::VOP2, InstCategory::VectorALU);
        Src(cnd, 0, OperandField::VectorGPR, 0);
        Src(cnd, 1, OperandField::VectorGPR, 1);
        Src(cnd, 2, OperandField::VccLo, 0, ScalarType::Uint64);
        Dst(cnd, 0, OperandField::VectorGPR, 2);

        GcnInst exp = Make("EXP", Encoding::EXP, InstCategory::Export);
        exp.control.exp.target = 0;
        exp.control.exp.en = 0xF;
        exp.control.exp.done = 1;
        exp.control.exp.vm = 1;
        Src(exp, 0, OperandField::VectorGPR, 2);
        Src(exp, 1, OperandField::VectorGPR, 2);
        Src(exp, 2, OperandField::VectorGPR, 2);
        Src(exp, 3, OperandField::VectorGPR, 2);

        check_case({cmp, cnd, exp, end}, /*run_elim=*/true, /*wave32_local=*/false,
                   /*expect_wave64=*/false, /*expect_ballots=*/0, "local_pred V_CMP->V_CNDMASK");
    }

    // 2. V_CMP + V_CMP + S_NOR_B64 + V_CNDMASK_B32 (bb10e440 pattern).
    {
        GcnInst cmp1 = Make("V_CMP_LT_F32", Encoding::VOPC, InstCategory::VectorALU);
        Src(cmp1, 0, OperandField::VectorGPR, 0);
        Src(cmp1, 1, OperandField::VectorGPR, 1);
        Dst(cmp1, 0, OperandField::ScalarGPR, 0, ScalarType::Uint64);

        GcnInst cmp2 = Make("V_CMP_GT_F32", Encoding::VOPC, InstCategory::VectorALU);
        Src(cmp2, 0, OperandField::VectorGPR, 2);
        Src(cmp2, 1, OperandField::VectorGPR, 3);
        Dst(cmp2, 0, OperandField::ScalarGPR, 2, ScalarType::Uint64);

        GcnInst nor = Make("S_NOR_B64", Encoding::SOP2, InstCategory::ScalarALU);
        Src(nor, 0, OperandField::ScalarGPR, 0, ScalarType::Uint64);
        Src(nor, 1, OperandField::ScalarGPR, 2, ScalarType::Uint64);
        Dst(nor, 0, OperandField::VccLo, 0, ScalarType::Uint64);

        GcnInst cnd = Make("V_CNDMASK_B32", Encoding::VOP2, InstCategory::VectorALU);
        Src(cnd, 0, OperandField::VectorGPR, 0);
        Src(cnd, 1, OperandField::VectorGPR, 1);
        Src(cnd, 2, OperandField::VccLo, 0, ScalarType::Uint64);
        Dst(cnd, 0, OperandField::VectorGPR, 4);

        const std::vector<GcnInst> insts{cmp1, cmp2, nor, cnd, end};
        // With EliminateLocalBallots: 0 Ballots, Wave32 even without AUTO_WAVE32_LOCAL.
        check_case(insts, /*run_elim=*/true, /*wave32_local=*/false,
                   /*expect_wave64=*/false, /*expect_ballots=*/0,
                   "local_pred V_CMP+S_NOR_B64+V_CNDMASK");
        // Without EliminateLocalBallots, with transitive AUTO_WAVE32_LOCAL: Wave32 allowed.
        check_case(insts, /*run_elim=*/false, /*wave32_local=*/true,
                   /*expect_wave64=*/false, /*expect_ballots=*/-1,
                   "auto_wave32_local transitive S_NOR_B64");
    }

    // 3. V_ADD_I32 -> V_ADDC_U32 (carry-out -> carry-in): Ballot eliminated.
    {
        GcnInst add = Make("V_ADD_I32", Encoding::VOP2, InstCategory::VectorALU);
        Src(add, 0, OperandField::VectorGPR, 0);
        Src(add, 1, OperandField::VectorGPR, 1);
        Dst(add, 0, OperandField::VectorGPR, 2);
        Dst(add, 1, OperandField::VccLo, 0, ScalarType::Uint64);

        GcnInst addc = Make("V_ADDC_U32", Encoding::VOP2, InstCategory::VectorALU);
        Src(addc, 0, OperandField::VectorGPR, 3);
        Src(addc, 1, OperandField::VectorGPR, 4);
        Src(addc, 2, OperandField::VccLo, 0, ScalarType::Uint64);
        Dst(addc, 0, OperandField::VectorGPR, 5);
        Dst(addc, 1, OperandField::VccLo, 0, ScalarType::Uint64);

        // Second V_ADDC_U32 consumes the carry-out of the first, and its own carry-out is unused.
        check_case({add, addc, end}, /*run_elim=*/true, /*wave32_local=*/false,
                   /*expect_wave64=*/false, /*expect_ballots=*/0,
                   "local_pred V_ADD_I32->V_ADDC_U32");
    }

    // 4. Negative test: V_CMP_LT_F32 -> S_FF1_I32_B64 must keep Ballot and Wave64.
    {
        GcnInst cmp = Make("V_CMP_LT_F32", Encoding::VOPC, InstCategory::VectorALU);
        Src(cmp, 0, OperandField::VectorGPR, 0);
        Src(cmp, 1, OperandField::VectorGPR, 1);
        Dst(cmp, 0, OperandField::ScalarGPR, 0, ScalarType::Uint64);

        GcnInst ff1 = Make("S_FF1_I32_B64", Encoding::SOP1, InstCategory::ScalarALU);
        Src(ff1, 0, OperandField::ScalarGPR, 0, ScalarType::Uint64);
        Dst(ff1, 0, OperandField::ScalarGPR, 2);

        check_case({cmp, ff1, end}, /*run_elim=*/true, /*wave32_local=*/true,
                   /*expect_wave64=*/true, /*expect_ballots=*/1,
                   "local_pred negative V_CMP->S_FF1");
    }

    // 5. S_WQM_B64 (QuadMask): Wave32-safe only when consumer is local.
    {
        GcnInst cmp = Make("V_CMP_LT_F32", Encoding::VOPC, InstCategory::VectorALU);
        Src(cmp, 0, OperandField::VectorGPR, 0);
        Src(cmp, 1, OperandField::VectorGPR, 1);
        Dst(cmp, 0, OperandField::ScalarGPR, 0, ScalarType::Uint64);

        GcnInst wqm = Make("S_WQM_B64", Encoding::SOP1, InstCategory::ScalarALU);
        Src(wqm, 0, OperandField::ScalarGPR, 0, ScalarType::Uint64);
        Dst(wqm, 0, OperandField::VccLo, 0, ScalarType::Uint64);

        GcnInst cnd = Make("V_CNDMASK_B32", Encoding::VOP2, InstCategory::VectorALU);
        Src(cnd, 0, OperandField::VectorGPR, 0);
        Src(cnd, 1, OperandField::VectorGPR, 1);
        Src(cnd, 2, OperandField::VccLo, 0, ScalarType::Uint64);
        Dst(cnd, 0, OperandField::VectorGPR, 2);

        check_case({cmp, wqm, cnd, end}, /*run_elim=*/true, /*wave32_local=*/true,
                   /*expect_wave64=*/false, /*expect_ballots=*/-1,
                   "auto_wave32_local S_WQM_B64->V_CNDMASK");

        GcnInst ff1 = Make("S_FF1_I32_B64", Encoding::SOP1, InstCategory::ScalarALU);
        Src(ff1, 0, OperandField::VccLo, 0, ScalarType::Uint64);
        Dst(ff1, 0, OperandField::ScalarGPR, 2);

        check_case({cmp, wqm, ff1, end}, /*run_elim=*/true, /*wave32_local=*/true,
                   /*expect_wave64=*/true, /*expect_ballots=*/-1,
                   "auto_wave32_local negative S_WQM_B64->S_FF1");
    }
}

void TestStructuredExec() {
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const auto make_branch = [](const char* name, s16 simm16) {
        GcnInst br = Make(name, Encoding::SOPP, InstCategory::FlowControl);
        br.control.sopp.simm = static_cast<u16>(simm16);
        br.length = 4;
        return br;
    };
    const auto make_saveexec = [](u32 s_save, OperandField src_field, u32 src_code) {
        GcnInst inst = Make("S_AND_SAVEEXEC_B64", Encoding::SOP1, InstCategory::ScalarALU);
        Src(inst, 0, src_field, src_code, ScalarType::Uint64);
        Dst(inst, 0, OperandField::ScalarGPR, s_save, ScalarType::Uint64);
        return inst;
    };
    const auto make_or_exec = [](u32 s_save) {
        GcnInst inst = Make("S_OR_B64", Encoding::SOP2, InstCategory::ScalarALU);
        Src(inst, 0, OperandField::ExecLo, 0, ScalarType::Uint64);
        Src(inst, 1, OperandField::ScalarGPR, s_save, ScalarType::Uint64);
        Dst(inst, 0, OperandField::ExecLo, 0, ScalarType::Uint64);
        return inst;
    };
    const auto make_xor_exec = [](u32 s_save) {
        GcnInst inst = Make("S_XOR_B64", Encoding::SOP2, InstCategory::ScalarALU);
        Src(inst, 0, OperandField::ExecLo, 0, ScalarType::Uint64);
        Src(inst, 1, OperandField::ScalarGPR, s_save, ScalarType::Uint64);
        Dst(inst, 0, OperandField::ExecLo, 0, ScalarType::Uint64);
        return inst;
    };
    const auto make_exp = [](u32 target, u32 en, u32 vm) {
        GcnInst exp = Make("EXP", Encoding::EXP, InstCategory::Export);
        exp.control.exp.target = target;
        exp.control.exp.en = en;
        exp.control.exp.done = 1;
        exp.control.exp.vm = vm;
        Src(exp, 0, OperandField::VectorGPR, 2);
        Src(exp, 1, OperandField::VectorGPR, 2);
        Src(exp, 2, OperandField::VectorGPR, 2);
        Src(exp, 3, OperandField::VectorGPR, 2);
        return exp;
    };

    const auto check = [&](std::vector<GcnInst> insts, bool expect_wave64,
                           u32 expect_if, u32 expect_if_else, u32 expect_demote,
                           bool expect_demote_op, std::string_view label) -> Cfg::ExecLiftStats {
        for (GcnInst& inst : insts) {
            if (inst.length == 0) {
                inst.length = 4;
            }
        }
        const auto raw_flow = BuildGcnFlowInsts(insts);
        const auto flow_insts = CoreAbi::ToCfgFlowInsts(raw_flow);
        Cfg::Program cfg;
        Cfg::BuildError cfg_error;
        Expect(Cfg::Build(flow_insts, cfg, &cfg_error),
               std::string(label) + ": Cfg::Build: " + cfg_error.message);
        Cfg::AnalyzeExec(flow_insts, cfg);
        Cfg::Dominators dominators;
        Expect(Cfg::ComputeDominators(cfg, dominators),
               std::string(label) + ": ComputeDominators");
        Cfg::LoopInfo loops;
        Expect(Cfg::FindLoops(cfg, dominators, loops), std::string(label) + ": FindLoops");
        Cfg::Tree tree;
        Expect(Cfg::Structure(cfg, dominators, loops, tree), std::string(label) + ": Structure");
        Cfg::ExecLiftInfo exec_lifts;
        Cfg::ExecLiftStats stats;
        static const Ir::RegisterModel gcn_model = CoreAbi::ToRegisterModel(Ir::GcnAbiRegisterModel());
        Cfg::LiftStructuredExec(flow_insts, cfg, dominators, loops, tree, exec_lifts, &stats, true,
                                false, &gcn_model);
        ExpectEq(stats.if_lifted, expect_if, std::string(label) + ": if_lifted");
        ExpectEq(stats.if_else_lifted, expect_if_else, std::string(label) + ": if_else_lifted");
        ExpectEq(stats.demote_lifted, expect_demote, std::string(label) + ": demote_lifted");

        Ps4Abi::CfgState abi_cfg;
        Expect(abi_cfg.Build(raw_flow), std::string(label) + ": abi cfg");
        abi_cfg.AnalyzeExec(raw_flow);
        Expect(abi_cfg.ComputeDominators(), std::string(label) + ": abi dom");
        Expect(abi_cfg.FindLoops(), std::string(label) + ": abi loops");
        Expect(abi_cfg.Structure(), std::string(label) + ": abi structure");
        abi_cfg.LiftExec(raw_flow, Ir::GcnAbiRegisterModel(), true, false, nullptr);

        Ps4Abi::IrProgram abi_ir;
        Ir::BuildError ir_error;
        Expect(Ir::BuildIr(insts, abi_cfg, abi_ir, &ir_error, true),
               std::string(label) + ": BuildIr: " + ir_error.message);
        abi_ir.EliminateLocalBallots();
        const Plan::Plan plan = GcnV2::Plan::BuildPlan(abi_ir);
        const bool req_w64 = GcnV2::RequiresWave64(abi_ir, plan, Spirv::Stage::Fragment);
        ExpectEq(req_w64 ? 1 : 0, expect_wave64 ? 1 : 0,
                 std::string(label) + ": RequiresWave64");

        for (const u32 sg_size : {64u, 32u}) {
            std::vector<u32> words;
            Spirv::Error error;
            const bool ok =
                GcnV2::Spirv::Generate(abi_ir, abi_cfg, plan, Spirv::Stage::Fragment, words,
                                       &error, nullptr, sg_size);
            Expect(ok, std::string(label) + " sg=" + std::to_string(sg_size) + ": SPIR-V ok (" +
                           error.reason + ")");
            if (ok) {
                Expect(Validate(words),
                       std::string(label) + " sg=" + std::to_string(sg_size) + ": spirv-val");
                const int demotes = CountOpcode(words, spv::Op::OpDemoteToHelperInvocationEXT);
                if (expect_demote_op) {
                    Expect(demotes > 0, std::string(label) + " sg=" + std::to_string(sg_size) +
                                            ": has OpDemoteToHelperInvocationEXT");
                }
            }
        }
        return stats;
    };

    // 1. Canonical divergent if (cond) { then }.
    {
        GcnInst cmp = Make("V_CMP_LT_F32", Encoding::VOPC, InstCategory::VectorALU);
        Src(cmp, 0, OperandField::VectorGPR, 0);
        Src(cmp, 1, OperandField::VectorGPR, 1);
        Dst(cmp, 0, OperandField::VccLo, 0, ScalarType::Uint64);

        GcnInst vadd = Make("V_ADD_F32", Encoding::VOP2, InstCategory::VectorALU);
        Src(vadd, 0, OperandField::VectorGPR, 0);
        Src(vadd, 1, OperandField::VectorGPR, 1);
        Dst(vadd, 0, OperandField::VectorGPR, 2);

        // [0] cmp, [1] saveexec, [2] cbranch_execz +1 (to [4]), [3] vadd, [4] or_exec, [5] exp, [6] end
        check({cmp, make_saveexec(4, OperandField::VccLo, 0), make_branch("S_CBRANCH_EXECZ", 1),
               vadd, make_or_exec(4), make_exp(0, 0xF, 1), end},
              /*expect_wave64=*/false, 1, 0, 0, false, "structured_exec if");
    }

    // 2. Canonical divergent if (cond) { then } else { else_ }.
    {
        GcnInst cmp = Make("V_CMP_LT_F32", Encoding::VOPC, InstCategory::VectorALU);
        Src(cmp, 0, OperandField::VectorGPR, 0);
        Src(cmp, 1, OperandField::VectorGPR, 1);
        Dst(cmp, 0, OperandField::VccLo, 0, ScalarType::Uint64);

        GcnInst vadd = Make("V_ADD_F32", Encoding::VOP2, InstCategory::VectorALU);
        Src(vadd, 0, OperandField::VectorGPR, 0);
        Src(vadd, 1, OperandField::VectorGPR, 1);
        Dst(vadd, 0, OperandField::VectorGPR, 2);

        GcnInst vsub = Make("V_SUB_F32", Encoding::VOP2, InstCategory::VectorALU);
        Src(vsub, 0, OperandField::VectorGPR, 0);
        Src(vsub, 1, OperandField::VectorGPR, 1);
        Dst(vsub, 0, OperandField::VectorGPR, 2);

        // [0] cmp, [1] saveexec, [2] cbranch_execz +2 (to [5]=else_hdr),
        // [3] vadd, [4] s_branch +3 (to [8]=merge),
        // [5] xor_exec, [6] cbranch_execz +1 (to [8]=merge),
        // [7] vsub, [8] or_exec, [9] exp, [10] end
        check({cmp, make_saveexec(4, OperandField::VccLo, 0), make_branch("S_CBRANCH_EXECZ", 2),
               vadd, make_branch("S_BRANCH", 3), make_xor_exec(4),
               make_branch("S_CBRANCH_EXECZ", 1), vsub, make_or_exec(4), make_exp(0, 0xF, 1), end},
              /*expect_wave64=*/false, 0, 1, 0, false, "structured_exec if/else");
    }

    // 3. Nested if/else inside if.
    {
        GcnInst cmp1 = Make("V_CMP_LT_F32", Encoding::VOPC, InstCategory::VectorALU);
        Src(cmp1, 0, OperandField::VectorGPR, 0);
        Src(cmp1, 1, OperandField::VectorGPR, 1);
        Dst(cmp1, 0, OperandField::VccLo, 0, ScalarType::Uint64);

        GcnInst cmp2 = Make("V_CMP_GT_F32", Encoding::VOPC, InstCategory::VectorALU);
        Src(cmp2, 0, OperandField::VectorGPR, 0);
        Src(cmp2, 1, OperandField::VectorGPR, 3);
        Dst(cmp2, 0, OperandField::ScalarGPR, 2, ScalarType::Uint64);

        GcnInst vadd = Make("V_ADD_F32", Encoding::VOP2, InstCategory::VectorALU);
        Src(vadd, 0, OperandField::VectorGPR, 0);
        Src(vadd, 1, OperandField::VectorGPR, 1);
        Dst(vadd, 0, OperandField::VectorGPR, 2);

        GcnInst vsub = Make("V_SUB_F32", Encoding::VOP2, InstCategory::VectorALU);
        Src(vsub, 0, OperandField::VectorGPR, 0);
        Src(vsub, 1, OperandField::VectorGPR, 1);
        Dst(vsub, 0, OperandField::VectorGPR, 2);

        // [0] cmp1, [1] saveexec s4, [2] cbranch_execz +9 (to [12]),
        // [3] cmp2, [4] saveexec s6, [5] cbranch_execz +2 (to [8]),
        // [6] vadd, [7] s_branch +3 (to [11]),
        // [8] xor_exec s6, [9] cbranch_execz +1 (to [11]),
        // [10] vsub, [11] or_exec s6, [12] or_exec s4, [13] exp, [14] end
        check({cmp1, make_saveexec(4, OperandField::VccLo, 0), make_branch("S_CBRANCH_EXECZ", 9),
               cmp2, make_saveexec(6, OperandField::ScalarGPR, 2), make_branch("S_CBRANCH_EXECZ", 2),
               vadd, make_branch("S_BRANCH", 3), make_xor_exec(6),
               make_branch("S_CBRANCH_EXECZ", 1), vsub, make_or_exec(6), make_or_exec(4),
               make_exp(0, 0xF, 1), end},
              /*expect_wave64=*/false, 1, 1, 0, false, "structured_exec nested if/else");
    }

    // 4. Early discard / Demote (B1c): V_CMPX_LT_F32 + S_CBRANCH_EXECZ kill_block.
    {
        GcnInst cmpx = Make("V_CMPX_LT_F32", Encoding::VOPC, InstCategory::VectorALU);
        Src(cmpx, 0, OperandField::VectorGPR, 0);
        Src(cmpx, 1, OperandField::VectorGPR, 1);

        // [0] cmpx, [1] cbranch_execz +2 (to [4]=kill), [2] exp mrt0, [3] end,
        // [4] exp null, [5] end
        check({cmpx, make_branch("S_CBRANCH_EXECZ", 2), make_exp(0, 0xF, 1), end,
               make_exp(9, 0x0, 1), end},
              /*expect_wave64=*/false, 0, 0, 1, true, "structured_exec early demote");
    }

    // 5. Negative: live-out SGPR inside then -> rejected.
    {
        GcnInst cmp = Make("V_CMP_LT_F32", Encoding::VOPC, InstCategory::VectorALU);
        Src(cmp, 0, OperandField::VectorGPR, 0);
        Src(cmp, 1, OperandField::VectorGPR, 1);
        Dst(cmp, 0, OperandField::VccLo, 0, ScalarType::Uint64);

        GcnInst smov = Make("S_MOV_B32", Encoding::SOP1, InstCategory::ScalarALU);
        Src(smov, 0, OperandField::SignedConstIntPos, 129);
        Dst(smov, 0, OperandField::ScalarGPR, 10);

        GcnInst sadd = Make("S_ADD_I32", Encoding::SOP2, InstCategory::ScalarALU);
        Src(sadd, 0, OperandField::ScalarGPR, 10);
        Src(sadd, 1, OperandField::SignedConstIntPos, 129);
        Dst(sadd, 0, OperandField::ScalarGPR, 11);

        const auto stats = check(
            {cmp, make_saveexec(4, OperandField::VccLo, 0), make_branch("S_CBRANCH_EXECZ", 1),
             smov, make_or_exec(4), sadd, make_exp(0, 0xF, 1), end},
            /*expect_wave64=*/true, 0, 0, 0, false, "structured_exec neg live-out SGPR");
        ExpectEq(stats.rejected_live_out_sgpr, 1u, "neg live-out SGPR reason");
    }

    // 6. Negative: V_READFIRSTLANE_B32 inside then -> rejected.
    {
        GcnInst cmp = Make("V_CMP_LT_F32", Encoding::VOPC, InstCategory::VectorALU);
        Src(cmp, 0, OperandField::VectorGPR, 0);
        Src(cmp, 1, OperandField::VectorGPR, 1);
        Dst(cmp, 0, OperandField::VccLo, 0, ScalarType::Uint64);

        GcnInst rfl = Make("V_READFIRSTLANE_B32", Encoding::VOP1, InstCategory::VectorALU);
        Src(rfl, 0, OperandField::VectorGPR, 0);
        Dst(rfl, 0, OperandField::ScalarGPR, 10);

        const auto stats = check(
            {cmp, make_saveexec(4, OperandField::VccLo, 0), make_branch("S_CBRANCH_EXECZ", 1),
             rfl, make_or_exec(4), make_exp(0, 0xF, 1), end},
            /*expect_wave64=*/true, 0, 0, 0, false, "structured_exec neg V_READFIRSTLANE");
        ExpectEq(stats.rejected_cross_lane, 1u, "neg V_READFIRSTLANE reason");
    }

    // 7. Negative: V_ADD_I32 (carry) inside then -> rejected.
    {
        GcnInst cmp = Make("V_CMP_LT_F32", Encoding::VOPC, InstCategory::VectorALU);
        Src(cmp, 0, OperandField::VectorGPR, 0);
        Src(cmp, 1, OperandField::VectorGPR, 1);
        Dst(cmp, 0, OperandField::VccLo, 0, ScalarType::Uint64);

        GcnInst add = Make("V_ADD_I32", Encoding::VOP2, InstCategory::VectorALU);
        Src(add, 0, OperandField::VectorGPR, 0);
        Src(add, 1, OperandField::VectorGPR, 1);
        Dst(add, 0, OperandField::VectorGPR, 2);
        Dst(add, 1, OperandField::VccLo, 0, ScalarType::Uint64);

        const auto stats = check(
            {cmp, make_saveexec(4, OperandField::VccLo, 0), make_branch("S_CBRANCH_EXECZ", 1),
             add, make_or_exec(4), make_exp(0, 0xF, 1), end},
            /*expect_wave64=*/true, 0, 0, 0, false, "structured_exec neg V_ADD_I32 carry");
        ExpectEq(stats.rejected_cross_lane, 1u, "neg V_ADD_I32 carry reason");
    }

    // 8. Negative: S_WQM_B64 + implicit-LOD IMAGE_SAMPLE inside then -> rejected.
    {
        GcnInst cmp = Make("V_CMP_LT_F32", Encoding::VOPC, InstCategory::VectorALU);
        Src(cmp, 0, OperandField::VectorGPR, 0);
        Src(cmp, 1, OperandField::VectorGPR, 1);
        Dst(cmp, 0, OperandField::VccLo, 0, ScalarType::Uint64);

        GcnInst wqm = Make("S_WQM_B64", Encoding::SOP1, InstCategory::ScalarALU);
        Src(wqm, 0, OperandField::ScalarGPR, 6, ScalarType::Uint64);
        Dst(wqm, 0, OperandField::ScalarGPR, 8, ScalarType::Uint64);

        GcnInst sample = Make("IMAGE_SAMPLE", Encoding::MIMG, InstCategory::VectorMemory);
        sample.control.mimg.dmask = 0xF;
        Src(sample, 0, OperandField::VectorGPR, 0);
        Src(sample, 2, OperandField::ScalarGPR, 1);
        Src(sample, 3, OperandField::ScalarGPR, 3);
        Dst(sample, 0, OperandField::VectorGPR, 2);

        const auto stats = check(
            {cmp, make_saveexec(20, OperandField::VccLo, 0), make_branch("S_CBRANCH_EXECZ", 2),
             wqm, sample, make_or_exec(20), make_exp(0, 0xF, 1), end},
            /*expect_wave64=*/true, 0, 0, 0, false, "structured_exec neg S_WQM+IMAGE_SAMPLE");
        ExpectEq(stats.rejected_wqm_sample, 1u, "neg S_WQM+IMAGE_SAMPLE reason");
    }
}

void TestStructuredExecLoopAndSelectiveWave32() {
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    const auto make_branch = [](const char* name, s16 simm16) {
        GcnInst br = Make(name, Encoding::SOPP, InstCategory::FlowControl);
        br.control.sopp.simm = static_cast<u16>(simm16);
        br.length = 4;
        return br;
    };
    const auto make_save_exec_mov = [](u32 s_save) {
        GcnInst inst = Make("S_MOV_B64", Encoding::SOP1, InstCategory::ScalarALU);
        Src(inst, 0, OperandField::ExecLo, 0, ScalarType::Uint64);
        Dst(inst, 0, OperandField::ScalarGPR, s_save, ScalarType::Uint64);
        return inst;
    };
    const auto make_or_exec = [](u32 s_save) {
        GcnInst inst = Make("S_OR_B64", Encoding::SOP2, InstCategory::ScalarALU);
        Src(inst, 0, OperandField::ExecLo, 0, ScalarType::Uint64);
        Src(inst, 1, OperandField::ScalarGPR, s_save, ScalarType::Uint64);
        Dst(inst, 0, OperandField::ExecLo, 0, ScalarType::Uint64);
        return inst;
    };
    const auto make_exp = [](u32 target, u32 en, u32 vm) {
        GcnInst exp = Make("EXP", Encoding::EXP, InstCategory::Export);
        exp.control.exp.target = target;
        exp.control.exp.en = en;
        exp.control.exp.done = 1;
        exp.control.exp.vm = vm;
        Src(exp, 0, OperandField::VectorGPR, 2);
        Src(exp, 1, OperandField::VectorGPR, 2);
        Src(exp, 2, OperandField::VectorGPR, 2);
        Src(exp, 3, OperandField::VectorGPR, 2);
        return exp;
    };

    const auto check_loop = [&](std::vector<GcnInst> insts, bool expect_wave64,
                                u32 expect_loops, std::string_view label) -> Cfg::ExecLiftStats {
        for (GcnInst& inst : insts) {
            if (inst.length == 0) {
                inst.length = 4;
            }
        }
        const auto raw_flow = BuildGcnFlowInsts(insts);
        const auto flow_insts = CoreAbi::ToCfgFlowInsts(raw_flow);
        Cfg::Program cfg;
        Cfg::BuildError cfg_error;
        Expect(Cfg::Build(flow_insts, cfg, &cfg_error),
               std::string(label) + ": Cfg::Build: " + cfg_error.message);
        Cfg::AnalyzeExec(flow_insts, cfg);
        Cfg::Dominators dominators;
        Expect(Cfg::ComputeDominators(cfg, dominators),
               std::string(label) + ": ComputeDominators");
        Cfg::LoopInfo loops;
        Expect(Cfg::FindLoops(cfg, dominators, loops), std::string(label) + ": FindLoops");
        Cfg::Tree tree;
        Expect(Cfg::Structure(cfg, dominators, loops, tree), std::string(label) + ": Structure");
        Cfg::ExecLiftInfo exec_lifts;
        Cfg::ExecLiftStats stats;
        static const Ir::RegisterModel gcn_model = CoreAbi::ToRegisterModel(Ir::GcnAbiRegisterModel());
        Cfg::LiftStructuredExec(flow_insts, cfg, dominators, loops, tree, exec_lifts, &stats,
                                 /*lift_ifs=*/true, /*lift_loops=*/true, &gcn_model);
        ExpectEq(stats.loop_lifted, expect_loops, std::string(label) + ": loop_lifted");

        Ps4Abi::CfgState abi_cfg;
        Expect(abi_cfg.Build(raw_flow), std::string(label) + ": abi cfg");
        abi_cfg.AnalyzeExec(raw_flow);
        Expect(abi_cfg.ComputeDominators(), std::string(label) + ": abi dom");
        Expect(abi_cfg.FindLoops(), std::string(label) + ": abi loops");
        Expect(abi_cfg.Structure(), std::string(label) + ": abi structure");
        abi_cfg.LiftExec(raw_flow, Ir::GcnAbiRegisterModel(), true, true, nullptr);

        Ps4Abi::IrProgram abi_ir;
        Ir::BuildError ir_error;
        Expect(Ir::BuildIr(insts, abi_cfg, abi_ir, &ir_error, true),
               std::string(label) + ": BuildIr: " + ir_error.message);
        abi_ir.EliminateLocalBallots();
        const Plan::Plan plan = GcnV2::Plan::BuildPlan(abi_ir);
        const bool req_w64 = GcnV2::RequiresWave64(abi_ir, plan, Spirv::Stage::Fragment);
        ExpectEq(req_w64 ? 1 : 0, expect_wave64 ? 1 : 0,
                 std::string(label) + ": RequiresWave64");

        for (const u32 sg_size : {64u, 32u}) {
            std::vector<u32> words;
            Spirv::Error error;
            const bool ok =
                GcnV2::Spirv::Generate(abi_ir, abi_cfg, plan, Spirv::Stage::Fragment, words,
                                       &error, nullptr, sg_size);
            Expect(ok, std::string(label) + " sg=" + std::to_string(sg_size) + ": SPIR-V ok (" +
                           error.reason + ")");
            if (ok) {
                Expect(Validate(words),
                       std::string(label) + " sg=" + std::to_string(sg_size) + ": spirv-val");
            }
        }
        return stats;
    };

    GcnInst cmp_lt = Make("V_CMP_LT_F32", Encoding::VOPC, InstCategory::VectorALU);
    Src(cmp_lt, 0, OperandField::VectorGPR, 0);
    Src(cmp_lt, 1, OperandField::VectorGPR, 1);
    Dst(cmp_lt, 0, OperandField::VccLo, 0, ScalarType::Uint64);

    GcnInst vadd = Make("V_ADD_F32", Encoding::VOP2, InstCategory::VectorALU);
    Src(vadd, 0, OperandField::VectorGPR, 2);
    Src(vadd, 1, OperandField::VectorGPR, 0);
    Dst(vadd, 0, OperandField::VectorGPR, 2);

    // 1. Positive: canonical divergent loop with S_ANDN2_B64 + S_CBRANCH_EXECZ exit.
    {
        GcnInst andn2 = Make("S_ANDN2_B64", Encoding::SOP2, InstCategory::ScalarALU);
        Src(andn2, 0, OperandField::ExecLo, 0, ScalarType::Uint64);
        Src(andn2, 1, OperandField::VccLo, 0, ScalarType::Uint64);
        Dst(andn2, 0, OperandField::ExecLo, 0, ScalarType::Uint64);

        // 0: s_mov s[4:5], exec
        // 1 (header): cmp_lt; 2: s_andn2; 3: s_cbranch_execz +2 (to 6); 4: vadd; 5: s_branch -5 (to 1)
        // 6 (merge): s_or exec, exec, s[4:5]; 7: exp; 8: end
        const auto stats = check_loop(
            {make_save_exec_mov(4), cmp_lt, andn2, make_branch("S_CBRANCH_EXECZ", 2), vadd,
             make_branch("S_BRANCH", -5), make_or_exec(4), make_exp(0, 0xF, 1), end},
            /*expect_wave64=*/false, 1, "structured_exec_loop andn2+execz");
        ExpectEq(stats.loop_candidates, 1u, "loop_candidates andn2+execz");
    }

    // 2. Positive: do-while divergent loop with S_AND_B64 + S_CBRANCH_EXECNZ backedge.
    {
        GcnInst and_exec = Make("S_AND_B64", Encoding::SOP2, InstCategory::ScalarALU);
        Src(and_exec, 0, OperandField::ExecLo, 0, ScalarType::Uint64);
        Src(and_exec, 1, OperandField::VccLo, 0, ScalarType::Uint64);
        Dst(and_exec, 0, OperandField::ExecLo, 0, ScalarType::Uint64);

        // 0: s_mov s[4:5], exec
        // 1 (header): vadd; 2: cmp_lt; 3: s_and_b64; 4: s_cbranch_execnz -4 (to 1)
        // 5 (merge): s_or exec, exec, s[4:5]; 6: exp; 7: end
        const auto stats = check_loop(
            {make_save_exec_mov(4), vadd, cmp_lt, and_exec, make_branch("S_CBRANCH_EXECNZ", -4),
             make_or_exec(4), make_exp(0, 0xF, 1), end},
            /*expect_wave64=*/false, 1, "structured_exec_loop and+execnz");
        ExpectEq(stats.loop_candidates, 1u, "loop_candidates and+execnz");
    }

    // 3. Positive: V_CMPX_LT_F32 + S_CBRANCH_EXECZ exit.
    {
        GcnInst cmpx = Make("V_CMPX_LT_F32", Encoding::VOPC, InstCategory::VectorALU);
        Src(cmpx, 0, OperandField::VectorGPR, 0);
        Src(cmpx, 1, OperandField::VectorGPR, 1);
        Dst(cmpx, 0, OperandField::ExecLo, 0, ScalarType::Uint64);

        const auto stats = check_loop(
            {make_save_exec_mov(4), cmpx, make_branch("S_CBRANCH_EXECZ", 2), vadd,
             make_branch("S_BRANCH", -4), make_or_exec(4), make_exp(0, 0xF, 1), end},
            /*expect_wave64=*/false, 1, "structured_exec_loop cmpx+execz");
        ExpectEq(stats.loop_candidates, 1u, "loop_candidates cmpx+execz");
    }

    // 4. Negative: cross-lane V_READFIRSTLANE_B32 inside loop -> rejected, stays Wave64.
    {
        GcnInst andn2 = Make("S_ANDN2_B64", Encoding::SOP2, InstCategory::ScalarALU);
        Src(andn2, 0, OperandField::ExecLo, 0, ScalarType::Uint64);
        Src(andn2, 1, OperandField::VccLo, 0, ScalarType::Uint64);
        Dst(andn2, 0, OperandField::ExecLo, 0, ScalarType::Uint64);

        GcnInst rfl = Make("V_READFIRSTLANE_B32", Encoding::VOP1, InstCategory::VectorALU);
        Src(rfl, 0, OperandField::VectorGPR, 0);
        Dst(rfl, 0, OperandField::ScalarGPR, 10);

        const auto stats = check_loop(
            {make_save_exec_mov(4), cmp_lt, andn2, make_branch("S_CBRANCH_EXECZ", 2), rfl,
             make_branch("S_BRANCH", -5), make_or_exec(4), make_exp(0, 0xF, 1), end},
            /*expect_wave64=*/true, 0, "structured_exec_loop neg cross-lane");
        ExpectEq(stats.rejected_cross_lane, 1u, "loop neg cross-lane reason");
    }

    // 5. Selective Wave32: cheap uniform PS stays Wave64, multi-MRT PS goes Wave32.
    {
        setenv("BB_V2_AUTO_WAVE32_SELECTIVE", "1", 1);
        const std::vector<GcnInst> cheap_ps{vadd, make_exp(0, 0xF, 1), end};
        Ps4Abi::IrProgram ir_cheap;
        Ir::BuildError err;
        Expect(Ir::BuildFromInstructions(cheap_ps, ir_cheap, &err), "selective cheap BuildIr");
        const Plan::Plan plan_cheap = GcnV2::Plan::BuildPlan(ir_cheap);
        Expect(GcnV2::RequiresWave64(ir_cheap, plan_cheap, Spirv::Stage::Fragment),
               "selective cheap PS stays Wave64");

        const std::vector<GcnInst> mrt_ps{
            vadd,
            make_exp(0, 0xF, 1),
            make_exp(1, 0xF, 1),
            make_exp(2, 0xF, 1),
            make_exp(3, 0xF, 1),
            end,
        };
        Ps4Abi::IrProgram ir_mrt;
        Expect(Ir::BuildFromInstructions(mrt_ps, ir_mrt, &err), "selective mrt BuildIr");
        const Plan::Plan plan_mrt = GcnV2::Plan::BuildPlan(ir_mrt);
        Expect(!GcnV2::RequiresWave64(ir_mrt, plan_mrt, Spirv::Stage::Fragment),
               "selective 4-MRT PS goes Wave32");
        unsetenv("BB_V2_AUTO_WAVE32_SELECTIVE");
    }
}

void TestFrontEndCacheAndTranslateOptions() {
    constexpr u32 EndPgm = 0xBF810000u;
    constexpr u32 CvtU32F32 = 7; // VOP1
    const auto vintrp = [](u32 opcode, u32 vsrc0, u32 vdst) {
        return (0x32u << 26) | (opcode << 16) | (vsrc0 & 0xFFu) | ((vdst & 0xFFu) << 18);
    };
    const auto vop1 = [](u32 opcode, u32 src0, u32 vdst) {
        return (0x3Fu << 25) | (opcode << 9) | (src0 & 0x1FFu) | ((vdst & 0xFFu) << 17);
    };
    const auto vgpr = [](u32 reg) { return 0x100u | (reg & 0xFFu); };
    const std::vector<u32> code{vintrp(1, 0, 4), vop1(CvtU32F32, vgpr(4), 5), EndPgm};

    Spirv::FragmentStageInfo frag_fix;
    frag_fix.num_inputs = 1;
    frag_fix.inputs[0].location = 0;
    frag_fix.persp_center = true;
    frag_fix.integer_interpolation_fix = true;

    Spirv::FragmentStageInfo frag_nofix = frag_fix;
    frag_nofix.integer_interpolation_fix = false;

    TranslateOptions opt_fix{};
    opt_fix.subgroup_size = 64;
    opt_fix.fragment = &frag_fix;
    opt_fix.program_hash = 0x1122334455667788ull;

    TranslateOptions opt_nofix = opt_fix;
    opt_nofix.fragment = &frag_nofix;

    TranslateOptions opt_w32 = opt_nofix;
    opt_w32.subgroup_size = 32;

    // 1. With BB_V2_FRONTEND_CACHE=1 (default): BuildProgramPlan misses once, subsequent
    //    Translate calls with different specializations hit the cached FrontEnd without
    //    re-running Decode/CFG/IR/Plan, and ApplyIntegerInterpolationFix does not mutate
    //    the shared FrontEnd::ir.
    setenv("BB_V2_FRONTEND_CACHE", "1", 1);
    ResetFrontEndCache();
    Expect(FrontEndCacheEnabled(), "FrontEnd cache: enabled when BB_V2_FRONTEND_CACHE=1");

    Plan::Plan plan_cached;
    std::string reason;
    std::string detail;
    bool plan_req_w64 = true;
    const bool plan_ok = BuildProgramPlan(code, plan_cached, reason, detail,
                                          Spirv::Stage::Fragment, &plan_req_w64);
    Expect(plan_ok, "FrontEnd cache: BuildProgramPlan succeeds");
    Expect(!plan_req_w64, "FrontEnd cache: simple VINTRP program is Wave32-eligible");

    const FrontEndCacheStats after_plan = GetFrontEndCacheStats();
    ExpectEq(after_plan.misses, 1, "FrontEnd cache: 1 miss after BuildProgramPlan");
    ExpectEq(after_plan.hits, 0, "FrontEnd cache: 0 hits after first BuildProgramPlan");
    ExpectEq(after_plan.entries, 1, "FrontEnd cache: 1 cached entry");

    const Translation cached_fix = Translate(code, Spirv::Stage::Fragment, opt_fix);
    const FrontEndCacheStats after_t1 = GetFrontEndCacheStats();
    Expect(cached_fix.ok, "FrontEnd cache: Translate(fix=true) succeeds");
    ExpectEq(after_t1.misses, 1, "FrontEnd cache: misses unchanged on Translate hit");
    ExpectEq(after_t1.hits, 1, "FrontEnd cache: 1 hit after BuildProgramPlan -> Translate");

    const Translation cached_nofix = Translate(code, Spirv::Stage::Fragment, opt_nofix);
    const Translation cached_w32 = Translate(code, Spirv::Stage::Fragment, opt_w32);
    const FrontEndCacheStats after_t3 = GetFrontEndCacheStats();
    Expect(cached_nofix.ok && cached_w32.ok,
           "FrontEnd cache: subsequent specializations succeed");
    ExpectEq(after_t3.misses, 1, "FrontEnd cache: still 1 miss across 3 specializations");
    ExpectEq(after_t3.hits, 3, "FrontEnd cache: 3 hits across 3 specializations");
    ExpectEq(u64(CountOpcode(cached_fix.spirv, spv::Op::OpFMul)), 1,
             "FrontEnd cache: fix=true specialization has OpFMul scale");
    ExpectEq(u64(CountOpcode(cached_nofix.spirv, spv::Op::OpFMul)), 0,
             "FrontEnd cache: fix=false specialization after fix=true has unmutated IR (0 OpFMul)");

    // 2. With BB_V2_FRONTEND_CACHE=0: instant rollback, 0 cache hits, and bitwise-identical
    //    SPIR-V & RequiresWave64 across all specializations.
    setenv("BB_V2_FRONTEND_CACHE", "0", 1);
    ResetFrontEndCache();
    Expect(!FrontEndCacheEnabled(), "FrontEnd cache: disabled when BB_V2_FRONTEND_CACHE=0");

    Plan::Plan plan_uncached;
    bool uncached_req_w64 = true;
    Expect(BuildProgramPlan(code, plan_uncached, reason, detail, Spirv::Stage::Fragment,
                            &uncached_req_w64),
           "FrontEnd cache off: BuildProgramPlan succeeds");
    Expect(!uncached_req_w64, "FrontEnd cache off: simple VINTRP program is Wave32-eligible");
    Expect(plan_req_w64 == uncached_req_w64,
           "FrontEnd cache: cached and uncached RequiresWave64 agree");
    const Translation uncached_fix = Translate(code, Spirv::Stage::Fragment, opt_fix);
    const Translation uncached_nofix = Translate(code, Spirv::Stage::Fragment, opt_nofix);
    const Translation uncached_w32 = Translate(code, Spirv::Stage::Fragment, opt_w32);
    const FrontEndCacheStats stats_off = GetFrontEndCacheStats();
    ExpectEq(stats_off.hits, 0, "FrontEnd cache off: 0 hits");
    ExpectEq(stats_off.misses, 4, "FrontEnd cache off: 4 uncached builds");
    ExpectEq(stats_off.entries, 0, "FrontEnd cache off: 0 entries stored");

    Expect(cached_fix.spirv == uncached_fix.spirv &&
               cached_fix.requires_wave64 == uncached_fix.requires_wave64,
           "FrontEnd cache: bitwise-identical SPIR-V and requires_wave64 for fix=true");
    Expect(cached_nofix.spirv == uncached_nofix.spirv &&
               cached_nofix.requires_wave64 == uncached_nofix.requires_wave64,
           "FrontEnd cache: bitwise-identical SPIR-V and requires_wave64 for fix=false");
    Expect(cached_w32.spirv == uncached_w32.spirv &&
               cached_w32.requires_wave64 == uncached_w32.requires_wave64,
           "FrontEnd cache: bitwise-identical SPIR-V and requires_wave64 for subgroup_size=32");

    // 3. The bounded LRU: the 4097th distinct program evicts the least recently used entry, and
    //    touching an entry protects it from that eviction.
    setenv("BB_V2_FRONTEND_CACHE", "1", 1);
    ResetFrontEndCache();
    constexpr u32 kFrontEndMaxEntries = 4096; // FrontEndCache::MaxEntries
    const auto make_distinct = [&](u32 id) {
        return std::array<u32, 2>{vop1(CvtU32F32, vgpr(id & 0xFFu), (id >> 8) & 0xFFu), EndPgm};
    };
    bool filled = true;
    for (u32 i = 0; i < kFrontEndMaxEntries; ++i) {
        const auto words = make_distinct(i);
        const std::shared_ptr<const FrontEnd> fe = AcquireFrontEnd(words);
        if (!fe->ok) {
            filled = false;
            break;
        }
    }
    Expect(filled, "FrontEnd cache LRU: 4096 distinct programs cached");
    FrontEndCacheStats lru_stats = GetFrontEndCacheStats();
    ExpectEq(lru_stats.entries, kFrontEndMaxEntries,
             "FrontEnd cache LRU: entries reach MaxEntries");
    {
        const auto words = make_distinct(0);
        (void)AcquireFrontEnd(words);
    }
    ExpectEq(GetFrontEndCacheStats().hits, 1, "FrontEnd cache LRU: touching the oldest entry hits");
    {
        const auto words = make_distinct(kFrontEndMaxEntries); // the 4097th distinct program
        (void)AcquireFrontEnd(words);
    }
    lru_stats = GetFrontEndCacheStats();
    ExpectEq(lru_stats.entries, kFrontEndMaxEntries,
             "FrontEnd cache LRU: eviction keeps the entry bound");
    {
        const auto words = make_distinct(0);
        (void)AcquireFrontEnd(words);
    }
    ExpectEq(GetFrontEndCacheStats().hits, 2,
             "FrontEnd cache LRU: the recently touched entry survived eviction");
    {
        const auto words = make_distinct(1);
        (void)AcquireFrontEnd(words);
    }
    lru_stats = GetFrontEndCacheStats();
    ExpectEq(lru_stats.misses, kFrontEndMaxEntries + 2,
             "FrontEnd cache LRU: the least recently used entry was evicted");

    // 4. Concurrent acquisition and translation: one entry per distinct program, every caller
    //    gets a complete FrontEnd, and hits + misses account for every acquisition.
    ResetFrontEndCache();
    constexpr u32 kThreads = 4;
    constexpr u32 kIterations = 50;
    constexpr u32 kConcurrentCodes = 4;
    std::atomic<u32> acquired{0};
    std::atomic<u32> translated{0};
    std::atomic<u32> failed{0};
    TranslateOptions opt_concurrent{};
    opt_concurrent.subgroup_size = 64;
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (u32 t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t] {
            for (u32 i = 0; i < kIterations; ++i) {
                const auto words = make_distinct((t + i) % kConcurrentCodes);
                const std::shared_ptr<const FrontEnd> fe = AcquireFrontEnd(words);
                if (!fe->ok) {
                    failed.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                acquired.fetch_add(1, std::memory_order_relaxed);
                if ((i & 1) == 0) {
                    const Translation out =
                        Translate(words, Spirv::Stage::Fragment, opt_concurrent);
                    if (!out.ok) {
                        failed.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }
                    translated.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }
    for (std::thread& thread : threads) {
        thread.join();
    }
    ExpectEq(failed.load(), 0, "FrontEnd cache concurrency: no failed acquisition or translation");
    ExpectEq(acquired.load(), kThreads * kIterations,
             "FrontEnd cache concurrency: every acquisition returned a program");
    ExpectEq(translated.load(), (kThreads * kIterations) / 2,
             "FrontEnd cache concurrency: every Translate succeeded");
    const FrontEndCacheStats concurrent = GetFrontEndCacheStats();
    ExpectEq(concurrent.entries, kConcurrentCodes,
             "FrontEnd cache concurrency: one entry per distinct program");
    // Translate also acquires the FrontEnd, so every explicit acquisition and every successful
    // Translate (each of which takes the same cached entry) counts exactly once.
    ExpectEq(concurrent.hits + concurrent.misses, kThreads * kIterations + translated.load(),
             "FrontEnd cache concurrency: one hit or miss per acquisition");
    Expect(concurrent.misses >= kConcurrentCodes &&
               concurrent.misses <= kThreads * kConcurrentCodes,
           "FrontEnd cache concurrency: a bounded number of builds");

    // 5. Translate resolves V# formats on its own copy: the cached FrontEnd plan stays
    //    unresolved, so a later draw without a fetcher is still refused with buffer_form.
    ResetFrontEndCache();
    constexpr u32 BufferLoadFormatXyzw = 0xE00C0000u; // MUBUF, opcode 3, offset 0
    const u32 mubuf_hi = (4u << 8) | (4u << 16) | (8u << 24); // vdata v4, V# s4:7, soffset s8
    const std::array<u32, 3> format_code{BufferLoadFormatXyzw, mubuf_hi, EndPgm};
    const Gcn::Buffer sharp = FormatSharp(14, 7); // 32_32_32_32 float
    const Plan::BufferFormatFetcher fetch = [&sharp](const Plan::Resource&, Gcn::Buffer& out) {
        out = sharp;
        return true;
    };
    TranslateOptions opt_formats{};
    opt_formats.subgroup_size = 64;
    opt_formats.formats = &fetch;
    const Translation with_format = Translate(format_code, Spirv::Stage::Fragment, opt_formats);
    Expect(with_format.ok,
           "FrontEnd cache: formatted buffer translation with a fetcher succeeds");
    if (with_format.ok) {
        Expect(Validate(with_format.spirv),
               "FrontEnd cache: formatted buffer module validates");
    }
    ExpectEq(GetFrontEndCacheStats().entries, 1,
             "FrontEnd cache: the formatted program is cached");
    const Translation without_format =
        Translate(format_code, Spirv::Stage::Fragment, TranslateOptions{});
    Expect(!without_format.ok && without_format.reason == "buffer_form",
           "FrontEnd cache: ResolveBufferFormats does not mutate the shared FrontEnd plan");

    unsetenv("BB_V2_FRONTEND_CACHE");
    ResetFrontEndCache();
}

void TestDeterministicOutput() {
    // The translator's output is a cache identity: two runs (and two threads, and two task
    // orders) must produce the same SPIR-V bytes for the same program and stage state, or a
    // content-addressed cache and an ISA A/B compare different modules. Fixed GCN programs: a
    // straight buffer store, a loop with a store (two blocks and a back edge), and an
    // interpolated fragment store (VINTRP + buffer store).
    const std::array<u32, 3> straight{0xE0701000u, 0x80010100u, 0xBF810000u};
    const std::array<u32, 5> loop_store{0xBF060000u, 0xE0701000u, 0x80010100u, 0xBF85FFFDu,
                                        0xBF810000u};
    const std::array<u32, 4> interp_store{0xC8110000u, 0xE0701000u, 0x80010100u, 0xBF810000u};
    const std::span<const u32> straight_code{straight};
    const std::span<const u32> loop_code{loop_store};
    const std::span<const u32> interp_code{interp_store};

    Spirv::FragmentStageInfo fragment{};
    fragment.persp_center = true;
    fragment.barycentrics = Spirv::BarycentricMode::Amd;
    fragment.num_inputs = 1; // the interpolated program reads slot 0
    fragment.inputs[0].location = 0;

    constexpr u32 kPrograms = 3;
    const auto translate = [&](u32 which) {
        TranslateOptions options{};
        options.subgroup_size = 64;
        std::span<const u32> code = straight_code;
        if (which == 1) {
            code = loop_code;
        } else if (which == 2) {
            code = interp_code;
            options.fragment = &fragment;
        }
        return Translate(code, Spirv::Stage::Fragment, options);
    };

    std::array<std::vector<u32>, kPrograms> baseline;
    ResetFrontEndCache();
    for (u32 i = 0; i < kPrograms; ++i) {
        const Translation out = translate(i);
        Expect(out.ok, "determinism: the fixed program translates: " + out.reason);
        if (!out.ok) {
            return;
        }
        baseline[i] = out.spirv;
    }

    // A different task order with a cold front-end cache.
    ResetFrontEndCache();
    for (u32 i = kPrograms; i-- > 0;) {
        const Translation out = translate(i);
        Expect(out.ok && out.spirv == baseline[i],
               "determinism: reverse order and a cold cache match the baseline");
    }

    // Four threads translating the set in rotated orders through the shared FrontEnd cache.
    constexpr u32 kThreads = 4;
    std::array<bool, kThreads> ok{};
    std::array<std::thread, kThreads> workers;
    ResetFrontEndCache();
    for (u32 t = 0; t < kThreads; ++t) {
        workers[t] = std::thread([&, t] {
            bool good = true;
            for (u32 n = 0; n < kPrograms; ++n) {
                const u32 i = (t + n) % kPrograms;
                const Translation out = translate(i);
                good = good && out.ok && out.spirv == baseline[i];
            }
            ok[t] = good;
        });
    }
    for (std::thread& worker : workers) {
        worker.join();
    }
    for (u32 t = 0; t < kThreads; ++t) {
        Expect(ok[t], "determinism: concurrent translation matches the baseline");
    }

    // The cache entry is written raw (SerializeShaderV2Module): its bytes must not depend on the
    // stack's padding. Two motion plans with the same values and different padding bytes must
    // serialize identically; before the fix the copy assignment carried the holes over.
    Shader::Info info{};
    info.pgm_hash = 0x1122334455667788ull;
    const std::vector<u32> spirv{0x07230203u, 0x00010600u, 0u, 1u, 0u};
    Vulkan::ShaderV2::FragmentInterface interp{};
    // Poison every byte, the padding holes included, the way a reused stack slot would leave
    // them. bit_cast (not memset) because the struct has NSDMIs and a raw memory write would
    // warn; it still copies the holes.
    const auto poisoned_plan = [](u8 fill) {
        std::array<u8, sizeof(GcnV2::Plan::MotionPlan)> raw{};
        raw.fill(fill);
        return std::bit_cast<GcnV2::Plan::MotionPlan>(raw);
    };
    GcnV2::Plan::MotionPlan motion_a = poisoned_plan(0x11);
    GcnV2::Plan::MotionPlan motion_b = poisoned_plan(0x77);
    const auto fill = [](GcnV2::Plan::MotionPlan& motion) {
        motion.camera_layout = GcnV2::Plan::CameraLayout::ViewProjection4x4;
        motion.camera_slot = 3;
        motion.camera_offset = 64;
        motion.projection_slot = 2;
        motion.projection_offset = 32;
        motion.has_bone_palette = true;
        motion.bone_slot = 4;
        motion.bone_offset = 128;
        motion.bone_stride = 48;
        motion.has_instance_matrix = true;
        motion.instance_slot = 5;
        motion.instance_offset = 256;
        motion.instance_stride = 64;
        motion.instance_4x4 = true;
        motion.has_procedural_vertex_offset = true;
    };
    fill(motion_a);
    fill(motion_b);
    const auto bytes_a = Vulkan::PipelineStore::SerializeShaderV2Module(
        info, 0, 0x42, spirv, {}, interp, motion_a, false, false, {}, false, 0, false);
    const auto bytes_b = Vulkan::PipelineStore::SerializeShaderV2Module(
        info, 0, 0x42, spirv, {}, interp, motion_b, false, false, {}, false, 0, false);
    Expect(!bytes_a.empty() && bytes_a == bytes_b,
           "determinism: the module bytes ignore the motion plan's padding");
}

void TestReadyUnboundedScalarLoad() {
    // 1. ScalarLoad with offset > 4096 is rejected when allow_unbounded=false, admitted when
    //    allow_unbounded=true (with has_unbounded=true), and compiles to valid SPIR-V in Ready
    //    mode with flat_only=false.
    GcnInst load_static = MakeSmem("S_LOAD_DWORD", 0x10);
    Src(load_static, 0, OperandField::ScalarGPR, 0, ScalarType::Uint64);
    Dst(load_static, 0, OperandField::ScalarGPR, 4);

    GcnInst load_unbounded = MakeSmem("S_LOAD_DWORD", 0x2000);
    Src(load_unbounded, 0, OperandField::ScalarGPR, 0, ScalarType::Uint64);
    Dst(load_unbounded, 0, OperandField::ScalarGPR, 5);

    GcnInst mov = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(mov, 0, OperandField::ScalarGPR, 5);
    Dst(mov, 0, OperandField::VectorGPR, 0);

    GcnInst exp = Make("EXP", Encoding::EXP, InstCategory::Export);
    exp.control.exp.target = 0;
    exp.control.exp.en = 0xF;
    exp.control.exp.done = 1;
    Src(exp, 0, OperandField::VectorGPR, 0);
    Src(exp, 1, OperandField::VectorGPR, 0);
    Src(exp, 2, OperandField::VectorGPR, 0);
    Src(exp, 3, OperandField::VectorGPR, 0);

    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);
    Cfg::Program cfg;
    Cfg::Dominators dominators;
    Cfg::Tree tree;
    Ir::Program ir;
    if (!BuildPipeline({load_static, load_unbounded, mov, exp, end}, cfg, dominators, tree, ir)) {
        return;
    }

    u16 mask = 0;
    std::array<u32, 16> bytes{};
    std::string reason;
    bool has_unbounded = false;
    Expect(!Vulkan::V2Ready::RootSpans(ir, mask, bytes, reason, nullptr, false, false,
                                       &has_unbounded),
           "unbounded ScalarLoad rejected when allow_unbounded=false");
    Expect(reason == "ready_srt_unbounded", "unbounded ScalarLoad refusal reason");

    mask = 0;
    bytes.fill(0);
    reason.clear();
    has_unbounded = false;
    Expect(Vulkan::V2Ready::RootSpans(ir, mask, bytes, reason, nullptr, false, true,
                                      &has_unbounded),
           "unbounded ScalarLoad admitted when allow_unbounded=true");
    Expect(has_unbounded, "unbounded ScalarLoad sets has_unbounded=true");
    Expect((mask & 1u) != 0 && bytes[0] == 0x14u,
           "static root span still recorded alongside unbounded ScalarLoad");

    const Plan::Plan plan = BuildPlanCompat(ir);
    Spirv::ReadyInfo ready{};
    ready.page_shift = 16;
    ready.flat_roots = true;
    ready.flat_only = false; // must be disabled when has_unbounded=true
    ready.dynamic_bda = true;
    ready.page_cache = true;
    std::vector<u32> words;
    Spirv::Error error;
    const bool ok = GenerateSpirvCompat(ir, cfg, dominators, tree, plan, Spirv::Stage::Fragment,
                                        words, &error, nullptr, 64, 0, nullptr, nullptr, 0, false,
                                        false, {}, nullptr, nullptr, false, false, 0, &ready);
    Expect(ok, "unbounded ScalarLoad compiles in Ready mode with flat_only=false");
    std::string validation;
    Expect(ValidateModule(words, validation),
           ("unbounded ScalarLoad SPIR-V validates: " + validation).c_str());
}

void TestTraceLanePhiAndSelect() {
    auto write_lane = [](u32 vdst, u32 sgpr, u32 lane) {
        GcnInst wl = Make("V_WRITELANE_B32", Encoding::VOP3, InstCategory::VectorALU);
        Src(wl, 0, OperandField::ScalarGPR, sgpr);
        Src(wl, 1, OperandField::ConstZero, 0);
        wl.src[1].code = 128 + lane; // inline constant lane
        Dst(wl, 0, OperandField::VectorGPR, vdst);
        return wl;
    };
    auto read_lane = [](u32 sdst, u32 vsrc, u32 lane) {
        GcnInst rl = Make("V_READLANE_B32", Encoding::VOP3, InstCategory::VectorALU);
        Src(rl, 0, OperandField::VectorGPR, vsrc);
        Src(rl, 1, OperandField::ConstZero, 0);
        rl.src[1].code = 128 + lane;
        Dst(rl, 0, OperandField::ScalarGPR, sdst);
        return rl;
    };
    const GcnInst end = Make("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);

    // 1. Branching (Phi) between V_WRITELANE_B32 and V_READLANE_B32.
    {
        std::vector<GcnInst> insts;
        for (u32 i = 0; i < 4; ++i) {
            insts.push_back(write_lane(0, 8 + i, i));
        }
        insts.push_back(Branch("S_CBRANCH_SCC0", 2));
        // Fallthrough block writes a different lane (lane 4), forcing a Phi at merge.
        insts.push_back(write_lane(0, 12, 4));
        for (u32 i = 0; i < 4; ++i) {
            insts.push_back(read_lane(16 + i, 0, i));
        }
        GcnInst sample = Make("IMAGE_SAMPLE", Encoding::MIMG, InstCategory::VectorMemory);
        sample.control.mimg.dmask = 0xF;
        Src(sample, 0, OperandField::VectorGPR, 2);
        Src(sample, 2, OperandField::ScalarGPR, 4);  // T#
        Src(sample, 3, OperandField::ScalarGPR, 4);  // S# = s16..s19
        Dst(sample, 0, OperandField::VectorGPR, 4);
        insts.push_back(sample);
        insts.push_back(end);

        Cfg::Program cfg;
        Cfg::Dominators dominators;
        Cfg::Tree tree;
        Ir::Program ir;
        if (BuildPipeline(insts, cfg, dominators, tree, ir)) {
            const Plan::Plan plan = BuildPlanCompat(ir);
            Expect(plan.dynamic.empty(), "TraceLane through Phi resolves S# without dynamic");
        }
    }

    // 2. Loop Phi cycle between V_WRITELANE_B32 and V_READLANE_B32.
    {
        std::vector<GcnInst> insts;
        for (u32 i = 0; i < 4; ++i) {
            insts.push_back(write_lane(0, 8 + i, i));
        }
        // Loop header (index 4): writes lane 4, branches back to itself (offset -1).
        insts.push_back(write_lane(0, 12, 4));
        insts.push_back(Branch("S_CBRANCH_SCC0", -1));
        for (u32 i = 0; i < 4; ++i) {
            insts.push_back(read_lane(16 + i, 0, i));
        }
        GcnInst sample = Make("IMAGE_SAMPLE", Encoding::MIMG, InstCategory::VectorMemory);
        sample.control.mimg.dmask = 0xF;
        Src(sample, 0, OperandField::VectorGPR, 2);
        Src(sample, 2, OperandField::ScalarGPR, 4);
        Src(sample, 3, OperandField::ScalarGPR, 4);
        Dst(sample, 0, OperandField::VectorGPR, 4);
        insts.push_back(sample);
        insts.push_back(end);

        Cfg::Program cfg;
        Cfg::Dominators dominators;
        Cfg::Tree tree;
        Ir::Program ir;
        if (BuildPipeline(insts, cfg, dominators, tree, ir)) {
            const Plan::Plan plan = BuildPlanCompat(ir);
            Expect(plan.dynamic.empty(), "TraceLane through cyclic Phi resolves S#");
        }
    }

    // 3. Op::LaneSelect (V_CNDMASK_B32) between two identical WriteLane chains.
    {
        std::vector<GcnInst> insts;
        for (u32 i = 0; i < 4; ++i) {
            insts.push_back(write_lane(0, 8 + i, i));
            insts.push_back(write_lane(1, 8 + i, i));
        }
        GcnInst cnd = Make("V_CNDMASK_B32", Encoding::VOP2, InstCategory::VectorALU);
        Src(cnd, 0, OperandField::VectorGPR, 0);
        Src(cnd, 1, OperandField::VectorGPR, 1);
        Src(cnd, 2, OperandField::VccLo, 0, ScalarType::Uint64);
        Dst(cnd, 0, OperandField::VectorGPR, 3);
        insts.push_back(cnd);
        for (u32 i = 0; i < 4; ++i) {
            insts.push_back(read_lane(16 + i, 3, i));
        }
        GcnInst sample = Make("IMAGE_SAMPLE", Encoding::MIMG, InstCategory::VectorMemory);
        sample.control.mimg.dmask = 0xF;
        Src(sample, 0, OperandField::VectorGPR, 2);
        Src(sample, 2, OperandField::ScalarGPR, 4);
        Src(sample, 3, OperandField::ScalarGPR, 4);
        Dst(sample, 0, OperandField::VectorGPR, 4);
        insts.push_back(sample);
        insts.push_back(end);

        Cfg::Program cfg;
        Cfg::Dominators dominators;
        Cfg::Tree tree;
        Ir::Program ir;
        if (BuildPipeline(insts, cfg, dominators, tree, ir)) {
            const Plan::Plan plan = BuildPlanCompat(ir);
            Expect(plan.dynamic.empty(), "TraceLane through LaneSelect resolves S#");
        }
    }
}

int main() {
    TestReadyModules();
    TestReadyRectQuad();
    TestReadyMultiStageTess();
    TestReadyMultiStageGs();
    TestReadyNestedSrt();
    TestReadyGpuFlatPrep();
    TestMultiWordScalarLoad();
    TestProgramNameSource();
    TestSelectionWithPhi();
    TestLoop();
    TestLoopMultipleBreaks();
    TestStateMachine();
    TestSharedMerge();
    TestSharedMergeWithLoop();
    TestSharedExitMerge();
    TestSharedLoopHeaderMerge();
    TestPackNormU16();
    TestPackRounding();
    TestMadNoContraction();
    TestSinCosRevolutions();
    TestSignedShiftAndAdd();
    TestBitCmpB64();
    TestVectorShiftB64();
    TestByteBufferLoad();
    TestTableModule();
    TestTableDrawIdModule();
    TestBufferSubDwordStore();
    TestSampleInterpCapability();
    TestFlatInterpInput();
    TestFlatMovInterp();
    TestInterpQualifierModes();
    TestKhrManualInterpolation();
    TestKhrManualMovAndIntegerUse();
    TestIntegerInterpolationFix();
    TestVertexClipDistanceEmulation();
    TestFragmentClipDistanceEmulation();
    TestTypedBufferFormats();
    TestFormattedBufferFormats();
    TestNullBufferFormat();
    TestSharpDstSelect();
    TestSharedMemory();
    TestSharedSubDwordStoreRefusal();
    TestMimgModifierParse();
    TestImageModifiers();
    TestGatherLevelZeroForms();
    TestGatherPlainAndSemantics();
    TestSwizzle();
    TestImageQueries();
    TestImageSpecializations();
    TestDynamicSamplerReason();
    TestSamplerEdits();
    TestExportMap();
    TestExportVmDiscard();
    TestVertexExportMap();
    TestSamplerEditGate();
    TestSamplerEditsAreKept();
    TestComputeStage();
    TestSplitComputeWave();
    TestComputeLoopHeaderSelection();
    TestComputePagedBuffer();
    TestComputeStorageImageAtomic();
    TestComputeImageExec();
    TestComputeSharedStoreExec();
    TestBufferAtomics();
    TestAtomicExecGuard();
    TestLaneRegionImplicitCarry();
    TestLaneRegionLoopHeader();
    TestSharedAtomics();
    TestDataShareCounter();
    TestFpClass();
    TestGeometryStage();
    TestDomainStage();
    TestHullStage();
    TestMultistageSet0Bindings();
    TestTableWritableAndFormattedModule();
    TestVertexStageInputs();
    TestStageInfoCompleteness();
    TestVertexMotion();
    TestVertexSceneJitter();
    TestInjectionVertexPosition();
    TestGrassTrampleAsset();
    TestAutoWave32();
    TestLocalPredicate();
    TestStructuredExec();
    TestStructuredExecLoopAndSelectiveWave32();
    TestFrontEndCacheAndTranslateOptions();
    TestDeterministicOutput();
    TestReadyUnboundedScalarLoad();
    TestTraceLanePhiAndSelect();
    if (failures == 0) {
        std::printf("PASS: SPIR-V generation, SSA words, structured flow and refusal gates\n");
        return 0;
    }
    std::printf("FAIL: %d checks\n", failures);
    return 1;
}
