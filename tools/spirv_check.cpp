// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport spirv-check: scan a game's programs, build the v2 CFG/IR/plan, generate SPIR-V for the
// first slice and validate every generated module with SPIRV-Tools' Vulkan 1.1 validator. No GPU
// and no game run; the corpus is the same BbShaderScan used by ir-check and plan-diff.
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "render/shader_scan.h"
#include "render/shader_v2.h"
#include "shader/resource.h"
#include "shader/v2/cfg/dominators.h"
#include "shader/v2/cfg/exec.h"
#include "shader/v2/cfg/exec_lift.h"
#include "shader/v2/cfg/loops.h"
#include "shader/v2/cfg/structure.h"
#include "shader/v2/decode/decode.h"
#include "shader/v2/decode/gcn_cfg_adapter.h"
#include "shader/v2/decode/gcn_register_model.h"
#include "shader/v2/ir/dump.h"
#include "shader/v2/ir/build.h"
#include "shader/v2/ir/local_predicate.h"
#include "shader/v2/plan/plan.h"
#include "shader/v2/plan/wave32.h"
#include "shader/v2/spirv/spirv.h"
#include "shim/bb_env.h"

#ifdef BB_HAVE_SPIRV_TOOLS
#include <spirv-tools/libspirv.h>
#endif

extern bool g_bb_assert_throws;

namespace {

using namespace GcnV2;

struct StageStat {
    u64 programs = 0;
    u64 generated = 0;
    u64 valid = 0;
    u64 invalid = 0;
    std::map<std::string, u64> refused; ///< refusal classes within this stage
};

struct Stats {
    u64 programs = 0;
    u64 vertex = 0;
    u64 fragment = 0;
    u64 compute = 0;
    u64 other_stage = 0;
    u64 ir_failures = 0;
    u64 generated = 0;
    u64 valid = 0;
    u64 invalid = 0;
    u64 words = 0;
    u64 resources = 0;
    u64 exports = 0;
    u64 interps = 0;
    /// BB_V2_READY: the separate Ready pass over the same plan (spirv_ready.cpp's gate).
    u64 ready_programs = 0;
    u64 ready_generated = 0;
    u64 ready_valid = 0;
    u64 ready_invalid = 0;
    std::map<std::string, u64> ready_refused;
    /// Per OrbShdr program type (0 PS, 1 VS, 2 ES, 3 LS, 4 CS, 5 GS, 7 HS, 8 DS): the report's
    /// per-stage table. Indexed by the 4-bit type field, so 16 slots; unknown types get 0.
    std::array<StageStat, 16> stages{};
    std::map<std::string, u64> refused;
    std::map<std::string, u64> validator_errors;
};

Stats game;
Stats total;
Stats game_cs;
Stats total_cs;
std::mutex mutex;
std::atomic<u64> limit_seen{0};
u64 limit = 0;
std::vector<u64> trace_hashes;

bool Validate(const std::vector<u32>& words, std::string& message);

/// The buffer-format specializations of the corpus scan. A corpus program has no draw, so the
/// V# of BUFFER_*_FORMAT_* is unknown: the scan compiles every such program with one chosen
/// format and (BB_SPIRV_FORMAT_SWEEP=1) validates the module for every format the v2 path
/// lowers. The real runtime passes the draw's V# instead.
struct FormatVariant {
    const char* name;
    u16 dfmt;
    u16 nfmt;
    Gcn::CompSwizzle r = Gcn::CompSwizzle::Red;
    Gcn::CompSwizzle g = Gcn::CompSwizzle::Green;
    Gcn::CompSwizzle b = Gcn::CompSwizzle::Blue;
    Gcn::CompSwizzle a = Gcn::CompSwizzle::Alpha;
};

const std::vector<FormatVariant>& FormatVariants() {
    using Gcn::CompSwizzle;
    static const std::vector<FormatVariant> variants{
        {"8_8_8_8+unorm", 10, 0},
        {"8+unorm", 1, 0},
        {"8+snorm", 1, 1},
        {"8+uint", 1, 4},
        {"8+sint", 1, 5},
        {"8_8+unorm", 3, 0},
        {"8_8_8_8+snorm", 10, 1},
        {"8_8_8_8+uint", 10, 4},
        {"8_8_8_8+sint", 10, 5},
        {"16+float", 2, 7},
        {"16_16+unorm", 5, 0},
        {"16_16_16_16+float", 12, 7},
        {"16_16_16_16+unorm", 12, 0},
        {"10_11_11+float", 6, 7},
        {"2_10_10_10+unorm", 9, 0},
        {"2_10_10_10+snorm", 9, 1},
        {"2_10_10_10+uint", 9, 4},
        {"2_10_10_10+sint", 9, 5},
        {"32_32_32_32+float", 14, 7},
        {"8_8_8_8+unorm+swap", 10, 0, CompSwizzle::Alpha, CompSwizzle::Blue,
         CompSwizzle::Green, CompSwizzle::Red},
    };
    return variants;
}

const FormatVariant& SelectedFormat() {
    static const FormatVariant& selected = []() -> const FormatVariant& {
        const auto& variants = FormatVariants();
        const char* name = std::getenv("BB_SPIRV_BUFFER_FORMAT");
        if (name != nullptr) {
            for (const FormatVariant& variant : variants) {
                if (std::strcmp(variant.name, name) == 0) {
                    return variant;
                }
            }
            std::fprintf(stderr, "spirv-check: unknown BB_SPIRV_BUFFER_FORMAT %s\n", name);
        }
        return variants[0];
    }();
    return selected;
}

Plan::BufferFormat VariantFormat(const FormatVariant& variant) {
    Plan::BufferFormat format = Plan::FormatOfInstruction(variant.dfmt, variant.nfmt);
    format.swizzle = {.r = variant.r, .g = variant.g, .b = variant.b, .a = variant.a};
    return format;
}

u32 ApplyFormat(Plan::Plan& plan, const Plan::BufferFormat& format) {
    u32 resources = 0;
    for (Plan::Resource& resource : plan.resources) {
        if ((resource.usage & Plan::UsageFormatted) == 0) {
            continue;
        }
        resource.format = format;
        ++resources;
    }
    return resources;
}

bool SweepEnabled() {
    const char* value = std::getenv("BB_SPIRV_FORMAT_SWEEP");
    return value != nullptr && *value != '\0' && std::strcmp(value, "0") != 0;
}

/// BB_V2_READY: also generate each VS/PS program as a Ready module (the runtime's read-only
/// gate), so a corpus run reports how many programs the Ready path admits and whether their
/// modules validate. BB_V2_READY_TYPED / BB_V2_READY_IMAGES keep their runtime meaning.
bool ReadyEnabled() {
    const char* value = std::getenv("BB_V2_READY");
    return value != nullptr && *value != '\0' && std::strcmp(value, "0") != 0;
}

std::atomic<u64> sweep_modules{0};
std::atomic<u64> sweep_invalid{0};
std::atomic<u64> sweep_refused{0};
std::mutex sweep_mutex;
std::map<std::string, u64> sweep_reasons;

void SweepFormats(Plan::Plan& plan, const Ir::Program& ir, const Cfg::Program& cfg,
                  const Cfg::Dominators& dominators, const Cfg::Tree& tree, Spirv::Stage stage,
                  const Spirv::VertexExportMap& export_map, const Spirv::ComputeInfo* compute,
                  const Spirv::GeometryInfo* geometry, const Spirv::FragmentStageInfo* fragment,
                  u32 subgroup) {
    const auto& variants = FormatVariants();
    const FormatVariant& selected = SelectedFormat();
    for (const FormatVariant& variant : variants) {
        if (&variant == &selected) {
            continue;
        }
        ApplyFormat(plan, VariantFormat(variant));
        std::vector<u32> words;
        Spirv::Error error;
        if (!Spirv::Generate(ir, cfg, dominators, tree, plan, stage, words, &error, &export_map,
                             subgroup, compute, geometry, nullptr, 65535, nullptr, fragment)) {
            sweep_refused.fetch_add(1, std::memory_order_relaxed);
            std::lock_guard lock{sweep_mutex};
            ++sweep_reasons[variant.name + std::string(": ") + error.reason];
            continue;
        }
        sweep_modules.fetch_add(1, std::memory_order_relaxed);
        std::string validation;
        if (!Validate(words, validation)) {
            sweep_invalid.fetch_add(1, std::memory_order_relaxed);
            std::lock_guard lock{sweep_mutex};
            ++sweep_reasons[variant.name + std::string(": invalid ") +
                            validation.substr(0, 100)];
        }
    }
    ApplyFormat(plan, VariantFormat(selected));
}

bool WantTrace(u64 hash) {
    return std::find(trace_hashes.begin(), trace_hashes.end(), hash) != trace_hashes.end();
}

void Add(Stats& to, const Stats& from) {
    to.programs += from.programs;
    to.vertex += from.vertex;
    to.fragment += from.fragment;
    to.compute += from.compute;
    to.other_stage += from.other_stage;
    to.ir_failures += from.ir_failures;
    to.generated += from.generated;
    to.valid += from.valid;
    to.invalid += from.invalid;
    to.words += from.words;
    to.resources += from.resources;
    to.exports += from.exports;
    to.interps += from.interps;
    to.ready_programs += from.ready_programs;
    to.ready_generated += from.ready_generated;
    to.ready_valid += from.ready_valid;
    to.ready_invalid += from.ready_invalid;
    for (const auto& [name, count] : from.ready_refused) {
        to.ready_refused[name] += count;
    }
    for (u32 type = 0; type < from.stages.size(); ++type) {
        to.stages[type].programs += from.stages[type].programs;
        to.stages[type].generated += from.stages[type].generated;
        to.stages[type].valid += from.stages[type].valid;
        to.stages[type].invalid += from.stages[type].invalid;
        for (const auto& [name, count] : from.stages[type].refused) {
            to.stages[type].refused[name] += count;
        }
    }
    for (const auto& [name, count] : from.refused) {
        to.refused[name] += count;
    }
    for (const auto& [name, count] : from.validator_errors) {
        to.validator_errors[name] += count;
    }
}

/// Records one program's counters when Visit returns, on every early return, and keeps the
/// compute-only totals (the CS table the corpus report needs) beside the per-game ones.
struct Commit {
    Stats& all;
    Stats& cs;
    Stats& local;
    bool is_compute;

    ~Commit() {
        std::lock_guard lock{mutex};
        Add(all, local);
        if (is_compute) {
            Add(cs, local);
        }
    }
};

std::string ReasonKey(const Spirv::Error& error) {
    if (error.reason.empty()) {
        return "unknown";
    }
    if (error.reason == "alu_op" || error.reason == "opaque_alu" ||
        error.reason == "memory_kind" || error.reason == "shared_or_atomic" ||
        error.reason == "image_modifier" || error.reason == "buffer_form" ||
        error.reason == "dynamic_resource" || error.reason == "export_target" ||
        error.reason == "export_stage" || error.reason == "image_stage" ||
        error.reason == "merge_shared" || error.reason == "merge_invalid" ||
        error.reason == "buffer_element" ||
        (error.reason == "exit_target" && !error.detail.empty())) {
        return error.reason + ":" + error.detail;
    }
    if (error.reason == "forward_reference") {
        // One key per program is noise; the interesting count is the refusal class itself.
        return error.reason;
    }
    return error.reason;
}

#ifdef BB_HAVE_SPIRV_TOOLS
bool Validate(const std::vector<u32>& words, std::string& message) {
    spv_context context = spvContextCreate(SPV_ENV_VULKAN_1_1);
    if (context == nullptr) {
        message = "spvContextCreate failed";
        return false;
    }
    spv_diagnostic diagnostic = nullptr;
    spv_const_binary_t binary{words.data(), words.size()};
    const spv_result_t result = spvValidate(context, &binary, &diagnostic);
    if (result != SPV_SUCCESS) {
        message = diagnostic != nullptr && diagnostic->error != nullptr ? diagnostic->error
                                                                        : "validation failed";
    }
    if (diagnostic != nullptr) {
        spvDiagnosticDestroy(diagnostic);
    }
    spvContextDestroy(context);
    return result == SPV_SUCCESS;
}
#else
bool Validate(const std::vector<u32>&, std::string& message) {
    message = "SPIRV-Tools is not linked";
    return false;
}
#endif

void Dump(const BbShaderScan::Program& program, std::span<const u32> words) {
    const char* directory = std::getenv("BB_SPIRV_DUMP");
    if (directory == nullptr || directory[0] == '\0') {
        return;
    }
    if (!trace_hashes.empty() && !WantTrace(program.hash)) {
        return; // a trace run names the module it wants; do not dump the whole corpus
    }
    const std::string path = std::string(directory) + "/" +
                             std::to_string(program.hash) + ".spv";
    std::ofstream out{path, std::ios::binary};
    out.write(reinterpret_cast<const char*>(words.data()),
              std::streamsize(words.size() * sizeof(u32)));
}

std::optional<Spirv::Stage> StageOf(u32 type) {
    switch (type) {
    case 0:
        return Spirv::Stage::Fragment;
    case 1:
        return Spirv::Stage::Vertex;
    case 2:
        return Spirv::Stage::Export;
    case 3:
        return Spirv::Stage::Local;
    case 4:
        return Spirv::Stage::Compute;
    case 5:
        return Spirv::Stage::Geometry;
    case 7:
        return Spirv::Stage::Hull;
    case 8:
        return Spirv::Stage::Domain;
    default:
        return std::nullopt;
    }
}

/// The geometry scan's synthetic copy shader map. A corpus program carries no draw state, so the
/// input/output topology, the output count and the ring map (VGT_GS_*, the copy shader) are
/// unknown. The scan assumes the shape Bloodborne's geometry pipelines use (triangles in, a
/// three-vertex triangle strip out, 16 dwords per ring vertex) and derives the map from the
/// program's own ring stores: their distinct ring offsets, sorted, are gl_Position's components
/// first and then the parameters — the order a copy shader that exports the position first reads.
/// The runtime must pass the real map through GeometryInfo; this only makes the module valid.
std::vector<Spirv::GeometryOutput> ScanGeometryOutputs(const Ir::Program& ir,
                                                       const Spirv::GeometryInfo& info) {
    std::set<u32> offsets;
    const u32 component_stride = info.ring_vertices * 4;
    const u32 output_size = info.output_vertices * info.dwords_per_vertex * 4;
    for (const Ir::Block& block : ir.blocks) {
        for (const Ir::Inst& inst : block.insts) {
            if (!Ir::IsMemoryOp(inst.op) || inst.imm >= ir.mem.size()) {
                continue;
            }
            const Ir::MemInfo& mem = ir.mem[inst.imm];
            if (mem.kind != Ir::MemKind::BufferStore || mem.word != 0 ||
                (mem.flags & (Ir::MemGlc | Ir::MemSlc)) != (Ir::MemGlc | Ir::MemSlc)) {
                continue;
            }
            for (u32 word = 0; word < mem.data_words; ++word) {
                const u32 offset = mem.offset + word * 4;
                offsets.insert((((offset / component_stride) * component_stride) % output_size) *
                               16);
            }
        }
    }
    std::vector<Spirv::GeometryOutput> outputs;
    u32 index = 0;
    for (const u32 offset : offsets) {
        Spirv::GeometryOutput output;
        output.ring_offset = offset;
        if (index < 4) {
            output.position = true;
            output.component = u8(index);
        } else {
            output.location = u16(index - 4);
            output.component = 0;
        }
        outputs.push_back(output);
        ++index;
    }
    return outputs;
}

/// BB_SPIRV_GS_INFO: the geometry scan's own diagnostic. It prints what the synthetic map covers
/// — the ring reads the module turns into inputs and the distinct ring stores — so a corpus pass
/// shows whether the GS slice exercises the ring rather than emitting an empty module.
void PrintGeometryInfo(u64 hash, const Ir::Program& ir,
                       std::span<const Spirv::GeometryOutput> outputs) {
    u32 loads = 0;
    u32 stores = 0;
    for (const Ir::Block& block : ir.blocks) {
        for (const Ir::Inst& inst : block.insts) {
            if (!Ir::IsMemoryOp(inst.op) || inst.imm >= ir.mem.size()) {
                continue;
            }
            const Ir::MemInfo& mem = ir.mem[inst.imm];
            if (mem.word != 0 ||
                (mem.flags & (Ir::MemGlc | Ir::MemSlc)) != (Ir::MemGlc | Ir::MemSlc)) {
                continue;
            }
            if (mem.kind == Ir::MemKind::BufferLoad) {
                ++loads;
            } else if (mem.kind == Ir::MemKind::BufferStore) {
                ++stores;
            }
        }
    }
    u32 positions = 0;
    for (const Spirv::GeometryOutput& output : outputs) {
        positions += output.position ? 1u : 0u;
    }
    std::fprintf(stderr, "gs %llx ring loads %u stores %u outputs %zu position %u param %zu\n",
                 (unsigned long long)hash, loads, stores, outputs.size(), positions,
                 outputs.size() - positions);
}

/// The instruction that defines `value`, or null for an entry and a phi.
const Ir::Inst* InstOf(const Ir::Program& ir, u32 value) {
    if (value == Ir::NoValue || value >= ir.values.size()) {
        return nullptr;
    }
    const Ir::ValueInfo& info = ir.Value(value);
    if (info.kind != Ir::ValueKind::Inst || info.block == Ir::NoBlock ||
        info.block >= ir.blocks.size()) {
        return nullptr;
    }
    const Ir::Block& block = ir.blocks[info.block];
    return info.index < block.insts.size() ? &block.insts[info.index] : nullptr;
}

/// The SGPR a hull program reads as a buffer store's scalar offset, which is the register the
/// draw leaves VGT_TF_MEMORY_BASE in (the old frontend's TessFactorsBufferBase attribute).
/// BB_SPIRV_HULL_FACTOR_SGPR pins it; otherwise a program whose stores all agree names it. Two
/// different registers make the corpus-side guess ambiguous, so it stays NoValue and the store
/// lowers as guest memory (the runtime always passes the real register).
u32 HullFactorSgpr(const Ir::Program& ir) {
    if (const char* env = std::getenv("BB_SPIRV_HULL_FACTOR_SGPR")) {
        return u32(std::strtoul(env, nullptr, 0));
    }
    u32 found = Ir::NoValue;
    for (const Ir::Block& block : ir.blocks) {
        for (const Ir::Inst& inst : block.insts) {
            if (inst.op != Ir::Op::BufferStore || inst.imm >= ir.mem.size()) {
                continue;
            }
            const Ir::MemInfo& mem = ir.mem[inst.imm];
            const auto args = ir.Args(inst);
            if (mem.soffset_arg == Ir::NoArg || mem.soffset_arg >= args.size()) {
                continue;
            }
            u32 value = args[mem.soffset_arg];
            for (u32 depth = 0; depth < 8; ++depth) {
                if (value == Ir::NoValue || value >= ir.values.size()) {
                    break;
                }
                const Ir::ValueInfo& info = ir.Value(value);
                if (info.kind == Ir::ValueKind::Entry) {
                    if (info.var == Ir::NoVar) {
                        break;
                    }
                    if (!Ir::GcnReg::IsSgpr(u16(info.var))) {
                        break;
                    }
                    const u16 sidx = Ir::GcnReg::SgprIndex(u16(info.var));
                    if (found == Ir::NoValue) {
                        found = sidx;
                    } else if (found != sidx) {
                        return Ir::NoValue;
                    }
                    break;
                }
                const Ir::Inst* const node = InstOf(ir, value);
                if (node == nullptr || ir.Args(*node).empty() ||
                    (node->op != Ir::Op::Copy && node->op != Ir::Op::Bitcast)) {
                    break;
                }
                value = ir.Args(*node)[0];
            }
        }
    }
    return found;
}

void Visit(void*, const BbShaderScan::Program& program, std::span<const u8> code) {
    if (limit != 0 && limit_seen.fetch_add(1) >= limit) {
        return;
    }
    Stats local;
    ++local.programs;
    if (program.type == 1) {
        ++local.vertex;
    } else if (program.type == 0) {
        ++local.fragment;
    } else if (program.type == 4) {
        ++local.compute;
    } else {
        ++local.other_stage;
    }
    if (program.type < local.stages.size()) {
        ++local.stages[program.type].programs;
    }
    const bool is_compute = program.type == 4;
    const Commit commit{game, game_cs, local, is_compute};
    const std::optional<Spirv::Stage> stage = StageOf(program.type);
    if (!stage) {
        ++local.refused["stage:unknown type " + std::to_string(program.type)];
        return;
    }
    std::vector<Inst> insts;
    DecodeError decode_error;
    if (!DecodeProgram(code, insts, &decode_error)) {
        ++local.ir_failures;
        return;
    }
    const auto flow_insts = BuildGcnFlowInsts(insts);
    Cfg::Program cfg;
    Cfg::BuildError cfg_error;
    if (!Cfg::Build(flow_insts, cfg, &cfg_error)) {
        ++local.ir_failures;
        return;
    }
    Cfg::AnalyzeExec(flow_insts, cfg);
    Cfg::Dominators dominators;
    Cfg::DomError dom_error;
    if (!Cfg::ComputeDominators(cfg, dominators, &dom_error)) {
        ++local.ir_failures;
        return;
    }
    Cfg::LoopInfo loops;
    Cfg::LoopError loop_error;
    if (!Cfg::FindLoops(cfg, dominators, loops, &loop_error)) {
        ++local.ir_failures;
        return;
    }
    Cfg::Tree tree;
    Cfg::StructureError structure_error;
    if (!Cfg::Structure(cfg, dominators, loops, tree, &structure_error)) {
        ++local.ir_failures;
        return;
    }
    Cfg::ExecLiftInfo exec_lifts;
    const bool structured_exec = bb_env_on("BB_V2_STRUCTURED_EXEC") != 0;
    const bool structured_exec_loop = bb_env_on("BB_V2_STRUCTURED_EXEC_LOOP") != 0;
    if (structured_exec || structured_exec_loop) {
        static std::atomic<u64> g_if{0}, g_ifelse{0}, g_demote{0}, g_lcand{0}, g_loop{0},
            g_xlane{0}, g_sgpr{0}, g_wqm{0}, g_execrd{0}, g_unbal{0}, g_shape{0};
        if (bb_env_on("BB_V2_EXEC_LIFT_STATS") != 0) {
            static const bool reg = [] {
                std::atexit([] {
                    std::printf(
                        "spirv-check exec_lift: if=%llu if_else=%llu demote=%llu "
                        "loop_cand=%llu loop=%llu "
                        "rej(xlane=%llu sgpr=%llu wqm=%llu exec_rd=%llu unbal=%llu shape=%llu)\n",
                        (unsigned long long)g_if.load(), (unsigned long long)g_ifelse.load(),
                        (unsigned long long)g_demote.load(), (unsigned long long)g_lcand.load(),
                        (unsigned long long)g_loop.load(), (unsigned long long)g_xlane.load(),
                        (unsigned long long)g_sgpr.load(), (unsigned long long)g_wqm.load(),
                        (unsigned long long)g_execrd.load(), (unsigned long long)g_unbal.load(),
                        (unsigned long long)g_shape.load());
                });
                return true;
            }();
            (void)reg;
        }
        Cfg::ExecLiftStats lift_stats;
        Cfg::LiftStructuredExec(flow_insts, cfg, dominators, loops, tree, exec_lifts, &lift_stats,
                                structured_exec, structured_exec_loop, &Ir::GcnRegisterModel());
        g_if.fetch_add(lift_stats.if_lifted, std::memory_order_relaxed);
        g_ifelse.fetch_add(lift_stats.if_else_lifted, std::memory_order_relaxed);
        g_demote.fetch_add(lift_stats.demote_lifted, std::memory_order_relaxed);
        g_lcand.fetch_add(lift_stats.loop_candidates, std::memory_order_relaxed);
        g_loop.fetch_add(lift_stats.loop_lifted, std::memory_order_relaxed);
        g_xlane.fetch_add(lift_stats.rejected_cross_lane, std::memory_order_relaxed);
        g_sgpr.fetch_add(lift_stats.rejected_live_out_sgpr, std::memory_order_relaxed);
        g_wqm.fetch_add(lift_stats.rejected_wqm_sample, std::memory_order_relaxed);
        g_execrd.fetch_add(lift_stats.rejected_exec_read, std::memory_order_relaxed);
        g_unbal.fetch_add(lift_stats.rejected_exec_unbalanced, std::memory_order_relaxed);
        g_shape.fetch_add(lift_stats.rejected_shape, std::memory_order_relaxed);
    }
    Ir::Program ir;
    Ir::BuildError ir_error;
    if (!Ir::BuildIr(insts, cfg, dominators, tree, ir, &ir_error,
                     (structured_exec || structured_exec_loop) ? &exec_lifts : nullptr)) {
        ++local.ir_failures;
        return;
    }
    if (bb_env_on("BB_V2_LOCAL_PREDICATE") != 0) {
        Ir::EliminateLocalBallots(ir);
    }
    if (WantTrace(program.hash)) {
        std::fprintf(stderr, "IR dump for %llx:\n%s\n", (unsigned long long)program.hash,
                     Ir::Dump(ir).c_str());
    }
    Plan::Plan plan = Plan::BuildPlan(ir);
    const u32 formatted_resources = ApplyFormat(plan, VariantFormat(SelectedFormat()));
    if (std::getenv("BB_SPIRV_LIST_SLOTS") != nullptr) {
        // A buffer's plan slot counts every resource of the plan, not just buffers; the push
        // block's offset bytes count buffers (buffer ordinal). Print the programs where the
        // two differ, so the refusal class can be sized without a game run.
        u32 buffers = 0;
        u32 max_slot = 0;
        for (const Plan::Resource& resource : plan.resources) {
            if (resource.kind == Plan::ResourceKind::Buffer) {
                ++buffers;
                max_slot = std::max(max_slot, resource.slot);
            }
        }
        if (max_slot >= Shader::NUM_BUFFERS) {
            std::printf("slots %llx %s buffers %u maxslot %u\n",
                        (unsigned long long)program.hash,
                        BbShaderScan::StageName(program.type), buffers, max_slot);
        }
    }
    // A corpus program carries no dispatch registers, so the compute scan uses the most common
    // dispatch shape (64x1x1, all TGIDs enabled, 8 user-data dwords, 64 KiB of LDS). The
    // runtime must pass the real COMPUTE_* values through ComputeInfo; these environment
    // overrides exist only so a scan can probe another shape.
    static const Spirv::ComputeInfo kCompute = [] {
        Spirv::ComputeInfo info;
        info.num_thread = {64, 1, 1};
        info.tgid_enable = {true, true, true};
        info.user_data_dwords = 8;
        info.lds_size = 65536;
        if (const char* size = std::getenv("BB_SPIRV_COMPUTE_SIZE")) {
            unsigned x = 0, y = 0, z = 0;
            if (std::sscanf(size, "%u,%u,%u", &x, &y, &z) == 3) {
                info.num_thread = {x, y, z};
            }
        }
        if (const char* user = std::getenv("BB_SPIRV_COMPUTE_USERDATA")) {
            info.user_data_dwords = u32(std::strtoul(user, nullptr, 10));
        }
        if (const char* lds = std::getenv("BB_SPIRV_COMPUTE_LDS")) {
            info.lds_size = u32(std::strtoul(lds, nullptr, 10));
        }
        return info;
    }();
    const Spirv::Stage spirv_stage = *stage;
    const Spirv::ComputeInfo* compute = is_compute ? &kCompute : nullptr;
    // The draw's PA_CL_VS_OUT_CNTL is not available to a corpus scan. Use the map of a typical
    // draw (POS1.x = point size; no clip/cull distances), the one the Bloodborne corpus needs.
    static const Spirv::VertexExportMap export_map = Spirv::DefaultVertexExportMap();
    Spirv::GeometryInfo geometry_info;
    std::vector<Spirv::GeometryOutput> geometry_outputs;
    if (spirv_stage == Spirv::Stage::Geometry) {
        geometry_info.in_primitive = Spirv::GeometryInputPrimitive::Triangles;
        geometry_info.input_vertices = 3;
        geometry_info.out_primitive = Spirv::GeometryOutputPrimitive::TriangleStrip;
        geometry_info.output_vertices = 3;
        geometry_info.ring_vertices = 3;
        geometry_info.dwords_per_vertex = 16;
        geometry_info.invocations = 1;
        geometry_outputs = ScanGeometryOutputs(ir, geometry_info);
        geometry_info.outputs = geometry_outputs;
        if (std::getenv("BB_SPIRV_GS_INFO") != nullptr) {
            PrintGeometryInfo(program.hash, ir, geometry_outputs);
        }
    }
    const Spirv::GeometryInfo* geometry =
        spirv_stage == Spirv::Stage::Geometry ? &geometry_info : nullptr;
    // A corpus program carries no draw state, so the tessellation-constants buffer, the
    // topology and the factor register the driver binds are unknown. This scan assumes the
    // shape a four-control-point quad pipeline uses (8 attributes per control point, a
    // passthrough hull shader whose output overlaps the input, 30 per-patch attributes) and
    // triangle spacing. The factor register comes from the program itself (all its buffer
    // stores' scalar offsets agree in this corpus). The modules are only as faithful as these
    // values: the runtime must pass the real buffer through TessellationInfo, and the
    // strides/topology belong to the key.
    Spirv::TessellationInfo tess_info;
    tess_info.constants.ls_stride = 128;
    tess_info.constants.hs_cp_stride = 128;
    tess_info.constants.num_patches = 1;
    tess_info.constants.hs_output_base = 0;
    tess_info.constants.patch_const_size = 480;
    tess_info.constants.patch_const_base = 512;
    tess_info.constants.patch_output_size = 512;
    tess_info.primitive = ::Gcn::TessellationType::Quad;
    tess_info.partitioning = ::Gcn::TessellationPartitioning::Integer;
    tess_info.topology = ::Gcn::TessellationTopology::TriangleCcw;
    tess_info.input_control_points = 4;
    tess_info.output_control_points = 1;
    if (spirv_stage == Spirv::Stage::Hull) {
        tess_info.factor_buffer_sgpr = HullFactorSgpr(ir);
    }
    const Spirv::TessellationInfo* tess =
        spirv_stage == Spirv::Stage::Hull || spirv_stage == Spirv::Stage::Domain ? &tess_info
                                                                                 : nullptr;
    Spirv::Error error;
    std::vector<u32> words;
    local.resources += plan.resources.size();
    u32 exports = 0;
    u32 interps = 0;
    std::set<u32> export_targets;
    std::set<u32> interp_attrs;
    u32 p2_attrs = 0;
    u32 mov_attrs = 0;
    for (const Ir::Block& block : ir.blocks) {
        for (const Ir::Inst& inst : block.insts) {
            if (!Ir::IsMemoryOp(inst.op) || inst.imm >= ir.mem.size()) {
                continue;
            }
            const Ir::MemInfo& mem = ir.mem[inst.imm];
            if (mem.word != 0) {
                continue;
            }
            if (mem.kind == Ir::MemKind::Export) {
                ++exports;
                export_targets.insert(mem.exp_target);
            } else if (mem.kind == Ir::MemKind::Interp) {
                ++interps;
                interp_attrs.insert(mem.attr);
                if (mem.attr < 32) {
                    if (mem.interp_mode == 1) {
                        p2_attrs |= 1u << mem.attr;
                    } else if (mem.interp_mode == 2) {
                        mov_attrs |= 1u << mem.attr;
                    }
                }
            }
        }
    }
    local.exports += exports;
    local.interps += interps;
    // A scanned program carries no SPI_PS_INPUT_ADDR/SPI_PS_INPUT_CNTL draw state (the runtime
    // passes the real FragmentStageInfo). Allocate every barycentric class so each P2 source VGPR
    // maps to its kind, give the slots identity locations, and call a MOV-only slot flat: the
    // scan's job is that the emitter's qualifier path produces a valid module for every program,
    // not that the synthetic layout equals a draw's.
    Spirv::FragmentStageInfo fragment_info;
    bool fragment_interp = false;
    if (spirv_stage == Spirv::Stage::Fragment && interps != 0) {
        fragment_info.persp_sample = fragment_info.persp_center = true;
        fragment_info.persp_centroid = true;
        fragment_info.persp_pull_model = true;
        fragment_info.linear_sample = fragment_info.linear_center = true;
        fragment_info.linear_centroid = true;
        fragment_info.line_stipple = true;
        fragment_info.barycentrics = Spirv::BarycentricMode::Amd;
        u32 inputs = 0;
        for (const u32 attr : interp_attrs) {
            inputs = std::max(inputs, attr + 1);
        }
        fragment_info.num_inputs = std::min(inputs, 32u);
        const u32 flat_only = mov_attrs & ~p2_attrs;
        for (u32 i = 0; i < 32; ++i) {
            fragment_info.inputs[i].location = i;
            fragment_info.inputs[i].is_flat = ((flat_only >> i) & 1u) != 0;
        }
        fragment_interp = true;
    }
    static const u32 kSubgroupSize = [] {
        if (const char* sg = std::getenv("BB_SPIRV_SUBGROUP_SIZE")) {
            const u32 v = static_cast<u32>(std::strtoul(sg, nullptr, 10));
            if (v == 32 || v == 64) {
                return v;
            }
        }
        return 64u;
    }();
    if (bb_env_on("BB_V2_AUTO_WAVE32") != 0 && spirv_stage == Spirv::Stage::Fragment) {
        static std::atomic<u64> g_ps_w32{0}, g_ps_w64{0};
        static const bool reg_w32 = [] {
            std::atexit([] {
                std::printf("spirv-check PS wave32=%llu wave64=%llu\n",
                            (unsigned long long)g_ps_w32.load(),
                            (unsigned long long)g_ps_w64.load());
            });
            return true;
        }();
        (void)reg_w32;
        if (Plan::RequiresWave64(ir, plan, spirv_stage)) {
            g_ps_w64.fetch_add(1, std::memory_order_relaxed);
        } else {
            g_ps_w32.fetch_add(1, std::memory_order_relaxed);
        }
    }
    // The corpus is GCN wave64; the runtime passes the device subgroup size instead.
    if (!Spirv::Generate(ir, cfg, dominators, tree, plan, spirv_stage, words, &error,
                         &export_map, kSubgroupSize, compute, geometry, tess, 65535, nullptr,
                         fragment_interp ? &fragment_info : nullptr)) {
        if (error.reason == "forward_reference") {
            std::fprintf(stderr, "forward %llx: %s\n", (unsigned long long)program.hash,
                         error.detail.c_str());
        }
        if (const char* want = std::getenv("BB_SPIRV_REFUSED")) {
            const u64 at_most = std::strtoull(want, nullptr, 10);
            static std::atomic<u64> printed{0};
            if (at_most != 0 && printed.fetch_add(1) < at_most) {
                std::fprintf(stderr, "refused %llx: %s %s\n",
                             (unsigned long long)program.hash, error.reason.c_str(),
                             error.detail.c_str());
            }
        }
        if (std::getenv("BB_SPIRV_LIST_REFUSED") != nullptr) {
            std::fprintf(stderr, "refused %llx %s %s %s\n",
                         (unsigned long long)program.hash, BbShaderScan::StageName(program.type),
                         error.reason.c_str(), error.detail.c_str());
        }
        ++local.refused[ReasonKey(error)];
        if (program.type < local.stages.size()) {
            ++local.stages[program.type].refused[ReasonKey(error)];
        }
        return;
    }
    ++local.generated;
    if (program.type < local.stages.size()) {
        ++local.stages[program.type].generated;
    }
    local.words += words.size();
    Dump(program, words);
    std::string validation;
    if (Validate(words, validation)) {
        ++local.valid;
        if (program.type < local.stages.size()) {
            ++local.stages[program.type].valid;
        }
    } else {
        ++local.invalid;
        if (program.type < local.stages.size()) {
            ++local.stages[program.type].invalid;
        }
        std::string key = validation.substr(0, 120);
        ++local.validator_errors[key];
        std::fprintf(stderr, "invalid %llx: %.200s\n", (unsigned long long)program.hash,
                     validation.c_str());
    }
    if (ReadyEnabled() &&
        (spirv_stage == Spirv::Stage::Vertex || spirv_stage == Spirv::Stage::Fragment)) {
        // The corpus has no draw state: images are allowed unless BB_V2_READY_IMAGES=0 (the
        // runtime default), and the page shift is the 16 bits the runtime profile uses.
        const char* images = std::getenv("BB_V2_READY_IMAGES");
        const bool allow_images = images == nullptr || images[0] != '0';
        Spirv::ReadyInfo ready{};
        ready.page_shift = 16;
        ready.allow_images = allow_images;
        ready.typed_fast = Vulkan::ShaderV2::ReadyTypedFastWanted();
        ready.typed_spec = Vulkan::ShaderV2::ReadyTypedSpecWanted();
        ++local.ready_programs;
        std::vector<u32> ready_words;
        Spirv::Error ready_error;
        if (!Spirv::Generate(ir, cfg, dominators, tree, plan, spirv_stage, ready_words,
                             &ready_error, &export_map, 64, compute, geometry, tess, 65535,
                             nullptr, fragment_interp ? &fragment_info : nullptr, 0, false,
                             true, nullptr, nullptr, nullptr, false, false, 0, &ready)) {
            ++local.ready_refused[ReasonKey(ready_error)];
        } else {
            ++local.ready_generated;
            std::string ready_validation;
            if (Validate(ready_words, ready_validation)) {
                ++local.ready_valid;
            } else {
                ++local.ready_invalid;
                std::printf("ready invalid %llx: %.160s\n", (unsigned long long)program.hash,
                            ready_validation.c_str());
            }
        }
    }
    if (SweepEnabled() && formatted_resources != 0) {
        SweepFormats(plan, ir, cfg, dominators, tree, spirv_stage, export_map, compute, geometry,
                     fragment_interp ? &fragment_info : nullptr, 64);
    }
}

void Print(const char* label, const Stats& s) {
    const auto percent = [](u64 part, u64 total) {
        return total == 0 ? 100.0 : 100.0 * double(part) / double(total);
    };
    std::printf(
        "spirv-check %s: programs %llu (vs %llu, ps %llu, cs %llu, other %llu), IR failures %llu, "
        "generated %llu (%.2f%%), valid %llu (%.2f%% of generated), invalid %llu, words %llu\n",
        label, (unsigned long long)s.programs, (unsigned long long)s.vertex,
        (unsigned long long)s.fragment, (unsigned long long)s.compute,
        (unsigned long long)s.other_stage,
        (unsigned long long)s.ir_failures, (unsigned long long)s.generated,
        percent(s.generated, s.programs), (unsigned long long)s.valid,
        percent(s.valid, s.generated), (unsigned long long)s.invalid,
        (unsigned long long)s.words);
    std::printf("  plan resources %llu, EXP nodes %llu, VINTRP nodes %llu\n",
                (unsigned long long)s.resources, (unsigned long long)s.exports,
                (unsigned long long)s.interps);
    std::vector<std::pair<u64, std::string>> refused;
    for (const auto& [name, count] : s.refused) {
        refused.emplace_back(count, name);
    }
    std::sort(refused.begin(), refused.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });
    if (!refused.empty()) {
        std::printf("  refusals (%zu):\n", refused.size());
        for (const auto& [count, name] : refused) {
            std::printf("    %8llu %s\n", (unsigned long long)count, name.c_str());
        }
    }
    if (!s.validator_errors.empty()) {
        std::printf("  invalid modules (%zu kinds):\n", s.validator_errors.size());
        for (const auto& [message, count] : s.validator_errors) {
            std::printf("    %8llu %s\n", (unsigned long long)count, message.c_str());
        }
    }
    if (s.ready_programs != 0) {
        std::printf("  Ready (BB_V2_READY): programs %llu, generated %llu, valid %llu, "
                    "invalid %llu\n",
                    (unsigned long long)s.ready_programs,
                    (unsigned long long)s.ready_generated,
                    (unsigned long long)s.ready_valid,
                    (unsigned long long)s.ready_invalid);
        std::vector<std::pair<u64, std::string>> ready_refused;
        for (const auto& [name, count] : s.ready_refused) {
            ready_refused.emplace_back(count, name);
        }
        std::sort(ready_refused.begin(), ready_refused.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
        for (const auto& [count, name] : ready_refused) {
            std::printf("    ready refused %8llu %s\n", (unsigned long long)count, name.c_str());
        }
    }
}

/// The compute-shader line of the corpus report: only CS programs, so the refusal classes are
/// not mixed with vertex/fragment ones.
void PrintCs(const char* label, const Stats& s) {
    if (s.programs == 0) {
        return;
    }
    std::printf("spirv-check %s CS: programs %llu, IR failures %llu, generated %llu, valid %llu, "
                "invalid %llu\n",
                label, (unsigned long long)s.programs, (unsigned long long)s.ir_failures,
                (unsigned long long)s.generated, (unsigned long long)s.valid,
                (unsigned long long)s.invalid);
    std::vector<std::pair<u64, std::string>> refused;
    for (const auto& [name, count] : s.refused) {
        refused.emplace_back(count, name);
    }
    std::sort(refused.begin(), refused.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });
    if (!refused.empty()) {
        std::printf("  CS refusals (%zu):\n", refused.size());
        for (const auto& [count, name] : refused) {
            std::printf("    %8llu %s\n", (unsigned long long)count, name.c_str());
        }
    }
    if (!s.validator_errors.empty()) {
        std::printf("  CS invalid modules (%zu kinds):\n", s.validator_errors.size());
        for (const auto& [message, count] : s.validator_errors) {
            std::printf("    %8llu %s\n", (unsigned long long)count, message.c_str());
        }
    }
}

/// The per-stage line of the corpus report: how many programs of each OrbShdr type the scan
/// saw, how many the generator accepted and how many modules validated.
void PrintStages(const char* label, const Stats& s) {
    std::printf("spirv-check %s by stage:\n", label);
    for (u32 type = 0; type < s.stages.size(); ++type) {
        const StageStat& stage = s.stages[type];
        if (stage.programs == 0) {
            continue;
        }
        std::printf("    %-3s programs %llu, generated %llu, valid %llu, invalid %llu\n",
                    BbShaderScan::StageName(type),
                    (unsigned long long)stage.programs,
                    (unsigned long long)stage.generated,
                    (unsigned long long)stage.valid,
                    (unsigned long long)stage.invalid);
        std::vector<std::pair<u64, std::string>> refused;
        for (const auto& [name, count] : stage.refused) {
            refused.emplace_back(count, name);
        }
        std::sort(refused.begin(), refused.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
        for (size_t i = 0; i < refused.size() && i < 4; ++i) {
            std::printf("        refused %llu %s\n", (unsigned long long)refused[i].first,
                        refused[i].second.c_str());
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s GAME_DIR...\n", argv[0]);
        return 2;
    }
    g_bb_assert_throws = true;
    if (const char* value = std::getenv("BB_SPIRV_LIMIT")) {
        limit = std::strtoull(value, nullptr, 10);
    }
    // BB_SPIRV_TRACE_HASH takes a comma/space separated list, so one corpus pass can dump
    // several representatives of a refusal class.
    const char* trace = std::getenv("BB_SPIRV_TRACE_HASH");
    while (trace != nullptr && *trace != '\0') {
        while (*trace == ',' || *trace == ' ' || *trace == '\t') {
            ++trace;
        }
        if (*trace == '\0') {
            break;
        }
        char* end = nullptr;
        const u64 hash = std::strtoull(trace, &end, 16);
        if (end == trace) {
            break;
        }
        trace_hashes.push_back(hash);
        trace = end;
    }
    for (int i = 1; i < argc; ++i) {
        game = Stats{};
        game_cs = Stats{};
        if (BbShaderScan::ScanGame(argv[i], nullptr, Visit, nullptr) != 0) {
            std::fprintf(stderr, "spirv-check: scan of %s failed\n", argv[i]);
            return 1;
        }
        Print(argv[i], game);
        PrintCs(argv[i], game_cs);
        PrintStages(argv[i], game);
        if (SweepEnabled()) {
            std::printf("spirv-check %s format variants: modules %llu, invalid %llu, refused "
                        "%llu\n",
                        argv[i], (unsigned long long)sweep_modules.load(),
                        (unsigned long long)sweep_invalid.load(),
                        (unsigned long long)sweep_refused.load());
            std::lock_guard lock{sweep_mutex};
            for (const auto& [reason, count] : sweep_reasons) {
                std::printf("    %8llu %s\n", (unsigned long long)count, reason.c_str());
            }
        }
        Add(total, game);
        Add(total_cs, game_cs);
    }
    Print("total", total);
    PrintCs("total", total_cs);
    PrintStages("total", total);
    if (SweepEnabled()) {
        std::printf("spirv-check total format variants: modules %llu, invalid %llu, refused "
                    "%llu\n",
                    (unsigned long long)sweep_modules.load(),
                    (unsigned long long)sweep_invalid.load(),
                    (unsigned long long)sweep_refused.load());
    }
    return total.invalid == 0 && sweep_invalid == 0 && sweep_refused == 0 ? 0 : 1;
}
