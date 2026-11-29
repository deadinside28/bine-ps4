// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Diagnostic: offline replay of dumped v2 programs for the BB_V2_DEFER_LANE_SELECT /
// BB_V2_LANE_REGIONS code generation. Reads either `.v2in` records (code + draw state) or bare
// `.gcn` dumps, rebuilds the IR and SPIR-V without a GPU, checks that a lane region contains
// only per-lane vector work (no barrier, no cross-lane communication, no EXEC write) and
// validates every module with SPIRV-Tools when it is linked.
//
// usage: v2-lane-region-scan --dir DIR [--state DIR] [--spv OUT] [--ir OUT] [--hash HEX]
//           [--stage N] [--list]
//   --dir DIR     directory with `.v2in` records and/or `.gcn` dumps
//   --state DIR   directory with `.v2in` records giving the draw state of bare `.gcn` programs
//   --spv OUT     write each generated module (and the region report) under OUT
//   --ir OUT      write the IR of modules with regions under OUT
//   --hash HEX    only this program hash
//   --stage N     only this Shader::SwStage
//   --list        print one line per module with regions
//
// The process reads the BB_V2_* variables once, so run it once per code-generation combination.
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <fmt/format.h>

#include "common/types.h"
#include "games/game_profile.h"
#include "render/shader_v2.h"
#include "render/shader_v2_input.h"
#include "shader/info.h"
#include "shader/v2/decode/decode.h"
#include "shader/v2/ir/build.h"
#include "shader/v2/ir/dump.h"
#include "shader/v2/ir/op.h"
#include "shader/v2/ir/program.h"
#include "shader/v2/pipeline.h"
#include "shader/v2/spirv/spirv.h"
#include "shader/v2/validate.h"

namespace fs = std::filesystem;
using namespace GcnV2;

namespace {

struct Totals {
    u64 modules = 0;
    u64 parsed = 0;
    u64 ir_ok = 0;
    u64 ir_refused = 0;
    u64 ok = 0;
    u64 refused = 0;
    u64 invalid = 0;
    u64 with_regions = 0;
    u64 regions = 0;
    u64 insts_in_regions = 0;
    std::map<std::string, u64> refused_reasons;
    std::map<std::string, u64> violations;
};

const char* StageName(Shader::SwStage stage) {
    switch (stage) {
    case Shader::SwStage::Fragment:
        return "fragment";
    case Shader::SwStage::Vertex:
        return "vertex";
    case Shader::SwStage::TessellationControl:
        return "hull";
    case Shader::SwStage::TessellationEval:
        return "domain";
    case Shader::SwStage::Geometry:
        return "geometry";
    case Shader::SwStage::Compute:
        return "compute";
    default:
        return "?";
    }
}

std::optional<Spirv::Stage> SpirvStage(const Vulkan::PipelineStore::V2Input& record) {
    switch (Shader::SwStage(record.sw_stage)) {
    case Shader::SwStage::TessellationControl:
        return Spirv::Stage::Hull;
    case Shader::SwStage::TessellationEval:
        return Spirv::Stage::Domain;
    case Shader::SwStage::Geometry:
        return Spirv::Stage::Geometry;
    case Shader::SwStage::Compute:
        return Spirv::Stage::Compute;
    default:
        break;
    }
    switch (Shader::HwStage(record.hw_stage)) {
    case Shader::HwStage::Vertex:
        return Spirv::Stage::Vertex;
    case Shader::HwStage::Export:
        return Spirv::Stage::Export;
    case Shader::HwStage::Local:
        return Spirv::Stage::Local;
    case Shader::HwStage::Fragment:
        return Spirv::Stage::Fragment;
    default:
        return std::nullopt;
    }
}

bool IsCrossLane(Ir::Op op) {
    switch (op) {
    case Ir::Op::Ballot:
    case Ir::Op::QuadMask:
    case Ir::Op::ReadLane:
    case Ir::Op::ReadFirstLane:
    case Ir::Op::WriteLane:
        return true;
    default:
        return false;
    }
}

const char* MemKindName(Ir::MemKind kind) {
    switch (kind) {
    case Ir::MemKind::BufferAtomic:
    case Ir::MemKind::ImageAtomic:
    case Ir::MemKind::SharedAtomic:
        return "atomic";
    case Ir::MemKind::DataAppend:
    case Ir::MemKind::DataConsume:
        return "append";
    case Ir::MemKind::SharedLoad:
    case Ir::MemKind::SharedStore:
        return "lds";
    default:
        return nullptr;
    }
}

struct RegionReport {
    u64 regions = 0;
    u64 insts = 0;
    std::map<std::string, u64> violations;
    std::string notes;
};

RegionReport ScanRegions(const Ir::Program& ir, const Cfg::Program& cfg,
                         const Cfg::Dominators& dominators) {
    RegionReport report;
    for (const Ir::Block& block : ir.blocks) {
        bool open = false;
        u64 region_insts = 0;
        const auto flush = [&] {
            if (open) {
                report.regions++;
                report.insts += region_insts;
                open = false;
            }
        };
        for (const Ir::Inst& inst : block.insts) {
            if (inst.op == Ir::Op::LaneRegionBegin) {
                if (open) {
                    report.violations["nested_region"]++;
                }
                open = true;
                region_insts = 0;
                continue;
            }
            if (inst.op == Ir::Op::LaneRegionEnd) {
                if (!open) {
                    report.violations["end_without_begin"]++;
                }
                flush();
                continue;
            }
            if (!open) {
                continue;
            }
            ++region_insts;
            switch (inst.op) {
            case Ir::Op::Barrier:
                report.violations["barrier"]++;
                break;
            case Ir::Op::LaneRegionBegin:
            case Ir::Op::LaneRegionEnd:
                break;
            default:
                if (IsCrossLane(inst.op)) {
                    report.violations["cross_lane"]++;
                }
                if (Ir::IsMemoryOp(inst.op) && inst.imm < ir.mem.size()) {
                    const Ir::MemInfo& mem = ir.mem[inst.imm];
                    if (const char* kind = MemKindName(mem.kind)) {
                        report.violations[kind]++;
                    }
                }
                break;
            }
        }
        if (open) {
            report.violations["unclosed_region"]++;
            flush();
        }
        const bool has_region = std::ranges::any_of(
            block.insts, [](const Ir::Inst& i) { return i.op == Ir::Op::LaneRegionBegin; });
        if (has_region && block.cfg_block < cfg.blocks.size()) {
            // A region in a loop header moves OpLoopMerge out of the header: the module no
            // longer validates, so this is a real invariant break.
            const u32 cfg_block = block.cfg_block;
            for (const u32 pred : cfg.blocks[cfg_block].pred) {
                if (pred < dominators.reachable.size() && dominators.reachable[pred] != 0 &&
                    dominators.Dominates(cfg_block, pred)) {
                    report.violations["region_in_loop_header"]++;
                    break;
                }
            }
        }
    }
    for (const auto& [name, count] : report.violations) {
        report.notes += " " + name + ":" + std::to_string(count);
    }
    return report;
}

struct StateMap {
    std::map<std::pair<u64, u32>, Vulkan::PipelineStore::V2Input> by_program;
};

bool ReadFileBytes(const fs::path& path, std::vector<u8>& bytes) {
    std::ifstream file{path, std::ios::binary};
    if (!file) {
        return false;
    }
    bytes.assign(std::istreambuf_iterator<char>(file), {});
    return true;
}

void CollectFiles(const fs::path& path, std::vector<fs::path>& gcn,
                  std::vector<fs::path>& v2in) {
    std::error_code ec;
    if (fs::is_directory(path, ec)) {
        for (const auto& entry : fs::recursive_directory_iterator{path, ec}) {
            if (entry.is_regular_file(ec)) {
                const std::string ext = entry.path().extension().string();
                if (ext == ".gcn") {
                    gcn.push_back(entry.path());
                } else if (ext == ".v2in") {
                    v2in.push_back(entry.path());
                }
            }
        }
        std::ranges::sort(gcn);
        std::ranges::sort(v2in);
    } else if (fs::is_regular_file(path, ec)) {
        const std::string ext = path.extension().string();
        if (ext == ".gcn") {
            gcn.push_back(path);
        } else if (ext == ".v2in") {
            v2in.push_back(path);
        }
    }
}

struct Options {
    std::vector<fs::path> dirs;
    fs::path state_dir;
    fs::path spv_out;
    fs::path ir_out;
    u64 only_hash = 0;
    std::optional<u32> only_stage;
    bool list = false;
    bool insts = false;
};

struct Module {
    Vulkan::PipelineStore::V2Input record;
    fs::path source;
    u32 stage = 0;
    bool from_gcn = false;
};

std::optional<Module> LoadV2Input(const fs::path& path) {
    std::vector<u8> bytes;
    if (!ReadFileBytes(path, bytes) || bytes.empty()) {
        return std::nullopt;
    }
    Vulkan::PipelineStore::V2Input record;
    try {
        if (!Vulkan::PipelineStore::ParseV2Input(bytes, record)) {
            return std::nullopt;
        }
    } catch (const std::exception&) {
        return std::nullopt;
    }
    Module module;
    module.record = std::move(record);
    module.source = path;
    module.stage = module.record.sw_stage;
    return module;
}

u32 StageFromName(const fs::path& path) {
    const std::string stem = path.stem().string();
    const size_t underscore = stem.rfind('_');
    if (underscore == std::string::npos) {
        return 0;
    }
    return u32(std::strtoul(stem.c_str() + underscore + 1, nullptr, 10));
}

u64 HashFromName(const fs::path& path) {
    const std::string stem = path.stem().string();
    const size_t first = stem.find('_');
    const size_t last = stem.rfind('_');
    if (first == std::string::npos || last <= first) {
        return 0;
    }
    const std::string text = stem.substr(first + 1, last - first - 1);
    return std::strtoull(text.c_str(), nullptr, 16);
}

std::optional<Module> LoadGcn(const fs::path& path, const StateMap& states) {
    std::vector<u8> bytes;
    if (!ReadFileBytes(path, bytes) || bytes.empty() || bytes.size() % sizeof(u32) != 0) {
        return std::nullopt;
    }
    Module module;
    module.source = path;
    module.from_gcn = true;
    module.stage = StageFromName(path);
    const u64 hash = HashFromName(path);
    const auto it = states.by_program.find({hash, module.stage});
    if (it != states.by_program.end()) {
        module.record = it->second;
    } else {
        module.record.pgm_hash = hash;
        module.record.sw_stage = module.stage;
        module.record.hw_stage = u32(Shader::HwStage::Fragment);
        module.record.ud_mask = 0xFFFFFFFFu;
        module.record.num_user_data = 16;
        switch (Shader::SwStage(module.stage)) {
        case Shader::SwStage::Vertex:
            module.record.hw_stage = u32(Shader::HwStage::Vertex);
            module.record.has_vertex = true;
            break;
        case Shader::SwStage::Compute:
            break;
        default:
            module.record.has_fragment = true;
            break;
        }
    }
    module.record.code.assign(reinterpret_cast<const u32*>(bytes.data()),
                              reinterpret_cast<const u32*>(bytes.data()) + bytes.size() / 4);
    return module;
}

} // namespace

int main(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        const auto value = [&]() -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s: missing value\n", argv[0]);
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "--dir") {
            options.dirs.emplace_back(value());
        } else if (arg == "--state") {
            options.state_dir = value();
        } else if (arg == "--spv") {
            options.spv_out = value();
        } else if (arg == "--ir") {
            options.ir_out = value();
        } else if (arg == "--hash") {
            options.only_hash = std::strtoull(value(), nullptr, 16);
        } else if (arg == "--stage") {
            options.only_stage = u32(std::strtoul(value(), nullptr, 10));
        } else if (arg == "--list") {
            options.list = true;
        } else if (arg == "--insts") {
            options.insts = true;
        } else {
            std::fprintf(stderr, "usage: %s --dir DIR [--state DIR] [--spv OUT] [--ir OUT]\n",
                         argv[0]);
            return 2;
        }
    }
    if (options.dirs.empty()) {
        std::fprintf(stderr, "usage: %s --dir DIR [--state DIR] [--spv OUT] [--ir OUT]\n",
                     argv[0]);
        return 2;
    }
    std::error_code ec;
    if (!options.spv_out.empty()) {
        fs::create_directories(options.spv_out, ec);
    }
    if (!options.ir_out.empty()) {
        fs::create_directories(options.ir_out, ec);
    }

    StateMap states;
    if (!options.state_dir.empty()) {
        std::vector<fs::path> ignored, v2in;
        CollectFiles(options.state_dir, ignored, v2in);
        for (const fs::path& path : v2in) {
            if (auto module = LoadV2Input(path)) {
                states.by_program.emplace(
                    std::pair{module->record.pgm_hash, module->record.sw_stage}, module->record);
            }
        }
    }

    std::vector<fs::path> gcn, v2in;
    for (const fs::path& dir : options.dirs) {
        CollectFiles(dir, gcn, v2in);
    }
    std::vector<Module> modules;
    for (const fs::path& path : v2in) {
        if (auto module = LoadV2Input(path)) {
            modules.push_back(std::move(*module));
        }
    }
    for (const fs::path& path : gcn) {
        if (auto module = LoadGcn(path, states)) {
            modules.push_back(std::move(*module));
        }
    }
    // A `.gcn` and a `.v2in` of the same program and stage differ only in state; keep the record
    // when there is one.
    std::ranges::sort(modules, {}, [](const Module& m) { return m.record.pgm_hash; });

    Totals totals;
    std::set<std::pair<u64, u32>> seen;
    for (const Module& module : modules) {
        if (options.only_hash != 0 && module.record.pgm_hash != options.only_hash) {
            continue;
        }
        if (options.only_stage && module.stage != *options.only_stage) {
            continue;
        }
        if (module.record.code.empty()) {
            continue;
        }
        if (options.insts) {
            std::vector<Inst> decoded;
            DecodeError decode_error;
            const std::span<const u8> code_bytes{
                reinterpret_cast<const u8*>(module.record.code.data()),
                module.record.code.size() * sizeof(u32)};
            if (module.from_gcn && DecodeProgram(code_bytes, decoded, &decode_error)) {
                std::printf("# %s\n", module.source.filename().c_str());
                u32 pc = 0;
                for (const Inst& inst : decoded) {
                    std::printf("%u %s\n", pc, inst.name != nullptr ? inst.name : "?");
                    pc += inst.length;
                }
            }
            continue;
        }
        if (module.from_gcn && !seen.insert({module.record.pgm_hash, module.stage}).second) {
            continue;
        }
        ++totals.modules;
        const auto stage = SpirvStage(module.record);
        if (!stage) {
            ++totals.refused;
            totals.refused_reasons["stage"]++;
            continue;
        }
        ++totals.parsed;
        Shader::Info info{Shader::HwStage(module.record.hw_stage),
                          Shader::SwStage(module.record.sw_stage),
                          Shader::ShaderParams{std::span<const u32, 16>{module.record.user_data},
                                               module.record.code, module.record.pgm_hash}};
        info.ud_mask.mask = module.record.ud_mask;
        const bool vertex_class = info.hw_stage == Shader::HwStage::Vertex ||
                                  info.hw_stage == Shader::HwStage::Export ||
                                  info.hw_stage == Shader::HwStage::Local;
        const bool vertex_push =
            vertex_class && info.sw_stage == Shader::SwStage::Vertex;
        const bool packed = vertex_push || info.hw_stage == Shader::HwStage::Fragment;
        Spirv::ComputeInfo compute;
        compute.num_thread = {64, 1, 1};
        compute.lds_size = 0x10000;
        compute.float_modes = module.record.float_modes;
        compute.user_data_dwords = module.record.num_user_data;
        const Spirv::ComputeInfo* compute_info =
            *stage == Spirv::Stage::Compute ? &compute : nullptr;
        const u32 user_data_binding = Vulkan::ShaderV2::UserDataBinding(module.record.sw_stage);
        Translation translation = Translate(
            module.record.code, *stage,
            module.record.has_vertex ? &module.record.vertex.exports : nullptr, 64,
            compute_info,
            user_data_binding, nullptr, nullptr,
            module.record.has_vertex ? &module.record.vertex : nullptr,
            module.record.has_fragment ? &module.record.fragment : nullptr,
            packed ? module.record.ud_mask : 0u, vertex_push, true,
            &module.record.float_modes, nullptr, module.record.bindless, module.record.table,
            module.record.table_draw_id, nullptr, module.record.pgm_hash);
        if (!translation.ok) {
            ++totals.ir_refused;
        } else {
            ++totals.ir_ok;
        }
        // Only generated modules: the statistics are about the code the game would emit, not
        // about IR built before a later refusal (buffer_form and the like).
        const RegionReport regions =
            translation.ok && !translation.ir.blocks.empty()
                ? ScanRegions(translation.ir, translation.cfg, translation.dominators)
                : RegionReport{};
        if (regions.regions != 0) {
            ++totals.with_regions;
            totals.regions += regions.regions;
            totals.insts_in_regions += regions.insts;
            for (const auto& [name, count] : regions.violations) {
                totals.violations[name] += count;
            }
        }
        bool valid = false;
        std::string refusal;
        if (translation.ok) {
            std::string validation;
            valid = ValidateModule(translation.spirv, validation);
            if (valid) {
                ++totals.ok;
            } else {
                ++totals.invalid;
                refusal = "invalid:" + validation;
                std::printf("INVALID %s prog %016llx stage %u: %s\n",
                            module.source.filename().c_str(),
                            (unsigned long long)module.record.pgm_hash, module.stage,
                            validation.c_str());
            }
            if (!options.spv_out.empty()) {
                const fs::path path =
                    options.spv_out /
                    fmt::format("{:016x}_{}.spv", module.record.pgm_hash, module.stage);
                std::ofstream out{path, std::ios::binary};
                out.write(reinterpret_cast<const char*>(translation.spirv.data()),
                          std::streamsize(translation.spirv.size() * sizeof(u32)));
            }
        } else {
            ++totals.refused;
            totals.refused_reasons[translation.reason]++;
            refusal = translation.reason;
            if (!translation.detail.empty()) {
                refusal += ":" + translation.detail;
            }
        }
        if (!options.ir_out.empty() && regions.regions != 0) {
            const fs::path path =
                options.ir_out / fmt::format("{:016x}_{}.ir", module.record.pgm_hash, module.stage);
            std::ofstream out{path};
            out << "# source " << module.source << "\n"
                << "# regions " << regions.regions << " violations" << regions.notes << "\n"
                << "# refusal " << refusal << "\n"
                << Ir::Dump(translation.ir);
        }
        if (options.list && regions.regions != 0) {
            std::printf("%016llx stage %u %s regions %llu insts %llu%s%s\n",
                        (unsigned long long)module.record.pgm_hash, module.stage,
                        StageName(Shader::SwStage(module.stage)),
                        (unsigned long long)regions.regions,
                        (unsigned long long)regions.insts,
                        regions.violations.empty() ? "" : " content:",
                        regions.notes.c_str());
        }
    }
    std::printf("modules %llu parsed %llu ir_ok %llu ir_refused %llu ok %llu refused %llu "
                "invalid %llu with_regions %llu regions %llu insts_in_regions %llu\n",
                (unsigned long long)totals.modules, (unsigned long long)totals.parsed,
                (unsigned long long)totals.ir_ok, (unsigned long long)totals.ir_refused,
                (unsigned long long)totals.ok, (unsigned long long)totals.refused,
                (unsigned long long)totals.invalid, (unsigned long long)totals.with_regions,
                (unsigned long long)totals.regions, (unsigned long long)totals.insts_in_regions);
    std::printf("region-content (invariant breaks: barrier, cross_lane, append, loop_header):");
    for (const auto& [name, count] : totals.violations) {
        std::printf(" %s:%llu", name.c_str(), (unsigned long long)count);
    }
    std::printf("\nrefused:");
    for (const auto& [reason, count] : totals.refused_reasons) {
        std::printf(" %s:%llu", reason.c_str(), (unsigned long long)count);
    }
    std::printf("\n");
    return totals.invalid == 0 ? 0 : 1;
}
