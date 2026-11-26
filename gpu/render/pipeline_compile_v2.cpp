// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: the v2 half of pipeline selection: translating a program into a v2 module,
// finding the module a stage hash names, and the pair gate that swaps v2 modules into a
// selection (pipeline_compile.cpp is the old pipeline's path and the background compiler).

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "bbport_sections.h"
#include "common/hash.h"
#include "gnm_lib/bbport_gnm_ready.h"
#include "render/gcn_to_vk.h"
#include "render/pipeline_cache.h"
#include "render/pipeline_cache_internal.h"
#include "render/pipeline_store.h"
#include "render/pass_record.h"
#include "render/ready_draw_pool.h"
#include "render/ready_key_shadow.h"
#include "render/shader_v2.h"
#include "render/shader_v2_input.h"
#include "render/v2_float_modes.h"
#include "render/v2_ready.h"
#include "render/v2_ready_census.h"
#include "render/v2_ready_gate.h"
#include "shader/runtime_info.h"
#include "shader/v2/inject.h"
#include "shader/v2/spirv/spirv.h"
#include "shim/bb_env.h"
#include "upscale/upscaler_hints.h"
#include "vulkan/instance.h"
#include "vulkan/shader_module.h"

namespace Vulkan {

namespace {
/// A v2 translator refusal class for the pipeline census (the detail stays in the program
/// registry). The Ready-specific classes first, then the generic module refusals.
ShaderV2::ReadyRefusal RefusalClass(std::string_view text) noexcept {
    if (text.starts_with("ready_mode")) return ShaderV2::ReadyRefusal::ReadyMode;
    if (text.starts_with("ready_resource")) return ShaderV2::ReadyRefusal::ReadyResource;
    if (text.starts_with("ready_memory")) return ShaderV2::ReadyRefusal::ReadyMemory;
    if (text.starts_with("ready_dynamic")) return ShaderV2::ReadyRefusal::ReadyDynamic;
    if (text.starts_with("ready_sharp_source")) return ShaderV2::ReadyRefusal::ReadySharpSource;
    if (text == "invalid" || text.starts_with("invalid:")) return ShaderV2::ReadyRefusal::Invalid;
    return ShaderV2::ReadyRefusal::ModuleOther;
}
} // namespace

void PipelineCache::CompileV2Module(const Shader::Info& info, std::span<const u32> code,
                                    u64 stage_state,
                                    const GcnV2::Spirv::VertexStageInfo* vertex,
                                    const GcnV2::Spirv::FragmentStageInfo* fragment,
                                    const GcnV2::Spirv::FloatModes& float_modes,
                                    const GcnV2::Inject::Program* injection, bool table,
                                    bool table_draw_id,
                                    const GcnV2::Spirv::TessellationInfo* tess,
                                    const GcnV2::Spirv::GeometryInfo* geometry,
                                    bool multistage, bool ready, bool pulled) {
    if (!ShaderV2::Enabled() || code.empty()) {
        return;
    }
    // The plain Vs pair, and (BB_V2_MULTISTAGE) the local/hull/domain and export/geometry
    // stages of the tessellation and geometry configurations.
    switch (info.sw_stage) {
    case Shader::SwStage::Vertex:
    case Shader::SwStage::Fragment:
        break;
    case Shader::SwStage::TessellationControl:
    case Shader::SwStage::TessellationEval:
    case Shader::SwStage::Geometry:
        if (!multistage) {
            return;
        }
        break;
    default:
        return;
    }
    if (info.sw_stage == Shader::SwStage::Vertex && vertex == nullptr) {
        return; // no draw state: a vertex module without the fetch/prologue would not be one
    }
    if (info.sw_stage == Shader::SwStage::Fragment && fragment == nullptr) {
        return; // no SPI state: the entry VGPRs and VINTRP locations would be guesses
    }
    // The key names the module on disk too: the stage hash (program, stage, draw state) plus
    // the v2 module version (PipelineStore::ShaderV2ModuleKey).
    const u64 key = PipelineStore::ShaderV2ModuleKey(
        ShaderV2::StageHash(info.pgm_hash, u32(info.sw_stage), stage_state));
    if (!v2_checked.insert(key).second) {
        return;
    }
    const u32 eff_mrt =
        u32(info.mrt_mask) |
        (fragment != nullptr && fragment->motion_vectors ? (1u << Shader::MotionVectors::Output)
                                                         : 0u);
    const bool stage_scene_mip_bias = ready && info.sw_stage == Shader::SwStage::Fragment &&
                                      std::popcount(eff_mrt & 0xffu) >= 5 &&
                                      ShaderV2::ReadyMipBiasWanted() &&
                                      V2Ready::SceneMipBiasActive();
    const GcnV2::Spirv::ReadyInfo ready_info{
        .page_shift = profile.sparse_page_shift,
        .allow_images = ShaderV2::ReadyImagesWanted(),
        .verify = ShaderV2::ReadyVerifyWanted(),
        .page_cache = ShaderV2::ReadyPageCacheWanted(),
        .one_walk = ShaderV2::ReadyOneWalkWanted(),
        .srt_direct = ShaderV2::ReadySrtDirectWanted(),
        .typed_fast = ShaderV2::ReadyTypedFastWanted(),
        .typed_spec = ShaderV2::ReadyTypedSpecWanted(),
        .typed_hw = ShaderV2::ReadyTypedHwWanted() && V2Ready::FlatRootsUsable(),
        .cost = ShaderV2::ReadyCostMode(),
        .tsharp_index = V2Ready::IndexUsable(),
        .flat_roots = V2Ready::FlatRootsUsable(),
        .uniform_reads = ShaderV2::ReadyUniformReadsWanted(),
        .uniform_index = ShaderV2::ReadyUniformIndexWanted(),
        .lazy_sharp = ShaderV2::ReadyLazySharpWanted() && V2Ready::IndexUsable(),
        .index_prologue = ShaderV2::ReadyIndexPrologueWanted() && V2Ready::FlatRootsUsable(),
        .index_only = ShaderV2::ReadyIndexOnlyWanted() && V2Ready::IndexUsable() &&
                      !ShaderV2::ReadyVerifyWanted(),
        .flat_cache = ShaderV2::ReadyFlatCacheWanted() && V2Ready::FlatRootsUsable(),
        .slim_6mrt = ShaderV2::ReadySlim6MrtWanted() && V2Ready::FlatRootsUsable() &&
                     !ShaderV2::ReadyVerifyWanted(),
        .lane_ops = ShaderV2::ReadyLaneOpsWanted(),
        .scene_mip_bias = stage_scene_mip_bias,
        .smart_mip_bias = UpscalerHints::SmartMipBias(),
        .allow_motion = ShaderV2::ReadyMotionWanted(),
        .multistage = multistage && ready && ShaderV2::ReadyGeomTessWanted(),
        .gpu_flat_prep = ready && V2Ready::GpuFlatPrepUsable(),
        .motion_param_from_row =
            ready && V2Ready::GpuFlatPrepUsable() && ShaderV2::ReadyMotionParamFromRowWanted(),
        .allow_formatted = ShaderV2::ReadyFormattedWanted(),
        .uniform_flat = ShaderV2::ReadyUniformFlatWanted() && V2Ready::FlatRootsUsable(),
        .flat_only = (ShaderV2::ReadyFlatOnlyWanted() ||
                      (ready && pulled && ShaderV2::ReadyPullFlatOnlyWanted())) &&
                     V2Ready::FlatRootsUsable(),
        .bda_const = ShaderV2::ReadyBdaConstWanted(),
        .typed_lazy_window = ShaderV2::ReadyTypedLazyWindowWanted(),
        .nested_srt = ShaderV2::ReadyNestedSrtWanted() && V2Ready::FlatRootsUsable(),
    };
    const u32 subgroup_size = ShaderV2::EffectiveSubgroupSize(info, code, profile);
    auto generated = ShaderV2::Generate(info, code, ShaderV2::UserDataBinding(u32(info.sw_stage)),
                                        vertex, fragment,
                                        ready ? false : profile.needs_buffer_offsets,
                                        &float_modes, injection, table, table_draw_id,
                                        ready ? std::optional<bool>{false} : std::nullopt,
                                        subgroup_size, tess, geometry,
                                        ready ? false : multistage, ready ? &ready_info : nullptr);
    if (!generated.ok) {
        // The same reason per draw, for the pair summary: the module is compiled once per key.
        // BB_V2_READY_CENSUS: keep the detail too - ready_resource has one class per resource
        // property (V# words/usage, Shared/Gds, T#), and the census counts those per draw.
        ShaderV2::NoteModuleRefusal(key, generated.detail.empty()
                                             ? generated.reason
                                             : generated.reason + ": " + generated.detail);
        // Why the allowlist run took no program: one line per (program, stage, draw state),
        // bounded.
        static std::mutex reason_mutex;
        static std::unordered_set<u64> logged;
        std::scoped_lock lock{reason_mutex};
        if (logged.size() < 64 && logged.insert(key).second) {
            const std::string detail =
                generated.detail.empty() ? generated.reason
                                         : generated.reason + ": " + generated.detail;
            std::printf("V2 off: program %016llx stage %u: %s\n",
                        static_cast<unsigned long long>(info.pgm_hash),
                        static_cast<unsigned>(info.hw_stage), detail.c_str());
        }
        return; // ShaderV2 counted the refusal
    }
    // BB_SHADER_V2_SPIRV_DUMP=<dir>: every generated module as a .spv file for spirv-dis. The
    // module key is in the name: one program has several modules (one per draw state), and a
    // name without it made the last compiled variant overwrite the others, so two runs of the
    // same binary could show different SPIR-V for the "same" program and stage.
    static const char* spirv_dump_dir = bb_env("BB_SHADER_V2_SPIRV_DUMP");
    if (spirv_dump_dir != nullptr && !generated.spirv.empty()) {
        const std::string path = fmt::format("{}/v2_{:016x}_{}_{:016x}.spv", spirv_dump_dir,
                                             u64(info.pgm_hash), u32(info.sw_stage), key);
        if (FILE* file = std::fopen(path.c_str(), "wb")) {
            std::fwrite(generated.spirv.data(), sizeof(u32), generated.spirv.size(), file);
            std::fclose(file);
        }
        // The GCN program beside it (llvm-mc --disassemble -arch=amdgcn -mcpu=bonaire).
        const std::string gcn_path = fmt::format("{}/v2_{:016x}_{}_{:016x}.gcn", spirv_dump_dir,
                                                 u64(info.pgm_hash), u32(info.sw_stage), key);
        if (FILE* file = std::fopen(gcn_path.c_str(), "wb")) {
            std::fwrite(code.data(), sizeof(u32), code.size(), file);
            std::fclose(file);
        }
    }
    if (bb_env_on("BB_COMPILE_TRACE")) {
        std::printf("Compile: v2 module %#llx (program %#llx)\n",
                    static_cast<unsigned long long>(key),
                    static_cast<unsigned long long>(info.pgm_hash));
    }
    const vk::Device device = instance.GetDevice();
    const vk::ShaderModule module = CompileSPV(generated.spirv, device);
    SetObjectName(device, module,
                  fmt::format("{}_v2", GetShaderName(info.hw_stage, info.pgm_hash)));
    const u32 sw_stage = u32(info.sw_stage);
    const bool auto_wave32 = ShaderV2::AutoWave32Enabled() &&
                             ShaderV2::AutoWave32StageSupported(sw_stage) &&
                             subgroup_size == 32 && profile.SubgroupSize(sw_stage) != 32;
    // Kept for the next start; a write failure leaves the translator to run again, not the game.
    if (!ready) PipelineStore::SaveShaderV2Module(info, sw_stage, stage_state,
                                      std::move(generated.spirv), generated.descriptors,
                                      generated.interp, generated.motion, generated.table,
                                      generated.uses_flat_ud, generated.upscale,
                                      generated.table_draw_id, generated.elided_tcs_factors,
                                      auto_wave32);
    // The record the module is translated from again (shader_rebuild.cpp): the code, the stage's
    // draw state and the run's switches. An injected module is not recorded: its content comes
    // from the mod's file at run time, and an injected pipeline is never saved either.
    // A multi-stage module is not recorded for rebuilding: its stage state is the whole
    // pipeline's draw state (tessellation constants, ring map), not one stage's vertex/SPI
    // info, and a plain rebuild would not reproduce the tessellation/geometry modules.
    if (!ready && injection == nullptr && !multistage &&
        (info.sw_stage == Shader::SwStage::Vertex ||
         info.sw_stage == Shader::SwStage::Fragment)) {
        PipelineStore::SaveShaderV2Input(info, sw_stage, stage_state, vertex, fragment,
                                         float_modes, generated.bindless, table, code,
                                         generated.table_draw_id, auto_wave32);
    }
    V2ProgramModule compiled{module, std::move(generated.descriptors), generated.interp,
                             generated.motion, generated.table, generated.uses_flat_ud,
                             generated.upscale};
    compiled.table_draw_id = generated.table_draw_id;
    compiled.ready = ready;
    compiled.stage_state = stage_state;
    compiled.ready_root_mask = generated.ready_root_mask;
    compiled.ready_cpu_root_mask = generated.ready_cpu_root_mask;
    compiled.ready_const_only_root_mask = generated.ready_const_only_root_mask;
    compiled.ready_root_bytes = generated.ready_root_bytes;
    compiled.ready_nested_srts = std::move(generated.ready_nested_srts);
    compiled.ready_sharp_ud_mask = generated.ready_sharp_ud_mask;
    compiled.ready_force_degamma = generated.ready_force_degamma;
    compiled.ready_scene_mip_bias = generated.ready_scene_mip_bias;
    compiled.ready_resources = std::move(generated.ready_resources);
    compiled.elided_tcs_factors = generated.elided_tcs_factors;
    compiled.subgroup_size = subgroup_size;
    compiled.auto_wave32 = auto_wave32;
    ShaderV2::NoteModuleSubgroupSize(key, subgroup_size, auto_wave32);
    // BB_GNM_READY_CAPTURE_KEY / BB_V2_READY_DRAW_POOL: publication is not here. Translation
    // happens before the draw-time gates, and a variant published here could name a pulled stage
    // the gates then refuse. PipelineCache::ReadyModule publishes the variant that passed them.
    std::unique_lock lk{v2_mutex};
    v2_modules.emplace(key, std::move(compiled));
}

const V2ProgramModule* PipelineCache::FindV2ModuleByKey(u64 key) const {
    std::shared_lock lk{v2_mutex};
    const auto it = v2_modules.find(key);
    return it != v2_modules.end() ? &it->second : nullptr;
}

void PipelineCache::TryV2Stages(PipelineSelection& selection) {
    auto& key = selection.graphics_key;
    key.v2_stages = 0;
    selection.v2_descriptors.fill(nullptr);
    selection.v2_motion.fill(nullptr);
    selection.v2_upscale.fill({});
    selection.v2_backing = {};
    selection.v2_mod_push = false;
    selection.v2_table_draw_id = false;
    selection.v2_elided_tcs_factors = 0;
    selection.v2_mod_params = {};
    selection.v2_ready_stage_states.fill(0);
    selection.v2_ready_gate_states.fill(0);
    selection.v2_ready_root_masks.fill(0);
    selection.v2_ready_cpu_root_masks.fill(0);
    selection.v2_ready_const_only_root_masks.fill(0);
    selection.v2_ready_root_bytes = {};
    selection.v2_ready_force_degamma.fill(false);
    selection.v2_ready_has_images = false;
    selection.v2_ready_scene_mip_bias = false;
    selection.ready_refusal = ShaderV2::ReadyRefusal::NotV2;
    selection.ready_refusal_stage = 0xFF;
    selection.ready_refusal_detail = 0;
    if (!GcnV2::Inject::Active()) {
        // A one-time look at the mods: which programs carry an injection, while the old path
        // is what runs. Never a per-draw filesystem lookup.
        static const bool announced = [] {
            GcnV2::Inject::ReportUnsupported(0);
            return true;
        }();
        (void)announced;
    }
    if (!ShaderV2::Enabled() || !selection.regs) {
        return;
    }
    // Draw-preparation workers run the same gate so a prepared pipeline key names the v2
    // stages; they never translate a module (the GPU thread owns v2_modules' inserts and the
    // statistics), so they only see the modules already in the cache.
    const bool worker = selection.worker != nullptr;
    // What the stage's selection hash was before the v2 modules replaced it: the preload needs
    // the old Program::info behind each v2 stage.
    const auto old_hashes = key.stage_hashes;
    const auto& regs = *selection.regs;
    const auto* vs = selection.infos[u32(Shader::SwStage::Vertex)];
    const auto* fs = selection.infos[u32(Shader::SwStage::Fragment)];
    // The record's key (ReadyKeyShadow::Build) names the variant this gate actually picked, per
    // (program address, stage, draw conditions). The admission table keeps publishing only Ready
    // variants; this side table is the record's read-only oracle and changes nothing here. The
    // memo inside the publication skips a repeated choice of the same variant.
    const auto publish_chosen = [&](const GraphicsPipelineKey& chosen, const V2ProgramModule* vs_mod,
                                    const V2ProgramModule* fs_mod, bool ready, bool table_pair,
                                    bool pulled, bool mod_push, u64 vs_state,
                                    u64 fs_state) {
        if (!ReadyKeyShadow::Enabled() && !ReadyDrawPool::Enabled() &&
            !PassRecord::Enabled()) {
            return;
        }
        const u32 conditions = (u32(chosen.prim_type) & 0x1Fu) |
                               (fs != nullptr ? BbGnmReady::kChosenHasPs : 0u) |
                               (selection.indirect ? BbGnmReady::kChosenIndirect : 0u) |
                               (selection.motion ? BbGnmReady::kChosenMotion : 0u);
        const auto publish_stage = [&](u32 stage, const V2ProgramModule* mod, u64 state,
                                       bool stage_pulled, bool stage_mod_push) {
            if (chosen.stage_hashes[stage] == 0) {
                return;
            }
            u32 flags = 0;
            u32 bits = 0;
            if (mod != nullptr) {
                bits |= 1u << stage;
                if (mod->ready) {
                    flags |= BbGnmReady::kStageReady;
                }
                if (mod->table) {
                    flags |= BbGnmReady::kStageTable;
                }
                if (stage_pulled) {
                    flags |= BbGnmReady::kStageVertexPulled;
                }
                if (mod->uses_flat_ud) {
                    flags |= BbGnmReady::kStageFlatUd;
                    bits |= Shader::AbiV2::FlatStageBit(stage);
                }
            }
            if (ready) {
                bits |= Shader::AbiV2::ReadyStageBit;
            }
            if (ready && stage_pulled) {
                bits |= Shader::AbiV2::VertexPullStageBit;
            }
            if (table_pair) {
                bits |= Shader::AbiV2::TableStageBit;
            }
            if (mod_push) {
                bits |= Shader::AbiV2::ModPushStageBit;
            }
            const u64 address =
                stage == u32(Shader::SwStage::Vertex)
                    ? reinterpret_cast<u64>(regs.vs_program.Address())
                    : reinterpret_cast<u64>(regs.ps_program.Address());
            BbGnmReady::ChosenStageInfo info{
                .pgm_addr = address,
                .pgm_hash = stage == u32(Shader::SwStage::Vertex)
                                ? (vs != nullptr ? vs->pgm_hash : 0)
                                : (fs != nullptr ? fs->pgm_hash : 0),
                .stage_state = mod != nullptr ? mod->stage_state : state,
                .stage_hash = u64(chosen.stage_hashes[stage]),
                .sw_stage = stage,
                .flags = flags,
                .v2_bits = bits,
                .conditions = conditions,
                .valid = true,
            };
            BbGnmReady::PublishChosenStage(info);
        };
        publish_stage(u32(Shader::SwStage::Vertex), vs_mod, vs_state, pulled, mod_push);
        publish_stage(u32(Shader::SwStage::Fragment), fs_mod, fs_state, false, false);
    };
    using Vgt = Gcn::ShaderStageEnable::VgtStages;
    if (regs.stage_enable.raw != Vgt::Vs) {
        selection.ready_refusal = ShaderV2::ReadyRefusal::StageMode;
        selection.ready_refusal_stage = 0xFF;
        // BB_V2_MULTISTAGE: the LsHs and EsGs configurations translate as a whole pipeline (the
        // local/export program as the vertex stage, the hull/domain or geometry programs around
        // it). The combined LsHsEsGs configuration is not modelled yet.
        if ((regs.stage_enable.raw == Vgt::LsHs || regs.stage_enable.raw == Vgt::EsGs) &&
            !bb_env_off("BB_V2_MULTISTAGE")) {
            TryV2MultiStage(selection);
            return;
        }
        // The v2 modules implement the plain vertex and fragment stages only: in the other
        // configurations the vertex program runs as an export/local shader next to its geometry,
        // hull or tessellation stages. Counted per pair and mode so the class is not silently
        // left out of the deny reasons.
        if (!worker) {
            const std::string reason =
                fmt::format("stage_mode_{:02x}", u32(regs.stage_enable.raw));
            ShaderV2::NotePairDraw(vs != nullptr ? vs->pgm_hash : 0,
                                   fs != nullptr ? fs->pgm_hash : 0, reason);
        }
        return;
    }
    if (vs == nullptr) {
        selection.ready_refusal = ShaderV2::ReadyRefusal::MissingStage;
        selection.ready_refusal_stage = 0xFF;
        const std::string reason = fs == nullptr ? "missing_stage_both" : "missing_stage_vs";
        if (!worker) {
            ShaderV2::NotePair(false, reason);
            ShaderV2::NotePairDraw(0, fs != nullptr ? fs->pgm_hash : 0, reason);
        }
        return;
    }
    // The vertex module depends on the fetch shader and the old prologue/epilogue registers:
    // build that state first. Without it there is no equivalent module, so the VS stays old and
    // the refusal is counted (the fragment stage can still go through v2 alone).
    std::string vs_reason;
    GcnV2::Spirv::VertexStageInfo vs_state{};
    u64 vs_state_hash = 0;
    bool vs_pulled = false; ///< BB_V2_READY_VERTEX_PULL: the Ready vertex module is the pulled one
    GcnV2::Spirv::FloatModes vs_float_modes{};
    const auto vs_code = Gcn::GetParams(regs.vs_program).code;
    // The key half of the stage state, shared with the remembered selection: a v1 permutation
    // does not name every field of the v2 module (the exact T# class and attribute format).
    const bool vs_state_ok = ShaderV2::ModuleStageState(
        *vs, selection.runtime_infos[u32(Shader::SwStage::Vertex)], profile,
        regs.vs_output_control, regs.clip_user_data, vs_code, vs_state_hash, &vs_state, nullptr,
        &vs_float_modes, vs_reason);
    if (!vs_state_ok) {
        selection.ready_refusal = ShaderV2::ReadyRefusal::VsState;
        selection.ready_refusal_stage = u32(Shader::SwStage::Vertex);
        // A copy: the pair detail below names the reason for a not_generated draw.
        if (!worker) {
            ShaderV2::NoteRefusal(vs_reason);
        }
    }
    // The mod's injection of this vertex program (BB_SHADER_V2=on only). Its content hash is
    // part of the module key, so an edited file is a new module and pipeline next frame; a
    // program with no injection never reaches Find (Empty is the scanned state).
    const GcnV2::Inject::Program* injection = nullptr;
    if (vs_state_ok && ShaderV2::Allowed(vs->pgm_hash)) {
        GcnV2::Inject::Poll();
        if (!GcnV2::Inject::Empty()) {
            injection = GcnV2::Inject::Find(vs->pgm_hash);
            if (injection != nullptr &&
                (!injection->valid ||
                 instance.MaxPushConstants() <
                     Shader::AbiV2::ModPushOffset + Shader::AbiV2::ModPushSize)) {
                injection = nullptr;
            }
        }
    }
    vs_state_hash = GcnV2::Inject::StageState(injection, vs_state_hash);
    if (injection != nullptr) {
        selection.ready_refusal = ShaderV2::ReadyRefusal::Injection;
        selection.ready_refusal_stage = u32(Shader::SwStage::Vertex);
    }
    // A rect/quad list is drawn through generated tessellation stages. They are the reason
    // BB_V2_TABLE_DRAW_ID cannot pass its flat row varying through the vertex stage, and the
    // Ready pair admits the configuration only behind BB_V2_READY_RECT_QUAD.
    const bool row_crosses_generated_tessellation =
        key.prim_type == Gcn::PrimitiveType::RectList ||
        key.prim_type == Gcn::PrimitiveType::QuadList;
    if (fs == nullptr) {
        // A draw with no fragment program: the old pipeline has no fragment stage either, and a
        // v2 vertex module alone can drive the same depth-only pass. The absent stage is the old
        // one (nothing is bound), so only the vertex module's own state is paired.
        const auto refuse_vertex = [&](std::string reason) {
            if (worker) {
                return;
            }
            ShaderV2::NotePair(false, reason);
            ShaderV2::NotePairDraw(vs->pgm_hash, 0, std::move(reason));
        };
        if (!vs_state_ok) {
            refuse_vertex("missing_ps_vs_state: " + vs_reason);
            return;
        }
        if (!worker) {
            CompileV2Module(*vs, Gcn::GetParams(regs.vs_program).code, vs_state_hash, &vs_state,
                            nullptr, vs_float_modes, injection);
        }
        u64 vs_key = PipelineStore::ShaderV2ModuleKey(
            ShaderV2::StageHash(vs->pgm_hash, u32(vs->sw_stage), vs_state_hash));
        const auto* vs_module =
            ShaderV2::Allowed(vs->pgm_hash) ? FindV2ModuleByKey(vs_key) : nullptr;
        ShaderV2::ReadyRefusal ready_refusal = ShaderV2::ReadyRefusal::Unknown;
        // The generated tessellation stages do not read the Ready push block, so the Ready
        // vertex module alone is a valid producer for them (BB_V2_READY_RECT_QUAD).
        const bool ready_attempt = (!selection.motion || ShaderV2::ReadyMotionWanted()) &&
                                   !selection.indirect && injection == nullptr &&
                                   (!row_crosses_generated_tessellation ||
                                    ShaderV2::ReadyRectQuadWanted());
        if (!ready_attempt) {
            if (selection.motion && !ShaderV2::ReadyMotionWanted()) {
                selection.ready_refusal = ShaderV2::ReadyRefusal::Motion;
            } else if (selection.indirect) {
                selection.ready_refusal = ShaderV2::ReadyRefusal::Indirect;
            } else if (injection != nullptr) {
                selection.ready_refusal = ShaderV2::ReadyRefusal::Injection;
            } else {
                selection.ready_refusal = ShaderV2::ReadyRefusal::RowTessellation;
            }
            selection.ready_refusal_stage = u32(Shader::SwStage::Vertex);
        } else {
            u64 ready_key = 0;
            if (const auto* ready = ReadyVertexModule(*vs, vs_code, vs_state_hash, vs_state,
                                                      vs_float_modes, worker, ready_key,
                                                      vs_pulled, &ready_refusal)) {
                vs_module = ready;
                vs_key = ready_key;
            } else {
                selection.ready_refusal = ready_refusal;
                selection.ready_refusal_stage = u32(Shader::SwStage::Vertex);
                selection.ready_refusal_detail = u8(ShaderV2::ReadyResourceDetailOf(
                    ShaderV2::ModuleRefusal(ready_key)));
            }
        }
        if (vs_module == nullptr) {
            refuse_vertex("missing_ps_not_generated:vs " + ShaderV2::ModuleRefusal(vs_key));
            if (selection.ready_refusal == ShaderV2::ReadyRefusal::Unknown) {
                selection.ready_refusal = ShaderV2::ReadyRefusal::NoModule;
            }
            return;
        }
        // A draw whose clip distances are emulated (a host without clip distances, user clip
        // planes) gets the generated discard fragment shader in GraphicsPipeline::Build
        // (EmitDiscardFragmentShader), exactly as the old path does, so the depth-only pair
        // needs no refusal of its own here.
        std::string reason;
        if (!ShaderV2::PairCompatibleVertex(
                *vs, selection.runtime_infos[u32(Shader::SwStage::Vertex)], reason)) {
            refuse_vertex(std::move(reason));
            return;
        }
        selection.modules[u32(Shader::SwStage::Vertex)] = vs_module->module;
        key.stage_hashes[u32(Shader::SwStage::Vertex)] = vs_key;
        selection.v2_backing[u32(Shader::SwStage::Vertex)] =
            old_hashes[u32(Shader::SwStage::Vertex)];
        key.v2_stages = 1u << u32(Shader::SwStage::Vertex);
        if (vs_module->ready) {
            key.v2_stages |= Shader::AbiV2::ReadyStageBit;
            selection.ready_refusal = ShaderV2::ReadyRefusal::None;
            selection.ready_refusal_stage = u32(Shader::SwStage::Vertex);
        }
        if (vs_module->ready && vs_pulled) key.v2_stages |= Shader::AbiV2::VertexPullStageBit;
        if (vs_module->uses_flat_ud) {
            key.v2_stages |= Shader::AbiV2::FlatStageBit(u32(Shader::SwStage::Vertex));
        }
        if (injection != nullptr) {
            key.v2_stages |= Shader::AbiV2::ModPushStageBit;
            selection.v2_mod_push = true;
            selection.v2_mod_params = injection->params;
        }
        if (!worker) {
            publish_chosen(key, vs_module, nullptr, vs_module->ready, false, vs_pulled,
                           injection != nullptr, vs_state_hash, 0);
        }
        selection.v2_descriptors[u32(Shader::SwStage::Vertex)] = &vs_module->descriptors;
        selection.v2_motion[u32(Shader::SwStage::Vertex)] = &vs_module->motion;
        selection.v2_upscale[u32(Shader::SwStage::Vertex)] = vs_module->upscale;
        if (vs_module->ready) {
            selection.v2_ready_stage_states[u32(Shader::SwStage::Vertex)] = vs_module->stage_state;
            selection.v2_ready_root_masks[u32(Shader::SwStage::Vertex)] = vs_module->ready_root_mask;
            selection.v2_ready_cpu_root_masks[u32(Shader::SwStage::Vertex)] =
                vs_module->ready_cpu_root_mask;
            selection.v2_ready_const_only_root_masks[u32(Shader::SwStage::Vertex)] =
                vs_module->ready_const_only_root_mask;
            selection.v2_ready_root_bytes[u32(Shader::SwStage::Vertex)] = vs_module->ready_root_bytes;
            selection.v2_ready_nested_srts[u32(Shader::SwStage::Vertex)] =
                vs_module->ready_nested_srts;
            selection.v2_ready_force_degamma[u32(Shader::SwStage::Vertex)] =
                vs_module->ready_force_degamma;
            selection.v2_ready_has_images = !vs_module->ready_resources.empty();
        }
        if (worker) {
            return;
        }
        ShaderV2::NotePair(true, {});
        // One line per program: how many depth-only draws now use a v2 vertex module is the
        // change this slice is measured by.
        static std::mutex depth_mutex;
        static std::unordered_set<u64> depth_logged;
        std::scoped_lock depth_lock{depth_mutex};
        if (depth_logged.size() < 32 && depth_logged.insert(vs->pgm_hash).second) {
            std::printf("V2 on: depth-only pair vs %016llx (no ps) bound to the v2 vertex module "
                        "(z %u stencil %u mrt %x samples %u depth %u write %u stencil_test %u)\n",
                        static_cast<unsigned long long>(vs->pgm_hash), u32(key.z_format),
                        u32(key.stencil_format), key.mrt_mask, u32(key.num_samples),
                        u32(regs.depth_control.depth_enable),
                        u32(regs.depth_control.depth_write_enable),
                        u32(regs.depth_control.stencil_enable));
        }
        return;
    }
    // The refused draw is counted per program pair, and the pair summary names the module
    // refusal behind a missing module: which pair carries plan_buffer/plan_table is the unit
    // the next slice is chosen from.
    const auto refuse = [&](std::string reason) {
        if (worker) {
            return;
        }
        ShaderV2::NotePair(false, reason);
        ShaderV2::NotePairDraw(vs->pgm_hash, fs->pgm_hash, std::move(reason));
        if (selection.ready_refusal == ShaderV2::ReadyRefusal::Unknown ||
            selection.ready_refusal == ShaderV2::ReadyRefusal::NotV2) {
            selection.ready_refusal = ShaderV2::ReadyRefusal::ModuleOther;
        }
    };
    if (vs_state_ok) {
        selection.ready_refusal = ShaderV2::ReadyRefusal::Unknown;
        selection.ready_refusal_stage = 0xFF;
    }
    if (!worker) {
        CompileV2Module(*vs, Gcn::GetParams(regs.vs_program).code, vs_state_hash,
                        vs_state_ok ? &vs_state : nullptr, nullptr, vs_float_modes, injection);
    }
    // The fragment module depends on the draw's SPI_PS_INPUT_ADDR/ENA and SPI_PS_INPUT_CNTL
    // state: the old prologue's entry VGPRs and the inputs' locations are module content.
    std::string fs_reason;
    GcnV2::Spirv::FragmentStageInfo fs_state{};
    u64 fs_state_hash = 0;
    GcnV2::Spirv::FloatModes fs_float_modes{};
    const auto fs_code = Gcn::GetParams(regs.ps_program).code;
    // The same state TryRememberedSelection compares (BUFFER_*_FORMAT_* formats, the FP modes,
    // the constant-table formats and the bindless switch are all module content).
    const bool fs_state_ok = ShaderV2::ModuleStageState(
        *fs, selection.runtime_infos[u32(Shader::SwStage::Fragment)], profile,
        regs.vs_output_control, regs.clip_user_data, fs_code, fs_state_hash, nullptr, &fs_state,
        &fs_float_modes, fs_reason);
    if (!fs_state_ok) {
        if (vs_state_ok) {
            selection.ready_refusal = ShaderV2::ReadyRefusal::FsState;
            selection.ready_refusal_stage = u32(Shader::SwStage::Fragment);
        }
        if (!worker) {
            ShaderV2::NoteRefusal(fs_reason);
        }
    }
    const auto& fs_runtime = selection.runtime_infos[u32(Shader::SwStage::Fragment)];
    if (!worker) {
        CompileV2Module(*fs, fs_code, fs_state_hash, nullptr,
                        fs_state_ok ? &fs_state : nullptr, fs_float_modes);
    }
    // BB_V2_TABLE: the module's push block is only the row index and its V# buffers come from
    // the row, so a table pair needs both stages: the row names both halves and a mixed
    // table/old pair would read the other stage's push words from the wrong place.
    const bool table = ShaderV2::TableWanted();
    // BB_V2_TABLE_DRAW_ID: the vertex stage adds gl_DrawID to the pushed row, and the fragment
    // stage reads the row from a flat varying the vertex stage writes. Without the feature a
    // table module keeps the pushed row (the shader cannot read the builtin at all).
    // A rect/quad list is drawn through generated tessellation stages: the generated TES does
    // not declare the row's varying, so the fragment input at TableRowLocation would have no
    // producer in front of it (VUID-RuntimeSpirv-OpEntryPoint-08743). Such a pair keeps the
    // pushed row.
    const bool table_draw_id = table && profile.supports_shader_draw_parameters &&
                               !bb_env_off("BB_V2_TABLE_DRAW_ID") && !selection.indirect &&
                               !row_crosses_generated_tessellation;
    if (table && !worker) {
        if (vs_state_ok) {
            CompileV2Module(*vs, Gcn::GetParams(regs.vs_program).code,
                            ShaderV2::TableStageState(vs_state_hash, true, table_draw_id),
                            &vs_state, nullptr, vs_float_modes, injection, true, table_draw_id);
        }
        if (fs_state_ok) {
            CompileV2Module(*fs, Gcn::GetParams(regs.ps_program).code,
                            ShaderV2::TableStageState(fs_state_hash, true, table_draw_id), nullptr,
                            &fs_state, fs_float_modes, nullptr, true, table_draw_id);
        }
    }
    u64 vs_key = PipelineStore::ShaderV2ModuleKey(
        ShaderV2::StageHash(vs->pgm_hash, u32(vs->sw_stage), vs_state_hash));
    u64 fs_key = PipelineStore::ShaderV2ModuleKey(
        ShaderV2::StageHash(fs->pgm_hash, u32(fs->sw_stage), fs_state_hash));
    // A cached module does not override the allowlist: a run with a limited list must not bind
    // what an earlier ALLOW=all run left on disk.
    const auto* vs_module = vs_state_ok && ShaderV2::Allowed(vs->pgm_hash)
                                ? FindV2ModuleByKey(vs_key)
                                : nullptr;
    const auto* fs_module = ShaderV2::Allowed(fs->pgm_hash) ? FindV2ModuleByKey(fs_key) : nullptr;
    // The translator, not this gate, decides whether a module can read the row (a written or
    // formatted V# keeps the descriptor). Both stages must have accepted it.
    u64 vs_table_key = 0;
    u64 fs_table_key = 0;
    const V2ProgramModule* vs_table_module = nullptr;
    const V2ProgramModule* fs_table_module = nullptr;
    bool table_pair = false;
    if (table && vs_state_ok && fs_state_ok && ShaderV2::Allowed(vs->pgm_hash) &&
        ShaderV2::Allowed(fs->pgm_hash)) {
        vs_table_key = PipelineStore::ShaderV2ModuleKey(ShaderV2::StageHash(
            vs->pgm_hash, u32(vs->sw_stage),
            ShaderV2::TableStageState(vs_state_hash, true, table_draw_id)));
        fs_table_key = PipelineStore::ShaderV2ModuleKey(ShaderV2::StageHash(
            fs->pgm_hash, u32(fs->sw_stage),
            ShaderV2::TableStageState(fs_state_hash, true, table_draw_id)));
        vs_table_module = FindV2ModuleByKey(vs_table_key);
        fs_table_module = FindV2ModuleByKey(fs_table_key);
        // A series row (gl_DrawID) only works when both stages address the row the same way:
        // a cached module of the other mode would read the wrong words.
        table_pair = vs_table_module != nullptr && fs_table_module != nullptr &&
                     vs_table_module->table && fs_table_module->table &&
                     vs_table_module->table_draw_id == fs_table_module->table_draw_id;
    }
    if (vs_module == nullptr && fs_module == nullptr) {
        if (worker) {
            return;
        }
        ShaderV2::NotePair(false, "not_generated");
        const std::string vs_why = vs_state_ok ? ShaderV2::ModuleRefusal(vs_key) : vs_reason;
        const std::string fs_why = ShaderV2::ModuleRefusal(fs_key);
        std::string detail = "not_generated";
        if (!vs_why.empty()) {
            detail += ":vs " + vs_why;
        }
        if (!fs_why.empty()) {
            detail += ":ps " + fs_why;
        }
        ShaderV2::NotePairDraw(vs->pgm_hash, fs->pgm_hash, std::move(detail));
        return;
    }
    // The v2 fragment module writes the object motion vector (EmitFragmentMotion).
    // BB_V2_REFUSE_FS_MOTION=1 keeps the v1 fragment module on such draws (the legacy refusal): a
    // motion draw then reads the v2 vertex module's motion varyings at locations 30/31 and binds
    // the v2 vertex stage instead of refusing the whole pair. A table pair has no old/table
    // mixture: the motion draw drops the fragment stage, so it falls back to the
    // descriptor-bound pair instead.
    static const bool refuse_fs_motion = bb_env_on("BB_V2_REFUSE_FS_MOTION");
    if (refuse_fs_motion && table_pair && fs_runtime.hw.fs.motion_vectors) {
        table_pair = false;
    }
    if (refuse_fs_motion && vs_module != nullptr && fs_module != nullptr &&
        fs_runtime.hw.fs.motion_vectors) {
        fs_module = nullptr;
    }
    if (table_pair) {
        vs_module = vs_table_module;
        fs_module = fs_table_module;
        vs_key = vs_table_key;
        fs_key = fs_table_key;
    }
    bool ready_pair = false;
    // BB_V2_READY_RECT_QUAD: the generated RectListTCS/QuadListTCS/PassthroughTES stages only
    // interpolate gl_PerVertex and the fragment inputs; the Ready pair needs neither the push
    // row nor a synthetic varying between its own VS and FS, so a rect/quad draw may take it.
    const bool ready_attempt = vs_state_ok && fs_state_ok &&
                               (!selection.motion || ShaderV2::ReadyMotionWanted()) &&
                               !selection.indirect && injection == nullptr &&
                               (!row_crosses_generated_tessellation ||
                                ShaderV2::ReadyRectQuadWanted());
    if (ready_attempt) {
        u64 ready_vs_key = 0, ready_fs_key = 0;
        ShaderV2::ReadyRefusal vs_refusal = ShaderV2::ReadyRefusal::Unknown;
        ShaderV2::ReadyRefusal fs_refusal = ShaderV2::ReadyRefusal::Unknown;
        const auto* ready_vs = ReadyVertexModule(*vs, vs_code, vs_state_hash, vs_state,
                                                 vs_float_modes, worker, ready_vs_key, vs_pulled,
                                                 &vs_refusal);
        const auto* ready_fs = ReadyModule(*fs, fs_code, fs_state_hash, nullptr, &fs_state,
                                           fs_float_modes, worker, ready_fs_key, &fs_refusal);
        if (ready_vs && ready_fs) {
            vs_module = ready_vs;
            fs_module = ready_fs;
            vs_key = ready_vs_key;
            fs_key = ready_fs_key;
            table_pair = false;
            ready_pair = true;
        } else if (ready_vs == nullptr) {
            selection.ready_refusal = vs_refusal;
            selection.ready_refusal_stage = u32(Shader::SwStage::Vertex);
            selection.ready_refusal_detail = u8(ShaderV2::ReadyResourceDetailOf(
                ShaderV2::ModuleRefusal(ready_vs_key)));
        } else {
            selection.ready_refusal = fs_refusal;
            selection.ready_refusal_stage = u32(Shader::SwStage::Fragment);
            selection.ready_refusal_detail = u8(ShaderV2::ReadyResourceDetailOf(
                ShaderV2::ModuleRefusal(ready_fs_key)));
        }
    } else if (vs_state_ok && fs_state_ok) {
        if (selection.motion && !ShaderV2::ReadyMotionWanted()) {
            selection.ready_refusal = ShaderV2::ReadyRefusal::Motion;
        } else if (selection.indirect) {
            selection.ready_refusal = ShaderV2::ReadyRefusal::Indirect;
        } else if (injection != nullptr) {
            selection.ready_refusal = ShaderV2::ReadyRefusal::Injection;
        } else {
            selection.ready_refusal = ShaderV2::ReadyRefusal::RowTessellation;
        }
        selection.ready_refusal_stage = u32(Shader::SwStage::Vertex);
    }
    // Under pure v2 there is no old module to fall back to: a stage the front end filled
    // (selection.infos, not selection.modules, which TryV2Stages has not filled yet) needs its v2
    // module, or the whole draw is left to FillGraphicsPipelineKey, which skips it with a warning.
    // The interfaces must still agree (PairCompatible) when only some stages are replaced.
    if (vs_module == nullptr && selection.infos[u32(Shader::SwStage::Vertex)] != nullptr) {
        refuse("missing_vertex_module");
        return;
    }
    if (fs_module == nullptr && selection.infos[u32(Shader::SwStage::Fragment)] != nullptr) {
        refuse("missing_fragment_module");
        return;
    }
    std::string reason;
    u32 stages = 0;
    if (vs_module != nullptr) {
        stages |= 1u << u32(Shader::SwStage::Vertex);
        if (vs_module->uses_flat_ud) {
            stages |= Shader::AbiV2::FlatStageBit(u32(Shader::SwStage::Vertex));
        }
    }
    if (fs_module != nullptr) {
        stages |= 1u << u32(Shader::SwStage::Fragment);
    }
    if (!ShaderV2::PairCompatible(*vs, selection.runtime_infos[u32(Shader::SwStage::Vertex)], *fs,
                                  selection.runtime_infos[u32(Shader::SwStage::Fragment)],
                                  selection.graphics_key.color_buffers, profile,
                                  regs.vs_output_control, stages,
                                  fs_module != nullptr ? fs_module->interp
                                                       : ShaderV2::FragmentInterface{},
                                  reason)) {
        refuse(std::move(reason));
        return;
    }
    if (vs_module != nullptr) {
        selection.modules[u32(Shader::SwStage::Vertex)] = vs_module->module;
        key.stage_hashes[u32(Shader::SwStage::Vertex)] = vs_key;
        selection.v2_backing[u32(Shader::SwStage::Vertex)] =
            old_hashes[u32(Shader::SwStage::Vertex)];
        stages |= 1u << u32(Shader::SwStage::Vertex);
    }
    if (fs_module != nullptr) {
        selection.modules[u32(Shader::SwStage::Fragment)] = fs_module->module;
        key.stage_hashes[u32(Shader::SwStage::Fragment)] = fs_key;
        selection.v2_backing[u32(Shader::SwStage::Fragment)] =
            old_hashes[u32(Shader::SwStage::Fragment)];
        stages |= 1u << u32(Shader::SwStage::Fragment);
        if (fs_module->uses_flat_ud) {
            stages |= Shader::AbiV2::FlatStageBit(u32(Shader::SwStage::Fragment));
        }
    }
    // The injection lives in the vertex module: with no vertex module the layout must not
    // declare the block.
    if (injection != nullptr && vs_module != nullptr) {
        stages |= Shader::AbiV2::ModPushStageBit;
        selection.v2_mod_push = true;
        selection.v2_mod_params = injection->params;
    }
    key.v2_stages = stages | (table_pair ? Shader::AbiV2::TableStageBit : 0u) |
                    (ready_pair ? Shader::AbiV2::ReadyStageBit : 0u) |
                    (ready_pair && vs_pulled ? Shader::AbiV2::VertexPullStageBit : 0u);
    if (!worker) {
        publish_chosen(key, vs_module, fs_module, ready_pair, table_pair, vs_pulled,
                       injection != nullptr && vs_module != nullptr, vs_state_hash, fs_state_hash);
    }
    selection.v2_table_draw_id = table_pair && table_draw_id;
    if (ready_pair) {
        selection.ready_refusal = ShaderV2::ReadyRefusal::None;
        selection.v2_ready_stage_states[u32(Shader::SwStage::Vertex)] = vs_module->stage_state;
        selection.v2_ready_stage_states[u32(Shader::SwStage::Fragment)] = fs_module->stage_state;
        selection.v2_ready_root_masks[u32(Shader::SwStage::Vertex)] = vs_module->ready_root_mask;
        selection.v2_ready_root_masks[u32(Shader::SwStage::Fragment)] = fs_module->ready_root_mask;
        selection.v2_ready_cpu_root_masks[u32(Shader::SwStage::Vertex)] =
            vs_module->ready_cpu_root_mask;
        selection.v2_ready_cpu_root_masks[u32(Shader::SwStage::Fragment)] =
            fs_module->ready_cpu_root_mask;
        selection.v2_ready_const_only_root_masks[u32(Shader::SwStage::Vertex)] =
            vs_module->ready_const_only_root_mask;
        selection.v2_ready_const_only_root_masks[u32(Shader::SwStage::Fragment)] =
            fs_module->ready_const_only_root_mask;
        selection.v2_ready_root_bytes[u32(Shader::SwStage::Vertex)] = vs_module->ready_root_bytes;
        selection.v2_ready_root_bytes[u32(Shader::SwStage::Fragment)] = fs_module->ready_root_bytes;
        selection.v2_ready_nested_srts[u32(Shader::SwStage::Vertex)] = vs_module->ready_nested_srts;
        selection.v2_ready_nested_srts[u32(Shader::SwStage::Fragment)] = fs_module->ready_nested_srts;
        selection.v2_ready_force_degamma[u32(Shader::SwStage::Vertex)] =
            vs_module->ready_force_degamma;
        selection.v2_ready_force_degamma[u32(Shader::SwStage::Fragment)] =
            fs_module->ready_force_degamma;
        selection.v2_ready_has_images =
            !vs_module->ready_resources.empty() || !fs_module->ready_resources.empty();
        selection.v2_ready_scene_mip_bias = fs_module->ready_scene_mip_bias;
    }
    selection.v2_descriptors[u32(Shader::SwStage::Vertex)] = vs_module != nullptr
                                                                 ? &vs_module->descriptors
                                                                 : nullptr;
    selection.v2_motion[u32(Shader::SwStage::Vertex)] =
        vs_module != nullptr ? &vs_module->motion : nullptr;
    selection.v2_descriptors[u32(Shader::SwStage::Fragment)] = fs_module != nullptr
                                                                   ? &fs_module->descriptors
                                                                   : nullptr;
    selection.v2_motion[u32(Shader::SwStage::Fragment)] =
        fs_module != nullptr ? &fs_module->motion : nullptr;
    if (vs_module != nullptr) {
        selection.v2_upscale[u32(Shader::SwStage::Vertex)] = vs_module->upscale;
    }
    if (fs_module != nullptr) {
        selection.v2_upscale[u32(Shader::SwStage::Fragment)] = fs_module->upscale;
    }
    if (worker) {
        return; // the key is all that is prepared; the GPU thread counts and logs
    }
    ShaderV2::NotePair(true, {});
    // Which pair first drew on v2: the allowlist for a limited run comes from these lines.
    static std::mutex log_mutex;
    static std::unordered_set<u64> logged;
    static std::atomic<u32> log_count{0};
    const u64 pair = HashCombine(vs->pgm_hash, fs->pgm_hash);
    std::scoped_lock lock{log_mutex};
    if (logged.insert(pair).second && log_count.fetch_add(1) < 32) {
        std::printf("V2 on: pair vs %016llx%s ps %016llx%s bound (descriptors vs %zu ps %zu)\n",
                    static_cast<unsigned long long>(vs->pgm_hash),
                    vs_module != nullptr ? " v2" : " old",
                    static_cast<unsigned long long>(fs->pgm_hash),
                    fs_module != nullptr ? " v2" : " old", vs_module != nullptr
                                                               ? vs_module->descriptors.size()
                                                               : 0,
                    fs_module != nullptr ? fs_module->descriptors.size() : 0);
    }
}

} // namespace Vulkan
