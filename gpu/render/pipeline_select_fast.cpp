// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine: the remembered pipeline selection (pipeline_select_memo.h). A direct draw whose
// registers still select what the previous one did gets its pipeline without rebuilding the
// key: each stage's program is checked by its hash, its info takes the draw's user data, and its
// permutation's specialization is compared with the draw's resources, as GetProgram does.
#include <atomic>
#include <cstdio>
#include <cstring>

#include "cp/command_processor.h"
#include "gnm_lib/bbport_game_async.h"
#include "render/pipeline_cache.h"
#include "shader/backend/bindings.h"
#include "shader/v2/inject.h"
#include "shim/bb_env.h"
#include "shader/frontend/fetch_shader.h"
#include "shim/bbport_toggles.h"

namespace Vulkan {

using Shader::HwStage;
using Shader::SwStage;

const GraphicsPipeline* PipelineCache::TryRememberedSelection() {
    // BB_FRAME_STATS: how often the selection was remembered, every 2^18 lookups.
    if (BbStats::enabled && ((remembered_hits + remembered_misses) & 0x3FFFF) == 0x3FFFF) {
        const double all = double(remembered_hits + remembered_misses);
        std::printf("Pipeline selection: %.1f%% remembered, %llu mismatches checked; misses: empty "
                    "%llu, other key %llu, stage %llu, program %llu, fetch %llu, spec %llu, motion "
                    "%llu; not remembered: stages %llu, program %llu, permutation %llu\n",
                    100.0 * double(remembered_hits) / all,
                    (unsigned long long)remembered_mismatches,
                    (unsigned long long)remembered_why[0], (unsigned long long)remembered_why[1],
                    (unsigned long long)remembered_why[2], (unsigned long long)remembered_why[3],
                    (unsigned long long)remembered_why[4], (unsigned long long)remembered_why[5],
                    (unsigned long long)remembered_why[6], (unsigned long long)remembered_why[7],
                    (unsigned long long)remembered_why[8], (unsigned long long)remembered_why[9]);
        std::printf("Pipeline selection: %llu register resets, %.1f blocks a draw looked at, %.1f "
                    "hashed\n", (unsigned long long)select_regs->resets,
                    double(select_regs->blocks_seen) / all, double(select_regs->blocks_hashed) / all);
        select_regs->resets = select_regs->blocks_seen = select_regs->blocks_hashed = 0;
        remembered_why = {};
        remembered_hits = remembered_misses = 0;
    }
    // A loaded injection may change under a remembered pipeline. Poll the files here too (the
    // scan keeps its own 400 ms throttle; the counter only keeps the clock and the lock off the
    // per-draw path) and drop the slots on a change: the next selection rebuilds that pipeline.
    // The generation is checked even while nothing is loaded, so removing the last file also
    // drops the slots.
    static std::atomic<u32> polls{0};
    if ((polls.fetch_add(1, std::memory_order_relaxed) & 63u) == 0) {
        GcnV2::Inject::Poll();
    }
    const u64 generation = GcnV2::Inject::Generation();
    if (generation != inject_generation) {
        inject_generation = generation;
        ForgetRemembered();
    }
    const auto& regs = liverpool->regs;
    select_key = select_regs->Update(regs, liverpool->pipe_dirty);
    sel.motion = false;
    // As RefreshGraphicsKey has it when the stages are looked up: the targets' formats.
    std::memset(&sel.graphics_key, 0, sizeof(GraphicsPipelineKey));
    FillColorTargets(regs, sel.graphics_key);
    // 4-way set-associative: the same registers can select a static and an instanced fetch
    // shader (different permutations and pipelines under one select_key), so a mismatching way
    // must not drop the others. Only memory that is no longer a program drops a way.
    const size_t set_base = (select_key.low & (RememberedSets - 1)) * RememberedWays;
    bool any_pipeline = false;
    bool matched_key = false;
    u32 reason = 2;
    for (size_t way = 0; way < RememberedWays; ++way) {
        RememberedSelection& r = remembered[set_base + way];
        if (r.pipeline == nullptr) {
            continue;
        }
        any_pipeline = true;
        if (!(r.key == select_key)) {
            continue;
        }
        matched_key = true;
        u32 way_reason = 2;
        bool way_ok = true;
        Shader::Backend::Bindings binding{};
        for (auto& s : r.stages) {
            const auto* pgm = regs.ProgramForStage(u32(s.hw));
            if (!pgm || !pgm->Address<u32*>() ||
                !LooksLikeProgram(pgm->Address<u32*>(), s.hw, true)) {
                r.pipeline = nullptr; // the memory the program was in holds something else
                way_ok = false;
                break;
            }
            const auto params = Gcn::GetParams(*pgm);
            way_reason = 3;
            if (params.hash != s.hash) {
                way_ok = false; // another program at that address: try the next way
                break;
            }
            way_reason = 4;
            const bool vertex = s.sw == SwStage::Vertex;
            const auto before = binding;
            binding = Shader::Backend::StageStart(vertex, binding);
            const auto& runtime_info = BuildRuntimeInfo(sel, s.hw, s.sw);
            Program& program = *s.program;
            if (!RefreshProgramInfo(program, params, false)) {
                way_ok = false;
                break;
            }
            auto& info = program.info;
            const auto* fetch_data = Shader::Gcn::ParseFetchShaderRef(info);
            way_reason = 5;
            Shader::DrawSharps* capture =
                Shader::DrawSharpsEnabled() ? &Shader::CurrentDrawSharps() : nullptr;
            if (!program.modules[s.perm].spec.Matches(info, runtime_info, profile, binding,
                                                      fetch_data, capture)) {
                way_ok = false;
                break;
            }
            // The pipeline was selected through this program: its fetch shader variant is now
            // known to the game threads. A program preloaded from the cache publishes its
            // metadata here on the first frame, when GetProgram is never called for it.
            BbGameAsync::PublishProgram(params.Base(), info,
                                        program.modules[s.perm].spec.fetch_shader_data);
            info.AddBindings(binding);
            program.last_used = s.perm;
            if (vertex) {
                binding = before;
            }
        }
        if (!way_ok) {
            reason = way_reason;
            continue;
        }
        const auto vs =
            std::ranges::find(r.stages, SwStage::Vertex, &RememberedSelection::Stage::sw);
        const bool motion = MotionPossible(regs) &&
                            MotionWanted(vs != r.stages.end() ? &vs->program->info : nullptr);
        way_reason = 6;
        if (motion != r.motion) {
            reason = way_reason;
            continue;
        }
        sel.motion = r.motion;
        ++remembered_hits;
        return r.pipeline;
    }
    ++remembered_misses;
    if (matched_key) {
        ++remembered_why[reason];
    } else {
        ++remembered_why[any_pipeline ? 1 : 0];
    }
    return nullptr;
}

void PipelineCache::ForgetRemembered() {
    if (remembered) {
        for (size_t i = 0; i < RememberedSlots; ++i) {
            remembered[i] = {};
        }
        remembered_clock.fill(0);
    }
}

void PipelineCache::RememberSelection(const GraphicsPipeline* pipeline) {
    const auto& regs = liverpool->regs;
    // The plain vertex-fragment configuration (the hardware stages of most draws); geometry and
    // tessellation stages take the full selection.
    if (regs.stage_enable.raw != Gcn::ShaderStageEnable::VgtStages::Vs) {
        ++remembered_why[7];
        return;
    }
    RememberedSelection r{.key = select_key, .pipeline = pipeline, .motion = sel.motion};
    for (const auto [hw, sw] : {std::pair{HwStage::Fragment, SwStage::Fragment},
                                std::pair{HwStage::Vertex, SwStage::Vertex}}) {
        const auto* info = sel.infos[u32(sw)];
        if (!info) {
            continue;
        }
        const auto* pgm = regs.ProgramForStage(u32(hw));
        if (!pgm || !pgm->Address<u32*>() || !Gcn::DirectBinaryInfo(pgm->Address<u32*>())) {
            ++remembered_why[8];
            return;
        }
        const u64 hash = Gcn::GetParams(*pgm).hash;
        const auto found = program_cache.find(hash);
        if (found == program_cache.end()) {
            ++remembered_why[8];
            return;
        }
        Program* program = found.value().get();
        // The permutation GetProgram took is the one it noted last.
        if (&program->info != info || program->last_used >= program->modules.size()) {
            ++remembered_why[9];
            return;
        }
        // A v2 stage bound another module: the pipeline key names it (its stage hash is the
        // versioned v2 module key), and the old permutation still backs the stage's Info and
        // draw-state check at replay.
        const GraphicsPipelineKey& pipeline_key = pipeline->GetGraphicsKey();
        bool module_ok;
        if ((pipeline_key.v2_stages & (1u << u32(sw))) != 0) {
            const auto* module = FindV2ModuleByKey(pipeline_key.stage_hashes[u32(sw)]);
            module_ok = module != nullptr && module->module == sel.modules[u32(sw)];
        } else {
            module_ok = program->modules[program->last_used].module == sel.modules[u32(sw)];
        }
        if (!module_ok) {
            ++remembered_why[9];
            return;
        }
        r.stages.push_back({program, program->last_used, hash, hw, sw});
    }
    const size_t set = select_key.low & (RememberedSets - 1);
    const size_t set_base = set * RememberedWays;
    // The same pipeline selected again (the common case) updates its way in place; otherwise
    // round-robin within the set keeps the four variants that share a select_key.
    for (size_t way = 0; way < RememberedWays; ++way) {
        RememberedSelection& slot = remembered[set_base + way];
        if (slot.pipeline == pipeline && slot.key == select_key) {
            slot = std::move(r);
            return;
        }
    }
    remembered[set_base + (remembered_clock[set]++ & (RememberedWays - 1))] = std::move(r);
}

} // namespace Vulkan
