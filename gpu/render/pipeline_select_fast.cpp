// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine: the remembered pipeline selection (pipeline_select_memo.h). A direct draw whose
// registers still select what the previous one did gets its pipeline without rebuilding the
// key: each stage's program is checked by its hash, its info takes the draw's user data, and its
// permutation's specialization is compared with the draw's resources, as GetProgram does.
#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <optional>
#include <utility>

#include "cp/command_processor.h"
#include "gnm_lib/bbport_game_async.h"
#include "common/hash.h"
#include "render/pipeline_cache.h"
#include "render/shader_v2.h"
#include "shader/backend/bindings.h"
#include "shader/v2/inject.h"
#include "shim/bb_env.h"
#include "shader/frontend/fetch_shader.h"
#include "shim/bbport_toggles.h"

namespace Vulkan {

using Shader::HwStage;
using Shader::SwStage;

size_t PipelineCache::PermEntrySet(const RegsState::Key& key, u32 vs_perm, u32 ps_perm,
                                   bool motion) {
    // Both halves of the selection key and the pair of permutations: one pipeline per tuple.
    u64 v = key.low ^ (key.high * 0x9E3779B97F4A7C15ull);
    const auto mix = [&v](u64 x) {
        v ^= x + 0x9E3779B97F4A7C15ull + (v << 6) + (v >> 2);
    };
    mix(vs_perm);
    mix(ps_perm);
    mix(motion ? 1u : 0u);
    return size_t(v & (RememberedEntrySets - 1));
}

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
    // Only the plain vertex-fragment configuration is remembered (RememberSelection): a geometry
    // or tessellation pass could only miss here, so it is not probed and does not count against
    // the hit rate (its calls still show as "not remembered: stages").
    if (regs.stage_enable.raw != Gcn::ShaderStageEnable::VgtStages::Vs) {
        return nullptr;
    }
    sel.motion = false;
    // As RefreshGraphicsKey has it when the stages are looked up: the targets' formats. Only the
    // color targets are read from the key here (BuildRuntimeInfo's fragment stage); the rest of
    // the key is the full selection's.
    std::memset(sel.graphics_key.color_buffers.data(), 0, sizeof(sel.graphics_key.color_buffers));
    FillColorTargets(regs, sel.graphics_key);
    // The program pair is looked up once per key (2 ways); the permutation pair and motion then
    // pick the pipeline (4 ways per tuple). A stage's check is the expensive part (the program's
    // SRT walk and the fetch shader parse), so it only runs while a header and its entry are not
    // both known.
    Shader::Backend::Bindings binding{};
    Shader::DrawSharps* capture =
        Shader::DrawSharpsEnabled() ? &Shader::CurrentDrawSharps() : nullptr;
    // The vertex program's checks before the stage matches: its refreshed info decides the
    // motion state both stages are specialized for. Returns a match_stage reason (0: ready) and
    // the params the stage match below reuses (its program and hash are checked once).
    const auto precheck_stage = [&](Program* program, u64 expected_hash, HwStage hw,
                                    std::optional<Shader::ShaderParams>& out_params) -> u32 {
        const auto* pgm = regs.ProgramForStage(u32(hw));
        if (!pgm || !pgm->Address<u32*>() || !LooksLikeProgram(pgm->Address<u32*>(), hw, true)) {
            return 2;
        }
        out_params = Gcn::GetParams(*pgm);
        if (out_params->hash != expected_hash) {
            return 3;
        }
        return RefreshProgramInfo(*program, *out_params, false) ? 0 : 4;
    };
    const auto match_stage = [&](Program* program, u64 expected_hash, HwStage hw, SwStage sw,
                                 bool refresh, u32& out_perm, std::span<const u32>& out_code,
                                 const std::optional<Shader::ShaderParams>& checked) -> u32 {
        std::optional<Shader::ShaderParams> local;
        if (!checked) {
            const auto* pgm = regs.ProgramForStage(u32(hw));
            if (!pgm || !pgm->Address<u32*>() || !LooksLikeProgram(pgm->Address<u32*>(), hw, true)) {
                return 2;
            }
            local = Gcn::GetParams(*pgm);
            if (local->hash != expected_hash) {
                return 3; // another program at that address: try the other header way
            }
        }
        // precheck_stage looked the program up and hashed it this draw
        const Shader::ShaderParams& params = checked ? *checked : *local;
        const bool vertex = sw == SwStage::Vertex;
        const auto before = binding;
        binding = Shader::Backend::StageStart(vertex, binding);
        const auto& runtime_info = BuildRuntimeInfo(sel, hw, sw);
        if (refresh && !RefreshProgramInfo(*program, params, false)) {
            return 4;
        }
        const auto* fetch_data = Shader::Gcn::ParseFetchShaderRef(program->info);
        Program::ModuleList& modules = program->modules;
        const auto matches = [&](size_t i) {
            return modules[i].spec.Matches(program->info, runtime_info, profile, binding, fetch_data,
                                           capture);
        };
        // The previous permutation first; a failed compare may have filled the snapshot with
        // parts of its specialization, so the other modules start without it.
        size_t found = modules.size();
        if (program->last_used < modules.size() && matches(program->last_used)) {
            found = program->last_used;
        } else {
            if (capture != nullptr) {
                capture->stages[u32(sw)] = {};
                if (vertex) {
                    capture->vertex_attributes = {};
                }
            }
            for (size_t i = 0; i < modules.size(); ++i) {
                if (i != program->last_used && matches(i)) {
                    found = i;
                    break;
                }
            }
        }
        if (found >= modules.size()) {
            return 5;
        }
        out_perm = u32(found);
        out_code = params.code;
        // The pipeline was selected through this program: its fetch shader variant is now known
        // to the game threads. A program preloaded from the cache publishes its metadata here on
        // the first frame, when GetProgram is never called for it.
        BbGameAsync::PublishProgram(program->info.pgm_base, program->info,
                                    modules[found].spec.fetch_shader_data);
        program->info.AddBindings(binding);
        program->last_used = found;
        if (vertex) {
            binding = before;
        }
        return 0;
    };
    const size_t header_base = (select_key.low & (RememberedHeaderSets - 1)) * RememberedHeaderWays;
    bool any_header = false;
    bool matched_key = false;
    u32 reason = 2;
    for (size_t way = 0; way < RememberedHeaderWays; ++way) {
        RememberedHeader& h = remembered_headers[header_base + way];
        any_header |= h.valid;
        if (!h.valid || !(h.key == select_key)) {
            continue;
        }
        matched_key = true;
        if (capture != nullptr) {
            // A failed way filled the snapshot with parts of its specialization; the next way
            // must compare against its own captures.
            capture->Reset();
        }
        binding = {};
        u32 ps_perm = ~0u;
        u32 vs_perm = ~0u;
        std::span<const u32> ps_code;
        std::span<const u32> vs_code;
        u32 way_reason = 2;
        // The permutations are selected for the draw's motion state (BuildRuntimeInfo carries
        // it), and motion is decided from the vertex program's resources: refresh that program
        // first, so both stages below are matched with the state set. The vertex match then
        // reuses the refreshed info.
        u32 vs_status = 0;
        bool motion = false;
        std::optional<Shader::ShaderParams> vs_params;
        if (h.vs != nullptr) {
            vs_status = precheck_stage(h.vs, h.vs_hash, HwStage::Vertex, vs_params);
            motion = vs_status == 0 && MotionPossible(regs) && MotionWanted(&h.vs->info);
        }
        sel.motion = motion;
        // The stage order of RememberSelection: Fragment first, then Vertex.
        if (h.ps != nullptr) {
            if ((way_reason = match_stage(h.ps, h.ps_hash, HwStage::Fragment, SwStage::Fragment,
                                          true, ps_perm, ps_code, std::nullopt)) != 0) {
                if (way_reason == 2) {
                    h.valid = false; // the memory the program was in holds something else
                }
                reason = way_reason;
                continue;
            }
        } else {
            const auto* pgm = regs.ProgramForStage(u32(HwStage::Fragment));
            if (pgm != nullptr && pgm->Address<u32*>() != nullptr) {
                reason = 3; // the key hashes the PS program: this way is another pair's
                continue;
            }
        }
        if (h.vs != nullptr) {
            if (vs_status != 0) {
                if (vs_status == 2) {
                    h.valid = false;
                }
                reason = vs_status;
                continue;
            }
            if ((way_reason = match_stage(h.vs, h.vs_hash, HwStage::Vertex, SwStage::Vertex,
                                          false, vs_perm, vs_code, vs_params)) != 0) {
                if (way_reason == 2) {
                    h.valid = false;
                }
                reason = way_reason;
                continue;
            }
        } else {
            const auto* pgm = regs.ProgramForStage(u32(HwStage::Vertex));
            if (pgm != nullptr && pgm->Address<u32*>() != nullptr) {
                reason = 3;
                continue;
            }
        }
        // The pipeline the pair selected for this permutation pair and motion state. v2 stages
        // share one GraphicsPipeline across many v1 permutations: the entry, not the programs,
        // names it.
        // The formatted V#s the stages read from constant tables are module content the
        // permutations do not name (ShaderV2::TableFormatsState); zero for most programs.
        u64 table_formats = 0;
        if (h.vs != nullptr) {
            table_formats = ShaderV2::TableFormatsState(h.vs->info, vs_code);
        }
        if (h.ps != nullptr) {
            table_formats = HashCombine(table_formats,
                                        ShaderV2::TableFormatsState(h.ps->info, ps_code));
        }
        const size_t entry_base =
            PermEntrySet(select_key, vs_perm, ps_perm, motion) * RememberedEntryWays;
        for (size_t entry_way = 0; entry_way < RememberedEntryWays; ++entry_way) {
            const RememberedEntry& e = remembered_entries[entry_base + entry_way];
            if (e.pipeline == nullptr || !(e.key == select_key) || e.vs != h.vs ||
                e.ps != h.ps || e.vs_perm != vs_perm || e.ps_perm != ps_perm ||
                e.motion != u8(motion) || e.table_formats != table_formats) {
                continue;
            }
            sel.motion = motion;
            ++remembered_hits;
            return e.pipeline;
        }
        // An unseen (permutation pair, motion) tuple: the full selection runs once and
        // RememberSelection inserts it.
        reason = 6;
    }
    ++remembered_misses;
    if (matched_key) {
        ++remembered_why[reason];
    } else {
        ++remembered_why[any_header ? 1 : 0];
    }
    return nullptr;
}

void PipelineCache::ForgetRemembered() {
    if (remembered_headers) {
        for (size_t i = 0; i < RememberedHeaderSlots; ++i) {
            remembered_headers[i] = {};
        }
        remembered_header_clock.fill(0);
    }
    if (remembered_entries) {
        for (size_t i = 0; i < RememberedEntrySlots; ++i) {
            remembered_entries[i] = {};
        }
        remembered_entry_clock.fill(0);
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
    Program* ps_prog = nullptr;
    Program* vs_prog = nullptr;
    u64 ps_hash = 0, vs_hash = 0;
    u32 ps_perm = ~0u, vs_perm = ~0u;
    u64 ps_formats = 0, vs_formats = 0;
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
        const Shader::ShaderParams params = Gcn::GetParams(*pgm);
        const u64 hash = params.hash;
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
        if (sw == SwStage::Fragment) {
            ps_prog = program;
            ps_formats = ShaderV2::TableFormatsState(program->info, params.code);
            ps_hash = hash;
            ps_perm = u32(program->last_used);
        } else {
            vs_prog = program;
            vs_formats = ShaderV2::TableFormatsState(program->info, params.code);
            vs_hash = hash;
            vs_perm = u32(program->last_used);
        }
    }
    if (vs_prog == nullptr) {
        // A Vs-mode draw without a vertex program (its memory held none): not remembered.
        ++remembered_why[8];
        return;
    }
    // As TryRememberedSelection hashes them: the vertex stage, then the fragment stage.
    const u64 table_formats =
        ps_prog != nullptr ? HashCombine(vs_formats, ps_formats) : vs_formats;
    RememberedHeader* header = nullptr;
    const size_t header_set = select_key.low & (RememberedHeaderSets - 1);
    const size_t header_base = header_set * RememberedHeaderWays;
    for (size_t way = 0; way < RememberedHeaderWays; ++way) {
        RememberedHeader& h = remembered_headers[header_base + way];
        if (h.valid && h.key == select_key && h.vs == vs_prog && h.ps == ps_prog) {
            header = &h;
            break;
        }
    }
    if (header == nullptr) {
        header = &remembered_headers[header_base +
                                     (remembered_header_clock[header_set]++ &
                                      (RememberedHeaderWays - 1))];
    }
    *header = {.key = select_key,
               .ps = ps_prog,
               .ps_hash = ps_hash,
               .vs = vs_prog,
               .vs_hash = vs_hash,
               .valid = true};
    // The same pipeline selected again (the common case) updates its entry in place; otherwise
    // round-robin within the set keeps the pairs that share a select_key.
    const bool motion = sel.motion;
    const size_t entry_set = PermEntrySet(select_key, vs_perm, ps_perm, motion);
    const size_t entry_base = entry_set * RememberedEntryWays;
    for (size_t way = 0; way < RememberedEntryWays; ++way) {
        RememberedEntry& e = remembered_entries[entry_base + way];
        if (e.pipeline != nullptr && e.key == select_key && e.vs == vs_prog && e.ps == ps_prog &&
            e.vs_perm == vs_perm && e.ps_perm == ps_perm && e.motion == u8(motion) &&
            e.table_formats == table_formats) {
            e.pipeline = pipeline;
            return;
        }
    }
    remembered_entries[entry_base +
                       (remembered_entry_clock[entry_set]++ & (RememberedEntryWays - 1))] =
        {.key = select_key,
         .vs = vs_prog,
         .ps = ps_prog,
         .vs_perm = vs_perm,
         .ps_perm = ps_perm,
         .motion = u8(motion),
         .table_formats = table_formats,
         .pipeline = pipeline};
}

} // namespace Vulkan
