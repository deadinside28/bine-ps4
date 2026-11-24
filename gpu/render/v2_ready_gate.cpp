// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/v2_ready_gate.h"
#include "gnm_lib/bbport_gnm_ready.h"
#include "render/v2_ready.h"
#include "render/v2_ready_census.h"
#include "render/bindless.h"
#include "render/pipeline.h"
#include "render/shader_v2.h"
#include "render/v2_vertex_pull.h"
#include "shader/info.h"
#include <algorithm>
#include <bit>
#include "common/hash.h"
#include "shader/v2/ir/program.h"

namespace Vulkan::V2Ready {
bool PipelineAllowed(const Pipeline& pipeline, std::string_view* out_reason) {
    const auto fail = [&](std::string_view reason) {
        if (out_reason != nullptr) {
            *out_reason = reason;
        }
        V2ReadyCensus::NoteGateReject(reason);
        return false;
    };
    if (!pipeline.UsesReady()) return true;
    if (!Available()) return fail("ready_unavailable");
    if (ContextUnavailable()) return fail("context_unavailable");
    if (pipeline.UsesReadyImages()) {
        if (!ShaderV2::ReadyImagesWanted()) return fail("ready_images_disabled");
        if (!Bindless::Available()) return fail("bindless_unavailable");
        if (!pipeline.IsCompute()) {
            const auto& gfx = static_cast<const GraphicsPipeline&>(pipeline);
            if (std::popcount(gfx.GetGraphicsKey().mrt_mask & 0xffu) >= 5) {
                if (SceneMipBiasActive()) {
                    if (!ShaderV2::ReadyMipBiasWanted() || !gfx.UsesReadySceneMipBias() ||
                        gfx.StageHasReadyResources(u32(Shader::SwStage::Vertex))) {
                        return fail("scene_mip_bias");
                    }
                } else if (gfx.UsesReadySceneMipBias()) {
                    return fail("scene_mip_bias");
                }
            }
        }
    }
    for (const auto* stage : pipeline.GetStages()) {
        if (!stage) continue;
        if (IsProgramUnready(stage->pgm_hash)) return fail("program_unready");
        const u32 st = u32(stage->sw_stage);
        const auto& summary = pipeline.GetV2StageSummary(st);
        const bool ce_touches =
            NonReadyAdmitWanted()
                ? StageTouchesCe(pipeline.ReadyCpuRootMask(st), stage->UserData(),
                                 pipeline.ReadyRootBytes(st))
                : (StageTouchesCe(u16(summary.pending_read_mask), stage->UserData(),
                                  summary.pending_read_bytes) ||
                   StageTouchesCe(pipeline.ReadyRootMask(st), stage->UserData(),
                                  pipeline.ReadyRootBytes(st)));
        if (ce_touches) {
            return fail("ce_touches");
        }
        if (!StageRootsBacked(u16(summary.pending_read_mask), stage->UserData(),
                              summary.pending_read_bytes) ||
            !StageRootsBacked(pipeline.ReadyRootMask(st), stage->UserData(),
                              pipeline.ReadyRootBytes(st)) ||
            !StageInlineBuffersBacked(pipeline.V2Descriptors(st), stage->UserData()) ||
            (stage->sw_stage == Shader::SwStage::Vertex &&
             !V2VertexPull::DataBacked(pipeline, stage->UserData()))) {
            return fail("unbacked");
        }
        if (pipeline.StageHasReadyResources(st) &&
            !BbGnmReady::IsStageAdmitted(st, stage->pgm_hash, pipeline.ReadyStageState(st))) {
            return fail("gnm_unadmitted");
        }
    }
    return true;
}

u64 StageState(u64 state, u32 page_shift, bool allow_images, bool verify, bool scene_mip_bias,
               bool multistage, bool flat_only) {
    // The page cache, its one-walk read, the cost diagnostic, the wide SRT reader, the pushed T#/S#
    // index, the typed element's wide read, the uniform read and the flat roots all change the
    // emitted module, so each is part of the key, like allow_images/verify. cost is two bits
    // (0..3): bits 11..12; srt_direct is 13, tsharp_index 14, typed_fast 15, uniform_reads 16,
    // one_walk 17, flat_roots 18, lane_ops 19, scene_mip_bias 20, allow_motion 21, multistage 22,
    // uniform_index 27, lazy_sharp 28 (both change the emitted index/load shape; lazy is off in
    // verify, so its bit is too, matching the module the builder emits there). uniform_flat 30
    // broadcasts the flat row's roots and V# slots in the prologue; flat_only 31 drops the
    // page-table arm; bda_const 32 marks read-only physical loads NonWritable; typed_lazy_window
    // 33 moves the typed element's window decode into the window arm.
    // IndexUsable() also covers the device's push limit, so a run that turns the flag off keeps
    // the old module shape. gpu_flat_prep (23) selects the compact 52-byte push block and the
    // compute-prepared row; a formatted read's runtime decoder is module content too (24). The
    // stage hash itself still carries BufferFormatsState/TableFormatsState (ModuleStageState),
    // so the Ready selection stays per-format like the non-Ready path even though the values
    // are decoded from the descriptor at run time.
    const u64 flags = u64(page_shift) | (u64(allow_images) << 8) | (u64(verify) << 9) |
                      (u64(ShaderV2::ReadyPageCacheWanted()) << 10) |
                      (u64(ShaderV2::ReadyCostMode()) << 11) |
                      (u64(ShaderV2::ReadySrtDirectWanted()) << 13) |
                      (u64(IndexUsable()) << 14) |
                      (u64(ShaderV2::ReadyTypedFastWanted()) << 15) |
                      (u64(ShaderV2::ReadyUniformReadsWanted()) << 16) |
                      (u64(ShaderV2::ReadyOneWalkWanted()) << 17) |
                      (u64(FlatRootsUsable()) << 18) |
                      (u64(ShaderV2::ReadyLaneOpsWanted()) << 19) |
                      (u64(scene_mip_bias) << 20) |
                      (u64(ShaderV2::ReadyMotionWanted()) << 21) |
                      (u64(multistage) << 22) |
                      (u64(GpuFlatPrepUsable()) << 23) |
                      (u64(ShaderV2::ReadyFormattedWanted()) << 24) |
                      (u64(ShaderV2::ReadyTypedSpecWanted()) << 25) |
                      (u64(ShaderV2::ReadyTypedHwWanted() && FlatRootsUsable()) << 26) |
                      (u64(ShaderV2::ReadyUniformIndexWanted()) << 27) |
                      (u64(ShaderV2::ReadyLazySharpWanted() && IndexUsable() && !verify) << 28) |
                      (u64(ShaderV2::ReadyIndexPrologueWanted() && FlatRootsUsable()) << 29) |
                      (u64(ShaderV2::ReadyUniformFlatWanted() && FlatRootsUsable()) << 30) |
                      (u64(flat_only && FlatRootsUsable()) << 31) |
                      (u64(ShaderV2::ReadyBdaConstWanted()) << 32) |
                      (u64(ShaderV2::ReadyTypedLazyWindowWanted()) << 33) |
                      (u64(GpuFlatPrepUsable() && ShaderV2::ReadyMotionParamFromRowWanted()) << 34);
    return HashCombine(HashCombine(state, 0x5245414459303031ull), flags);
}

bool RootSpans(const GcnV2::Ir::Program& program, u16& mask,
               std::array<u32, 16>& bytes, std::string& reason) {
    using namespace GcnV2::Ir;
    const auto def = [&](u32 value) -> const Inst* {
        if (value == NoValue || value >= program.values.size()) return nullptr;
        const auto& info = program.Value(value);
        return info.kind == ValueKind::Inst && info.block != NoBlock
            ? &program.blocks[info.block].insts[info.index] : nullptr;
    };
    const auto strip = [&](u32 value) {
        for (u32 depth = 0; depth < 32; ++depth) {
            const auto* inst = def(value);
            if (!inst || (inst->op != Op::Copy && inst->op != Op::Bitcast) || inst->args.empty()) break;
            value = inst->args[0];
        }
        return value;
    };
    const auto sgpr = [&](u32 value) -> u32 {
        value = strip(value);
        if (value == NoValue || value >= program.values.size()) return ~0u;
        const auto& info = program.Value(value);
        if (info.kind != ValueKind::Entry || info.var == NoVar) return ~0u;
        const auto var = VariableOf(info.var);
        return var.kind == VarKind::Sgpr ? var.index : ~0u;
    };
    mask = 0;
    bytes.fill(0);
    for (const auto& block : program.blocks) for (const auto& inst : block.insts) {
        if (!IsMemoryOp(inst.op) || inst.imm >= program.mem.size()) continue;
        const auto& mem = program.mem[inst.imm];
        if (mem.kind != MemKind::ScalarLoad || mem.resource_arg != NoArg) continue;
        const auto reject = [&] { reason = "ready_srt_unbounded"; return false; };
        if (mem.address_arg == NoArg || mem.address_arg >= inst.args.size()) return reject();
        const auto* pointer = def(strip(inst.args[mem.address_arg]));
        if (!pointer || pointer->op != Op::Make64 || pointer->args.size() != 2) return reject();
        const u32 root = sgpr(pointer->args[0]);
        if (root >= 15 || sgpr(pointer->args[1]) != root + 1) return reject();
        u64 extent = u64(mem.offset) + u64(mem.words) * 4;
        if (mem.offset_arg != NoArg) {
            const auto* offset = def(strip(inst.args[mem.offset_arg]));
            if (!offset || offset->op != Op::Const) return reject();
            extent += offset->imm;
        }
        if (extent > 4096) return reject();
        mask |= u16(1u << root);
        bytes[root] = std::max(bytes[root], u32(extent));
    }
    return true;
}
}
