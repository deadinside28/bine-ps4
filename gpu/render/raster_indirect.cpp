// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: the recording side of a draw: indirect draws (their argument buffers and
// counts), the copies into guest memory that must run before program code is decoded, the
// object/instance motion preparation DrawRecord hands here, and BeginDraw, the pass, dynamic
// state and push-constant phase both direct and indirect draws end in. Extracted from
// rasterizer.cpp; DrawRecord and DrawIndirect are the entry points.

#include <algorithm>
#include <array>
#include <atomic>
#include <csetjmp>
#include <cstdio>
#include <cstring>
#include <optional>
#include <span>
#include <string>
#include <unordered_set>

#include <xxhash.h>

#include "gnm_lib/bbport_gnm_ready.h"
#include "render/pass_mt.h"
#include "render/pass_light.h"
#include "shim/bine_host_bridge.h"
#include "render/game_vk_prep_arena.h"
#include "render/game_vk_recorder.h"
#include "render/raster_internal.h"
#include "render/v2_jitter_shader.h"
#include "render/v2_motion_bind.h"
#include "render/v2_ready_ce_ring.h"
#include "render/multi_draw.h"
#include "render/shader_v2.h"
#include "render/skip_census.h"
#include "render/v2_series.h"
#include "render/v2_set_skip.h"
#include "render/v2_ready.h"
#include "render/v2_ready_cpu.h"
#include "render/v2_vertex_pull.h"
#include "upscale/vk_scene_resolution.h"

namespace Vulkan {

void Rasterizer::NoteCopyIntoMemory(VAddr address, u64 size) {
    if (size == 0 || !OnStageA()) {
        return;
    }
    copies_into_memory[num_copies_into_memory++ % copies_into_memory.size()] = {address,
                                                                               address + size};
    if (num_copies_into_memory % copies_into_memory.size() == 0) {
        // Once around the ring: the bounds of the copies kept (the ones pushed out no longer).
        copies_begin = ~VAddr{0};
        copies_end = 0;
        for (const auto& copy : copies_into_memory) {
            copies_begin = std::min(copies_begin, copy.begin);
            copies_end = std::max(copies_end, copy.end);
        }
        return;
    }
    copies_begin = std::min(copies_begin, address);
    copies_end = std::max<u64>(copies_end, address + size);
}

// Program code the GPU copies into place (DMA in the stream before the draw): this thread decodes
// the draw ahead of the copy and read the code that was there before (another program: a
// character's vertices stretched into streaks in another game; or zeros). Code under a copy noted
// since the GPU last ran everything: everything before it runs first. Rare (shader uploads); the
// last 64 copies are kept (a game copies far more a frame: a wait for each program check after
// the ring filled cost a quarter of this thread).
void Rasterizer::SyncProgramWrites(VAddr address, u64 size) {
    // (BB_LAYER_CPU_READ_SYNC, finding 4) The code may be in a VRAM mirror only (the GPU copied
    // it into place): the CPU's view has zeros or the bytes from before, and the draw is skipped
    // as "not a whole program". Copied back before the caller reads it. On the GPU command thread
    // the pipe is drained first, so the wait may submit the submission the copy is part of. A
    // recording worker is not synced here: its reads of gpu_modified_ranges raced stage A
    // (finding 3), and a program check that needs the sync runs on the GPU command thread anyway.
    if (OnStageA() && buffer_cache.LayerCpuReadPending(address, size)) {
        DrainDrawPipe();
        buffer_cache.LayerSyncCpuRead(address, size, true);
    }
    if (address + size <= copies_begin || address >= copies_end || !OnStageA()) {
        return;
    }
    bool overlaps = false;
    const u32 kept = std::min<u32>(num_copies_into_memory, u32(copies_into_memory.size()));
    for (u32 i = 0; !overlaps && i < kept; ++i) {
        const auto& copy = copies_into_memory[i];
        overlaps = copy.begin < address + size && address < copy.end;
    }
    if (!overlaps) {
        return;
    }
    DrainDrawPipe();
    Finish();
    num_copies_into_memory = 0;
    copies_begin = ~VAddr{0};
    copies_end = 0;
}

void Rasterizer::DrawIndirect(bool is_indexed, VAddr arg_address, u32 offset, u32 stride,
                              u32 max_count, VAddr count_address, u16 vertex_sgpr_offset,
                              u16 instance_sgpr_offset, u64 guest_draw_addr, u64 submit_stamp) {
    FlushPendingGameVkSpans();
    // The flush may leave a secondary-contents pass open for a following pre-dispatched span:
    // an inline indirect draw cannot enter it (nor resume a suspended one). Close it and leave
    // the same state resumable.
    scheduler.PrepareInlinePass();
    // bbport: like direct draws, handed to the recording thread after the pipeline selection
    // (else the GPU thread waited here for a whole frame of queued draws).
    const bool pipelined = UseDrawPipe() && FilterDrawPasses() &&
                           !BbToggle::Disabled(BbToggle::PipelinedIndirectDraws);
    if (!pipelined) {
        DrainDrawPipe();
        scheduler.PopPendingOperations();
        if (!FilterDraw()) {
            SkipCensus::NoteDraw(SkipCensus::Site::PassOperation);
            if (GameVkDirect::ReportEnabled()) {
                GameVkDirect::NoteZeroAbSpecialFilter();
            }
            return;
        }
    }
    if (GameVkDirect::ReportEnabled()) {
        GameVkDirect::NoteZeroAbInlineDraw();
        GameVkDirect::NoteZeroAbIndirectDraw();
    }

    std::optional<BbGnmReady::ScopedDraw> gnm_ready_slot;
    if (guest_draw_addr != 0) {
        if (GameVkDirect::OnDemandAdmitEnabled()) {
            gnm_ready_slot.emplace(BbGnmReady::OnDemandTag{}, liverpool->regs, guest_draw_addr,
                                   submit_stamp);
        } else {
            gnm_ready_slot.emplace(guest_draw_addr, submit_stamp);
        }
        if (!gnm_ready_slot->active && !pipelined && V2Ready::Available() &&
            V2Ready::HasPendingWork()) {
            scheduler.PrepareInlinePass();
            if (scheduler.IsRendering()) {
                scheduler.EndRendering();
            }
            (void)V2Ready::PreparePass(*this);
            gnm_ready_slot.emplace(BbGnmReady::OnDemandTag{}, liverpool->regs, guest_draw_addr,
                                   submit_stamp);
        }
    }

    const DrawIndirectParams params = {
        .vertex_sgpr_offset = vertex_sgpr_offset,
        .instance_sgpr_offset = instance_sgpr_offset,
    };
    const auto retry_admission = [&] {
        static const bool retry = !bb_env_off("BB_V2_READY_RETRY_PUBLISHED");
        if (!retry || pipelined || !guest_draw_addr || !GameVkDirect::OnDemandAdmitEnabled()) {
            return false;
        }
        const auto admit = [&] {
            gnm_ready_slot.emplace(BbGnmReady::OnDemandTag{}, liverpool->regs, guest_draw_addr,
                                   submit_stamp);
        };
        admit();
        if (!gnm_ready_slot->active && V2Ready::HasPendingWork()) {
            scheduler.PrepareInlinePass();
            if (scheduler.IsRendering()) scheduler.EndRendering();
            (void)V2Ready::PreparePass(*this);
            admit();
        }
        return gnm_ready_slot->active;
    };
    const GraphicsPipeline* pipeline = pipeline_cache.GetGraphicsPipeline(params, nullptr, true, retry_admission);
    if (!pipeline) {
        SkipCensus::NoteDraw(SkipCensus::Site::NoPipeline, SkipCensus::TakeReason());
        return;
    }
    if (pipeline->V2Stages() != 0) {
        BbStats::v2_draws.fetch_add(1, std::memory_order_relaxed);
    }
    static const bool draw_pipe_ready = bb_env_on("BB_DRAW_PIPE_READY") != 0;
    if (pipelined && pipeline->UsesReady() &&
        (!draw_pipe_ready ||
         (pipeline->UsesReadyImages() && scene_targets != nullptr && scene_targets->Reduced()))) {
        if (const GraphicsPipeline* const fb = pipeline->NonReadyFallback()) {
            V2Ready::NoteRecordFallback();
            pipeline = fb;
            for (auto* stage : pipeline->GetStages()) {
                if (stage != nullptr) {
                    const_cast<Shader::Info*>(stage)->RefreshFlatBuf();
                }
            }
        } else if (!draw_pipe_ready) {
            SkipCensus::NoteDraw(SkipCensus::Site::NoPipeline, SkipCensus::Reason::AsyncPending);
            return;
        }
    }
    const IndirectDraw indirect = {arg_address + offset, count_address, stride, max_count,
                                   vertex_sgpr_offset, u16(instance_sgpr_offset)};
    if (pipelined) {
        PostDraw(pipeline, nullptr, is_indexed, 0, nullptr, &indirect, 0, 0, guest_draw_addr,
                 submit_stamp);
        return;
    }
    DrawIndirectRecord(pipeline, is_indexed, indirect);
}

void Rasterizer::DrawIndirectRecord(const GraphicsPipeline* pipeline, bool is_indexed,
                                    const IndirectDraw& indirect) {
    auto& ctx = W().draw_bindings;
    // Indirect draws do not run DrawRecord's gate: without this reset a context reused after a
    // Ready draw would carry its prep state (usually already consumed) into BeginDraw.
    ctx.gpu_prep = {};
    const bool split_verify = draw_split_verify;
    ++work_after_early;
    ++work_total;
    buffer_cache.NewPacket();
    if (V2Series::CensusEnabled()) {
        V2Series::NoteOther();
    }
    if (DrawPipe::OnStageB()) {
        FrameCapture::Poll();
        scheduler.PopPendingOperations();
    }
    if (IsNoopDraw(Regs(), pipeline)) {
        return;
    }
    if (pipeline->UsesReady()) {
        const bool ready_images_supported = PrepareNativeReadyImages(*pipeline);
        if (ready_images_supported && V2Ready::Available() &&
            (V2Ready::NeedsEpochSync() || V2Ready::HasPendingWork() ||
             (V2Ready::BarrierFixEnabled() &&
              (!scheduler.IsRendering() ||
               (scene_targets != nullptr && scene_targets->Reduced())) &&
              V2Ready::HasWrittenTargets()))) {
            if (scheduler.IsRendering()) {
                scheduler.EndRendering();
            }
            (void)V2Ready::PreparePass(*this);
        }
        if (!ready_images_supported || !V2Ready::Available() || !GateReadyIndex(*pipeline, ctx)) {
            const GraphicsPipeline* fb = pipeline->NonReadyFallback();
            if (fb == nullptr && !DrawPipe::OnStageB() && !DrawPipe::InPassWorker()) {
                const DrawIndirectParams fb_params{
                    .vertex_sgpr_offset = u16(indirect.vertex_sgpr_offset),
                    .instance_sgpr_offset = indirect.instance_sgpr_offset,
                };
                fb = pipeline_cache.GetOrBuildNonReadyFallback(pipeline, fb_params, true);
            }
            V2Ready::NoteRecordFallback();
            if (!fb) {
                SkipCensus::NoteDraw(SkipCensus::Site::NoPipeline,
                                     SkipCensus::Reason::AsyncPending);
                return;
            }
            pipeline = fb;
            if (DrawPipe::OnStageB() || DrawPipe::InPassWorker()) {
                for (u32 i = 0; i < Shader::Info::num_ud_snapshots; ++i) {
                    auto& snap = Shader::Info::ud_snapshots[i];
                    const auto* info = snap.info;
                    if (info == nullptr) {
                        continue;
                    }
                    const u32 flat_dw = info->srt_info.flattened_bufsize_dw;
                    if (flat_dw == 0 || snap.flat_size >= flat_dw) {
                        continue;
                    }
                    auto& dst = W().fallback_flat_ud[i];
                    dst.assign(flat_dw, 0u);
                    const u32 copy_dw = std::min(snap.user_data_size, flat_dw);
                    if (copy_dw != 0 && snap.user_data != nullptr) {
                        std::memcpy(dst.data(), snap.user_data, copy_dw * sizeof(u32));
                    }
                    if (info->srt_info.walker_func && snap.user_data != nullptr) {
                        sigjmp_buf recover;
                        if (sigsetjmp(recover, 0) == 0) {
                            BineHost::SetFaultRecover(&recover);
                            info->srt_info.walker_func(snap.user_data, dst.data());
                            BineHost::SetFaultRecover(nullptr);
                        } else {
                            BineHost::SetFaultRecover(nullptr);
                            std::fill(dst.begin() + copy_dw, dst.end(), 0u);
                        }
                    }
                    snap.flat = dst.data();
                    snap.flat_size = flat_dw;
                }
                ++Shader::Info::ud_snapshot_epoch;
            } else {
                for (auto* stage : pipeline->GetStages()) {
                    if (stage != nullptr) {
                        const_cast<Shader::Info*>(stage)->RefreshFlatBuf();
                    }
                }
            }
        }
    }
    const VAddr count_address = indirect.count;
    const u32 stride = indirect.stride;
    const u32 max_count = indirect.max_count;

    // Indirect arguments may be GPU-written: leave these draws on camera fallback.
    W().motion_draw = false;
    W().motion_geometry = 0;
    const size_t prepared_before = split_verify ? scheduler.CurrentRecordBytes() : 0;
    PrepareRenderState(pipeline, ctx);
    NoteUpscalerDraw(pipeline, ctx);
    // Without the draw pipe this thread classifies the draw as DrawRecord does; otherwise the
    // packet's stage-A flag is used by BeginDraw.
    if (V2JitterShader::Enabled()) {
        if (InOrder()) {
            UpdateStageBSceneJitter(pipeline);
        }
    } else if (!DrawPipe::OnStageB()) {
        UpdateJitterPass(pipeline);
    }
    if (!BindResources(pipeline, ctx)) {
        return;
    }
    if (split_verify && scheduler.CurrentRecordBytes() != prepared_before) {
        split_prepare_records.fetch_add(1, std::memory_order_relaxed);
    }
    const auto [buffer, base] =
        buffer_cache.ObtainBuffer(indirect.args, stride * max_count, false);
    ctx.needs_barrier |= runtime.IsBufferAccessed(buffer, base, stride * max_count);
    // The arguments checked on the GPU first (vk_indirect_guard.h): a dispatch, outside the
    // render pass.
    vk::Buffer checked_args = buffer->Handle();
    u64 checked_offset = base;
    if (IndirectGuard::DrawGuardEnabled(BineHost::IndirectDrawGuard())) {
        // One guard and its ring for all threads: pass workers draw at once.
        const auto pool_lock = buffer_cache.PoolLock();
        if (!indirect_guard) {
            indirect_guard = std::make_unique<IndirectGuard>(instance, scheduler);
        }
        if (ctx.needs_barrier) {
            runtime.FlushBarriers();
            ctx.needs_barrier = false;
        }
        V2SetSkip::Invalidate();
        scheduler.EndRendering();
        std::tie(checked_args, checked_offset) =
            indirect_guard->CheckDrawArgs(*buffer, base, stride, max_count, is_indexed);
    }
    const auto& render_state = BeginRendering(pipeline, ctx);
    CutPendingPassBefore(render_state);

    if (pipeline->VertexPulled()) {
        ctx.vertex_binds.num_buffers = 0;
        V2VertexPull::NoteDraw();
        V2VertexPull::EnsureVertexInput(scheduler, instance.IsVertexInputDynamicState());
    } else {
        BindVertexBuffers(pipeline, ctx);
    }
    if (is_indexed) {
        BindIndexBuffer(0, ctx);
    }

    const VideoCore::Buffer* count_buf = nullptr;
    u64 count_off = 0;
    if (count_address != 0) {
        const auto [buf, off] = buffer_cache.ObtainBuffer(count_address, 4, false);
        count_buf = buf;
        count_off = off;
        ctx.needs_barrier |= runtime.IsBufferAccessed(count_buf, count_off, 4);
    }

    if (ctx.needs_barrier) {
        runtime.FlushBarriers();
        V2SetSkip::Invalidate();
    }

    ScaleToTarget(pipeline, ctx);
    ctx.is_indirect = true;
    BeginDraw(pipeline, render_state, is_indexed, true, ctx);
    if (!scheduler.SecondaryAborted() && GameVkDirect::Enabled() && pipeline->UsesReady()) {
        const auto& regs = Regs();
        const bool hw_vfetch =
            GameVkDirect::HwVfetchEnabled() && instance.IsVertexInputDynamicState();
        const GraphicsPipeline* const catalog =
            (hw_vfetch || DrawPipe::OnStageB()) ? pipeline : pipeline_cache.CatalogTwin(pipeline);
        if (catalog != nullptr) {
            GameVkDirect::NotePublishPipeline(
                *catalog, *catalog, regs, pipeline->Handle(), true,
                indirect.vertex_sgpr_offset, indirect.instance_sgpr_offset);
        }
        PublishGameVkDrawEnv(ctx);
    }

    const u32 expected_stride =
        is_indexed ? sizeof(VkDrawIndexedIndirectCommand) : sizeof(VkDrawIndirectCommand);
    ASSERT(stride == expected_stride);
    const Pipeline* const pipe = pipeline;
    const vk::Buffer args = checked_args;
    const u64 args_offset = checked_offset;
    const vk::Buffer counts = count_address != 0 ? count_buf->Handle() : vk::Buffer{};
    const u64 counts_offset = count_address != 0 ? count_off : 0;
    const auto* vs_crumb = pipeline->GetStages()[u32(Shader::SwStage::Vertex)];
    const auto* ps_crumb = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
    const Breadcrumbs::Crumb crumb{
        .kind = Breadcrumbs::Kind::DrawIndirect,
        .hash = {vs_crumb ? vs_crumb->pgm_hash : 0, ps_crumb ? ps_crumb->pgm_hash : 0},
        .program = {vs_crumb ? vs_crumb->ProgramBase() : 0,
                    ps_crumb ? ps_crumb->ProgramBase() : 0},
        .address = indirect.args,
        .count = {max_count, stride, 0},
    };
    if (auto* profiler = GpuProfiler::Get()) {
        static const bool per_draw = bb_env_on("BB_GPU_PROFILE_DRAWS");
        if (per_draw) {
            const u64 vs = crumb.hash[0], ps = crumb.hash[1];
            const u64 key = (vs * 0x9E3779B97F4A7C15ull) ^ (ps + 0x7654321ull);
            profiler->MarkInPass(key, [&] {
                return fmt::format("indirect draw vs {:016x} ps {:016x} max {}{}", vs, ps, max_count,
                                   counts ? " counted" : "");
            });
        }
    }
    // BB_V2_TABLE_DRAW_ID: the indirect draw records its own command, so it names the row here
    // (the batch path handles it inside MultiDrawEmitDraw).
    MultiDrawEnsureTableRow(scheduler, *pipe, ctx.table_row);
    scheduler.RecordCrumb(crumb, [=](vk::CommandBuffer cmdbuf) {
        const vk::Pipeline handle = pipe->Handle();
        if (!handle) {
            SkipCensus::NoteDraw(SkipCensus::Site::NoPipeline, SkipCensus::Reason::AsyncPending);
            return;
        }
        SkipCensus::NoteDraw(SkipCensus::Site::Recorded);
        cmdbuf.bindPipeline(vk::PipelineBindPoint::eGraphics, handle);
        if (is_indexed) {
            if (counts) {
                cmdbuf.drawIndexedIndirectCount(args, args_offset, counts, counts_offset, max_count,
                                                stride);
            } else {
                cmdbuf.drawIndexedIndirect(args, args_offset, max_count, stride);
            }
        } else if (counts) {
            cmdbuf.drawIndirectCount(args, args_offset, counts, counts_offset, max_count, stride);
        } else {
            cmdbuf.drawIndirect(args, args_offset, max_count, stride);
        }
    });
    scheduler.InvalidatePassDedup();

    ResetBindings(false, ctx);
    scheduler.KickRecording();
}

void Rasterizer::PrepareMotion(const GraphicsPipeline* pipeline, DrawBindingContext& ctx,
                               bool is_indexed, u32 index_offset) {
    const auto& regs = Regs();
    BB_SECTION(Motion);
    const auto& vs = pipeline->GetStage(Shader::SwStage::Vertex);
    const auto [base_vertex, first_instance] =
        GetDrawOffsets(regs, vs, pipeline->GetFetchShader());
    const u32 index_size =
        regs.index_buffer_type.index_type == Gcn::IndexType::Index16 ? 2u : 4u;
    const VAddr index_address = is_indexed
        ? regs.index_base_address.Address<VAddr>() + u64(index_offset) * index_size : 0;
    // Without a character-size skeleton the draw is gated on its bone palette changing
    // since last frame (model constants follow the camera, the palette does not). The
    // check comes first: most gated draws are static world pieces with long index lists.
    static const bool all_motion = bb_env_on("BB_OBJECT_MOTION_ALL");
    // Instanced draws (foliage) hash their per-instance matrices into the draw's identity and
    // every draw anchors its object by the first bone's translation (Motion::Draw, Anchor).
    const u32 instances = regs.num_instances.NumInstances();
    // BB_V2_INSTANCE_MOTION: a v2 program that takes a world matrix per instance and has no
    // bones: its instances find their history by the hash of their matrices, not by their
    // index and the draw's instance count (culling repacks them every frame).
    const GcnV2::Plan::MotionPlan* instance_plan = nullptr;
    if (instances > 1 && V2InstanceMotionEnabled() && object_motion->Enabled()) {
        const auto* plan = pipeline->V2MotionPlan(u32(Shader::SwStage::Vertex));
        if (plan != nullptr && plan->has_instance_matrix && !plan->has_bone_palette &&
            HashV2Instances(*plan, instances, first_instance)) {
            instance_plan = plan;
        }
    }
    // BB_V2_MOTION_LOG=1: the first instanced draws that have an instance matrix in the plan.
    static const bool motion_log = bb_env_on("BB_V2_MOTION_LOG");
    if (motion_log && instances > 1) {
        static u32 told = 0;
        const auto* plan = pipeline->V2MotionPlan(u32(Shader::SwStage::Vertex));
        if (plan != nullptr && plan->has_instance_matrix && told++ < 24) {
            std::printf("V2 instance motion: vs %016llx instances %u first %u bones %d "
                        "procedural %d hashed %d (stride %u, buffer %llu bytes)\n",
                        (unsigned long long)vs.pgm_hash, instances, first_instance,
                        int(plan->has_bone_palette), int(plan->has_procedural_vertex_offset),
                        int(instance_plan != nullptr), v2_motion.instance_stride,
                        (unsigned long long)v2_motion.instance_size);
        }
    }
    bool gated = !all_motion && instance_plan == nullptr;
    u64 palette = 0, instance_data = 0;
    Motion::Anchor anchor{};
    const auto visit_vs_buffers = [&](auto&& visitor) {
        if (pipeline->UsesReady()) {
            const auto ud = vs.UserData();
            for (const auto& desc : pipeline->V2Descriptors(u32(Shader::SwStage::Vertex))) {
                if (desc.kind != ShaderV2::DescriptorKind::StorageBuffer) {
                    continue;
                }
                std::array<u32, 8> words{};
                if (!V2BindTables::Resolve(desc, ud, words)) {
                    continue;
                }
                Gcn::Buffer sharp{};
                std::memcpy(&sharp, words.data(), sizeof(sharp));
                visitor(sharp);
            }
        } else {
            for (const auto& resource : vs.buffers) {
                if (resource.IsSpecial()) {
                    continue;
                }
                visitor(resource.GetSharp(vs));
            }
        }
    };
    if (instance_plan == nullptr) {
        BB_SECTION(MotionHash);
        visit_vs_buffers([&](const Gcn::Buffer& buffer) {
            const u32 size = buffer.GetSize();
            if (!buffer.Valid() || buffer.GetStride() != 16) return;
            const auto role = Motion::ClassifyBuffer(size);
            if (role == Motion::BufferRole::Other) return;
            const VAddr address = buffer.base_address;
            if (!memory->IsValidGpuMapping(address, 0) ||
                memory->ClampRangeSize(address, size) != size) {
                return;
            }
            const void* data = reinterpret_cast<const void*>(address);
            if (!anchor.valid) {
                const float* bone = static_cast<const float*>(data);
                anchor = {bone[3], bone[7], bone[11], true};
            }
            // The instances' 3x4 world matrices (a 48-byte stride buffer) up to the instance count;
            // past them and in the other buffers the game leaves per-frame data.
            if (instances > 1 && size % 48 == 0) {
                instance_data = XXH3_64bits_withSeed(data, std::min<u64>(size, u64(instances) * 48),
                                                     instance_data | 1);
            }
            if (role == Motion::BufferRole::Skeleton) {
                gated = false;
            } else if (gated) {
                palette = XXH3_64bits_withSeed(data, size, palette);
            }
        });
    }
    if (object_motion->Tracing()) {
        std::printf("Motion trace: vs %016llx geometry %llx indices %llx count %u inst %u gated %d",
                    (unsigned long long)vs.pgm_hash, (unsigned long long)W().motion_geometry,
                    (unsigned long long)index_address, regs.num_indices,
                    regs.num_instances.NumInstances(), int(gated));
        visit_vs_buffers([&](const Gcn::Buffer& buffer) {
            if (!buffer.Valid() || buffer.GetStride() != 16) return;
            const u32 size = buffer.GetSize();
            const VAddr address = buffer.base_address;
            std::printf(" | buf %u @%llx", size, (unsigned long long)address);
            if (size >= 48 && memory->IsValidGpuMapping(address, 0) &&
                memory->ClampRangeSize(address, 48) == 48) {
                const float* m = reinterpret_cast<const float*>(address);
                std::printf(" t0 %.2f %.2f %.2f", m[3], m[7], m[11]);
                const u32 head = std::min<u32>(size, regs.num_instances.NumInstances() * 48);
                std::printf(" h %08x/%08x", u32(XXH3_64bits(m, size)), u32(XXH3_64bits(m, head)));
            }
        });
        std::printf("\n");
    }
    ctx.push_data.motion_param = 0;
    bool moving = !gated;
    if (!moving) {
        BB_SECTION(MotionGate);
        moving = object_motion->Moving({.shader = vs.pgm_hash,
                                         .geometry = W().motion_geometry,
                                         .indices = index_address,
                                         .index_count = regs.num_indices,
                                         .instances = instances,
                                         .first_instance = first_instance},
                                        palette, anchor);
    }
    if (moving) {
        Motion::VertexRange range{base_vertex, regs.num_indices};
        u64 topology = 0;
        if (is_indexed) {
            range = {};
            const u64 bytes = u64(regs.num_indices) * index_size;
            if (index_address && memory->IsValidGpuMapping(index_address, 0) &&
                memory->ClampRangeSize(index_address, bytes) == bytes) {
                const bool restart = regs.enable_primitive_restart != 0;
                const u32 count = regs.num_indices;
                BB_SECTION(MotionIndex);
                const auto scanned = object_motion->IndexRange(
                    {index_address, count, index_size, s32(base_vertex), restart}, [&] {
                        const auto* data = reinterpret_cast<const void*>(index_address);
                        const auto scan_range =
                            index_size == 2
                                ? Motion::IndexedRange(
                                      std::span(static_cast<const u16*>(data), count),
                                      s32(base_vertex), restart)
                                : Motion::IndexedRange(
                                      std::span(static_cast<const u32*>(data), count),
                                      s32(base_vertex), restart);
                        return Motion::IndexRangeCache::Result{scan_range,
                                                               XXH3_64bits(data, bytes)};
                    });
                range = scanned.range;
                topology = scanned.topology;
            }
        }
        BB_SECTION(MotionPrepare);
        if (instance_plan != nullptr) {
            ctx.push_data.motion_param = object_motion->PrepareInstancedDraw({
                .shader = vs.pgm_hash,
                .geometry = W().motion_geometry,
                .indices = index_address,
                .topology = topology,
                .index_count = regs.num_indices,
                .instances = instances,
                .first_instance = first_instance,
                .vertices = range,
            }, W().v2_instance_hashes, !instance_plan->has_procedural_vertex_offset ||
                                       v2_motion.camera_relative);
        } else
        ctx.push_data.motion_param = object_motion->PrepareDraw({
            .shader = vs.pgm_hash,
            .geometry = W().motion_geometry,
            .indices = index_address,
            .topology = topology,
            .instance_data = instance_data,
            .index_count = regs.num_indices,
            .instances = instances,
            .first_instance = first_instance,
            .vertices = range,
        }, anchor);
    }
}

void Rasterizer::PrepareSpanCeConstants(GameVkDirect::RecordedSpan& span) {
    if (span.ce_draws.empty() || !V2ReadyCeRing::Enabled()) {
        return;
    }
    const u64 tick = scheduler.CurrentTick();
    for (const GameVkDirect::CeConstDraw& ce : span.ce_draws) {
        if (ce.ready_read_index >= span.ready_reads.size()) {
            continue;
        }
        GameVkDirect::ReadyDrawReads& read = span.ready_reads[ce.ready_read_index];
        if (read.pipeline == nullptr) {
            continue;
        }
        boost::container::static_vector<V2ReadyCeRing::OverrideEntry, 6> overrides;
        std::array<u16, 5> redir_mask{};
        for (const Shader::Info* stage : read.pipeline->GetStages()) {
            if (stage == nullptr) {
                continue;
            }
            const u32 st = u32(stage->sw_stage);
            if (st >= 5) {
                continue;
            }
            const u16 mask = read.pipeline->ReadyConstOnlyRootMask(st);
            if (mask == 0) {
                continue;
            }
            std::span<const u32> ud;
            if (stage->sw_stage == Shader::SwStage::Vertex) {
                ud = read.vs_ud;
            } else if (stage->sw_stage == Shader::SwStage::Fragment) {
                ud = read.ps_ud;
            } else if (const auto* prep_in = GameVkDirect::InputPtr(ce.prep_slot)) {
                switch (stage->sw_stage) {
                case Shader::SwStage::TessellationControl:
                    ud = prep_in->aux_ud[Shader::AbiV2::ReadyAuxSlotHull];
                    break;
                case Shader::SwStage::TessellationEval:
                    ud = prep_in->aux_ud[Shader::AbiV2::ReadyAuxSlotDomain];
                    break;
                case Shader::SwStage::Geometry:
                    ud = prep_in->aux_ud[Shader::AbiV2::ReadyAuxSlotGeometry];
                    break;
                default: break;
                }
            }
            const auto bytes = read.pipeline->ReadyRootBytes(st);
            for (u32 r = 0; r < 16 && r < bytes.size(); ++r) {
                if ((mask & (1u << r)) == 0 || bytes[r] == 0 || r + 1 >= ud.size()) {
                    continue;
                }
                if (overrides.size() >= 6) {
                    break;
                }
                const VAddr guest_va = u64(ud[r]) | (u64(ud[r + 1] & 0xFFFFu) << 32);
                const u64 snap_bda = V2ReadyCeRing::Lookup(guest_va, bytes[r], tick);
                if (snap_bda != 0) {
                    overrides.push_back({u8(st), u8(r), snap_bda});
                    redir_mask[st] |= u16(1u << r);
                }
            }
        }
        if (!overrides.empty()) {
            const u64 ov_bda = V2ReadyCeRing::AllocOverrides(overrides, tick);
            if (ov_bda != 0) {
                GameVkDirect::WriteInputCeOverride(ce.prep_slot, ov_bda);
                read.ce_redirected_mask = redir_mask;
            }
        }
    }
}

void Rasterizer::PrepareSpanDynamicMotion(const GameVkDirect::RecordedSpan& span) {
    if (span.dynamic_motion.empty() || !object_motion || !object_motion->Enabled()) {
        return;
    }
    static const bool all_motion = bb_env_on("BB_OBJECT_MOTION_ALL");
    const bool instance_motion = V2InstanceMotionEnabled();
    const bool quantize = V2Motion::InstanceQuantizeEnabled();
    std::vector<u64> instance_hashes;
    for (const GameVkDirect::DynamicMotionDraw& dyn : span.dynamic_motion) {
        if (dyn.pipeline == nullptr) {
            continue;
        }
        const auto& vs = dyn.pipeline->GetStage(Shader::SwStage::Vertex);
        const auto descriptors = dyn.pipeline->V2Descriptors(u32(Shader::SwStage::Vertex));
        const std::span<const u32> ud{dyn.vs_ud};

        // Match PrepareReadyResources's pulled-attribute geometry identity.
        u64 motion_geometry = 0;
        const auto& fetch = dyn.pipeline->GetFetchShader();
        if (fetch && !fetch->attributes.empty()) {
            std::array<Gcn::Buffer, MaxVertexBufferCount> pulled_sharps{};
            const u32 attr_count =
                u32(std::min<size_t>(fetch->attributes.size(), pulled_sharps.size()));
            for (u32 i = 0; i < attr_count; ++i) {
                const auto& attr = fetch->attributes[i];
                std::array<u32, 4> words{};
                if (attr.sgpr_base == Shader::IR::NumScalarRegs) {
                    for (u32 w = 0; w < 4 && attr.dword_offset + w < ud.size(); ++w) {
                        words[w] = ud[attr.dword_offset + w];
                    }
                } else if (attr.sgpr_base + 1u < ud.size()) {
                    const VAddr table =
                        u64(ud[attr.sgpr_base]) | (u64(ud[attr.sgpr_base + 1u] & 0xFFFFu) << 32);
                    V2BindTables::Snapshot(table + u64(attr.dword_offset) * 4u, 16u, words);
                }
                Gcn::Buffer sharp{};
                std::memcpy(&sharp, words.data(), sizeof(sharp));
                sharp.base_address += attr.inst_offset;
                if (attr.data_format) {
                    sharp.data_format = attr.data_format;
                    sharp.num_format = attr.num_format;
                }
                pulled_sharps[i] = sharp;
            }
            if (attr_count != 0) {
                motion_geometry =
                    XXH3_64bits(pulled_sharps.data(), attr_count * sizeof(Gcn::Buffer));
            }
        }
        if (motion_geometry == 0) {
            motion_geometry = vs.pgm_hash | 1ull;
        }

        const GcnV2::Plan::MotionPlan* instance_plan = nullptr;
        if (dyn.instances > 1 && dyn.instances <= 16384 && instance_motion) {
            const auto* plan = dyn.pipeline->V2MotionPlan(u32(Shader::SwStage::Vertex));
            if (plan != nullptr && plan->has_instance_matrix && !plan->has_bone_palette &&
                plan->instance_slot != GcnV2::Plan::NoSlot) {
                const u32 target_binding =
                    Shader::AbiV2::ResourceBinding(true, plan->instance_slot);
                for (const auto& desc : descriptors) {
                    if (desc.binding != target_binding ||
                        desc.kind != ShaderV2::DescriptorKind::StorageBuffer) {
                        continue;
                    }
                    std::array<u32, 8> words{};
                    if (!V2BindTables::Resolve(desc, ud, words)) {
                        break;
                    }
                    Gcn::Buffer sharp{};
                    std::memcpy(&sharp, words.data(), sizeof(sharp));
                    const VAddr addr = sharp.base_address;
                    const u64 clamped =
                        addr != 0 && sharp.GetSize() != 0 && memory->IsValidGpuMapping(addr, 0)
                            ? memory->ClampRangeSize(addr, sharp.GetSize())
                            : 0;
                    const u32 stride = plan->instance_stride != 0 ? plan->instance_stride
                                       : sharp.GetStride() >= 48  ? sharp.GetStride()
                                       : clamped % 48 == 0        ? 48
                                                                  : 0;
                    if (stride >= 48 && stride <= 256) {
                        const u32 bytes = std::min<u32>(stride, 64);
                        const u64 last = u64(plan->instance_offset) +
                                         (u64(dyn.first_instance) + dyn.instances - 1) * stride +
                                         bytes;
                        if (last <= clamped && memory->ClampRangeSize(addr, last) == last) {
                            const auto* data = reinterpret_cast<const u8*>(addr);
                            instance_hashes.resize(dyn.instances);
                            for (u32 i = 0; i < dyn.instances; ++i) {
                                const void* matrix =
                                    data + plan->instance_offset +
                                    (u64(dyn.first_instance) + i) * stride;
                                instance_hashes[i] =
                                    V2Motion::HashInstanceMatrix(matrix, bytes, quantize);
                            }
                            instance_plan = plan;
                        }
                    }
                    break;
                }
            }
        }

        bool gated = !all_motion && instance_plan == nullptr;
        u64 palette = 0, instance_data = 0;
        Motion::Anchor anchor{};
        if (instance_plan == nullptr) {
            for (const auto& desc : descriptors) {
                if (desc.kind != ShaderV2::DescriptorKind::StorageBuffer) {
                    continue;
                }
                std::array<u32, 8> words{};
                if (!V2BindTables::Resolve(desc, ud, words)) {
                    continue;
                }
                Gcn::Buffer buffer{};
                std::memcpy(&buffer, words.data(), sizeof(buffer));
                const u32 size = buffer.GetSize();
                if (!buffer.Valid() || buffer.GetStride() != 16) {
                    continue;
                }
                const auto role = Motion::ClassifyBuffer(size);
                if (role == Motion::BufferRole::Other) {
                    continue;
                }
                const VAddr address = buffer.base_address;
                if (!memory->IsValidGpuMapping(address, 0) ||
                    memory->ClampRangeSize(address, size) != size) {
                    continue;
                }
                const void* data = reinterpret_cast<const void*>(address);
                if (!anchor.valid) {
                    const float* bone = static_cast<const float*>(data);
                    anchor = {bone[3], bone[7], bone[11], true};
                }
                if (dyn.instances > 1 && size % 48 == 0) {
                    instance_data = XXH3_64bits_withSeed(
                        data, std::min<u64>(size, u64(dyn.instances) * 48), instance_data | 1);
                }
                if (role == Motion::BufferRole::Skeleton) {
                    gated = false;
                } else if (gated) {
                    palette = XXH3_64bits_withSeed(data, size, palette);
                }
            }
        }

        bool moving = !gated;
        if (!moving) {
            moving = object_motion->Moving({.shader = vs.pgm_hash,
                                            .geometry = motion_geometry,
                                            .indices = dyn.index_addr,
                                            .index_count = dyn.count,
                                            .instances = dyn.instances,
                                            .first_instance = dyn.first_instance},
                                           palette, anchor);
        }
        u32 motion_param = 0;
        if (moving) {
            Motion::VertexRange range{u32(dyn.first_vertex), dyn.count};
            u64 topology = 0;
            if (dyn.index_addr != 0 && dyn.index_size != 0) {
                range = {};
                const u64 bytes = u64(dyn.count) * dyn.index_size;
                if (memory->IsValidGpuMapping(dyn.index_addr, 0) &&
                    memory->ClampRangeSize(dyn.index_addr, bytes) == bytes) {
                    const bool restart = dyn.primitive_restart;
                    const u32 count = dyn.count;
                    const u8 index_size = dyn.index_size;
                    const s32 base_vertex = dyn.first_vertex;
                    const VAddr index_address = dyn.index_addr;
                    const auto scanned = object_motion->IndexRange(
                        {index_address, count, index_size, base_vertex, restart}, [&] {
                            const auto* data = reinterpret_cast<const void*>(index_address);
                            const auto scan_range =
                                index_size == 2
                                    ? Motion::IndexedRange(
                                          std::span(static_cast<const u16*>(data), count),
                                          base_vertex, restart)
                                    : Motion::IndexedRange(
                                          std::span(static_cast<const u32*>(data), count),
                                          base_vertex, restart);
                            return Motion::IndexRangeCache::Result{scan_range,
                                                                   XXH3_64bits(data, bytes)};
                        });
                    range = scanned.range;
                    topology = scanned.topology;
                }
            }
            if (instance_plan != nullptr) {
                motion_param = object_motion->PrepareInstancedDraw(
                    {
                        .shader = vs.pgm_hash,
                        .geometry = motion_geometry,
                        .indices = dyn.index_addr,
                        .topology = topology,
                        .index_count = dyn.count,
                        .instances = dyn.instances,
                        .first_instance = dyn.first_instance,
                        .vertices = range,
                    },
                    instance_hashes,
                    !instance_plan->has_procedural_vertex_offset || v2_motion.camera_relative);
            } else {
                motion_param = object_motion->PrepareDraw(
                    {
                        .shader = vs.pgm_hash,
                        .geometry = motion_geometry,
                        .indices = dyn.index_addr,
                        .topology = topology,
                        .instance_data = instance_data,
                        .index_count = dyn.count,
                        .instances = dyn.instances,
                        .first_instance = dyn.first_instance,
                        .vertices = range,
                    },
                    anchor);
            }
        }
        GameVkDirect::WriteInputMotionParam(dyn.slot, motion_param);
    }
}

void Rasterizer::BeginDraw(const GraphicsPipeline* pipeline, const RenderState& state,
                           bool is_indexed, bool jitter_eligible, DrawBindingContext& ctx,
                           const V2Ready::GpuPrepDraw* pre_dispatched) {
    // BB_DRAW_SPLIT=verify: this is the record phase; everything before it (BindResources,
    // BeginRendering, the vertex/index resolves, ScaleToTarget, the motion parameters) is
    // preparation and may fill the context. The record phase must only read it. The snapshot
    // and the check are out of line: when the split is not being verified, the record path
    // pays one predictable branch.
    // BB_VK_GAME_SECONDARIES: a command before this draw (a binding, a publish) refused the
    // capture; nothing of the draw may be recorded into the dead secondary.
    if (scheduler.SecondaryAborted()) {
        return;
    }
    const bool split_verify = draw_split_verify;
    if (split_verify) {
        CaptureDrawSplit(ctx);
    }
    draw_jitter = {};
    std::array<float, 2> pass_pixel_jitter{};
    std::array<float, 2> pass_ndc_jitter{};
    if (V2JitterShader::Enabled()) {
        ComputeScenePassJitter(ctx, pass_pixel_jitter, pass_ndc_jitter);
        const bool has_v2_vs =
            (pipeline->GetGraphicsKey().v2_stages & (1u << u32(Shader::SwStage::Vertex))) != 0;
        if (inf_taa_fsr && inf_taa_fsr->SceneJitterEnabled() && InOrder() &&
            b_scene_jitter.scene_pass) {
            if (!has_v2_vs && b_scene_jitter.scene_draw) {
                draw_jitter = pass_pixel_jitter;
            }
        } else if (upscaler->Enabled() && ctx.db_desc.first &&
                   ctx.db_desc.first == camera_motion->Depth()) {
            if (!has_v2_vs && jitter_eligible) {
                draw_jitter = pass_pixel_jitter;
            }
        }
        b_pass_pixel_jitter = pass_pixel_jitter;
    } else {
        b_pass_pixel_jitter = {};
        // BB_INF_TAA_JITTER: the scene's sub-pixel shift is a viewport offset, not a changed
        // projection matrix. It moves every rasterized draw by the same fraction of a pixel, whether
        // its vertex shader builds clip.xy from the camera constant buffer or from a per-instance
        // MVP that already contains the camera; the depth prepass and the G-buffer therefore land on
        // the same pixel grid. Stage A marked the scene draws; the packet carries the frame's phase.
        const bool stage_b = DrawPipe::OnStageB();
        const u32 jitter_phase = stage_b ? W().packet_jitter_phase : scene_jitter.phase;
        const bool scene_draw = stage_b ? W().packet_jitter_scene != 0 : scene_jitter.scene_draw;

        if (scene_draw && inf_taa_fsr && inf_taa_fsr->SceneJitterEnabled()) {
            draw_jitter = inf_taa_fsr->JitterForPhase(jitter_phase);
        } else if (jitter_eligible && upscaler->Enabled() && ctx.db_desc.first &&
                   ctx.db_desc.first == camera_motion->Depth()) {
            // The generic upscaler's sub-pixel jitter, for geometry drawn with the scene depth.
            draw_jitter = upscaler->Jitter();
        }
    }
    const RenderState& draw_state = state;
    {
        V2Ready::DrawPhases::Phase ph{V2Ready::Active(), V2Ready::PhB_DynPrepare};
        if (PassLight::Active()) {
            // The pass was certified before its first draw; vertex/index resolution can still
            // make the page table pending since then. Then publish as the ordinary path would
            // (light draws of the pass after it fall back, pass_light.h).
            if (V2Ready::Available() && !scheduler.InSecondary() &&
                (V2Ready::HasPendingWork() || V2Ready::NeedsEpochSync())) {
                if (scheduler.IsRendering()) {
                    scheduler.EndRendering();
                }
                V2Ready::PreparePass(*this);
                // A capture cannot hold the prepare's dispatches and copies; ending the pass
                // refused it, and nothing more of this draw may go into the dead buffer.
                if (scheduler.SecondaryAborted()) {
                    return;
                }
            }
        } else if (V2Ready::Available() && !scheduler.InSecondary()) {
            // BB_V2_READY_B_COUNTERS needs the pending flags even when the pass already begins;
            // otherwise the pass-start short circuit stays as it was.
            const bool counters = V2Ready::PrepareCountersEnabled();
            static const bool skip_idle = bb_env_on("BB_V2_READY_B_SKIP_IDLE");
            const bool not_rendering = !scheduler.IsRendering();
            const bool will_begin = scheduler.WillBeginRendering(draw_state);
            bool pending = false;
            bool epoch = false;
            bool need = false;
            if (skip_idle) {
                // A new pass alone publishes nothing: the page table and the image/sampler
                // tables only need a flush when a pending flag says so. The call sites below
                // still prepare whenever this draw needs an unpublished sequence.
                pending = V2Ready::HasPendingWork();
                // Only a draw with Ready images reads the image table (RecordAllowed and
                // PipelineAllowed use the same condition). A written target republish is
                // therefore needed here for those draws, before their commands are recorded;
                // counting it for every draw would end a pass for a picture that never reads it.
                if (pipeline->UsesReadyImages()) {
                    pending = pending || V2Ready::HasWrittenTargets();
                }
                epoch = V2Ready::NeedsEpochSync();
                need = pending || epoch;
            } else {
                need = not_rendering || will_begin;
                if (pipeline->UsesReady() && (!need || counters)) {
                    pending = V2Ready::HasPendingWork();
                    epoch = V2Ready::NeedsEpochSync();
                    need = need || pending || epoch;
                }
            }
            if (need) {
                u32 reasons = 0;
                if (not_rendering) {
                    reasons |= V2Ready::CallNotRendering;
                }
                if (will_begin) {
                    reasons |= V2Ready::CallWillBegin;
                }
                if (pending) {
                    reasons |= V2Ready::CallPending;
                }
                if (epoch) {
                    reasons |= V2Ready::CallEpoch;
                }
                const bool ended = scheduler.IsRendering();
                if (ended) {
                    scheduler.EndRendering();
                }
                if (counters) {
                    V2Ready::NotePrepareCall(V2Ready::PrepareSite::BeginDraw, reasons,
                                             V2Ready::PendingWorkMask(), ended);
                }
                // Vertex/index resolution can publish a new mirror into the page table, and Ready
                // admissions/modified textures can enqueue barriers or table updates. Prepare outside any
                // active render pass before deciding the pass's dynamic-state and PendingPassCut boundary.
                V2Ready::PreparePass(*this);
                // The prepare records its dispatches, copies and barriers into the primary: a
                // capture cannot hold them (the ended pass refused it), so stop the draw here.
                if (scheduler.SecondaryAborted()) {
                    return;
                }
            }
        }
    }
    // A new render pass sets its viewports and scissors again, even when the state tracker has
    // them already: single frames were drawn with the 960x540 viewport of the passes before (the
    // final picture in the top-left quarter, black around it; docs/Flicker_video_2026-10-17.ru.md).
    // BB_DYNAMIC_STATE_ALWAYS=1 (diagnostics): all dynamic state again at every draw.
    static const bool dynamic_always = bb_env_on("BB_DYNAMIC_STATE_ALWAYS");
    const bool pass_starts = scheduler.WillBeginRendering(draw_state);
    if (ctx.gpu_prep.enabled && pipeline != nullptr && pipeline->UsesReady()) {
        // A row the pass recorder dispatched in a batch before replay_one(0) stays valid for this
        // draw whether the pass is being opened here, already open (an inline tail draw), or is
        // the secondary capture: there is nothing left to dispatch, and an open render pass must
        // not degrade the draw to a host row. The epoch check keeps a row whose tables moved out.
        const bool pre_dispatched_row = pre_dispatched != nullptr && pre_dispatched->enabled &&
                                        pre_dispatched->gpu &&
                                        pre_dispatched->table_epoch == V2Ready::PublishedEpoch();
        if (pre_dispatched_row) {
            ctx.gpu_prep = *pre_dispatched;
        } else if (pass_starts && !scheduler.IsRendering() && !scheduler.InStream() &&
                   pipeline != nullptr && (!PassLight::Enabled() || ctx.gpu_prep.verify)) {
            ctx.gpu_prep.motion_param = ctx.push_data.motion_param;
            if (ctx.gpu_prep.verify) {
                // Build the CPU reference row before the dispatch publishes its input record:
                // the record must be complete before the command buffer may read it.
                (void)PrepareVerifyReferenceRow(*pipeline, ctx);
            }
            if (!V2Ready::GpuPrepDispatch(*this, scheduler, pipeline->IsMultiStageReady(),
                                          ctx.gpu_prep)) {
                ctx.gpu_prep.gpu = false;
            }
        } else {
            ctx.gpu_prep.gpu = false;
        }
    }
    if (pass_starts && v2_jitter_shader && V2JitterShader::Enabled()) {
        const bool force_write =
            !InOrder() || &W() != &main_worker || pass_runner != nullptr || pool_stream != nullptr;
        v2_jitter_shader->UpdatePassJitter(scheduler, pass_ndc_jitter, force_write);
        // The direct flush opens some passes itself; it writes this value before its draws run
        // and may append to this pass only while the value still matches.
        b_pass_jitter_ndc = pass_ndc_jitter;
        jitter_pass_ndc = pass_ndc_jitter;
        jitter_pass_valid = true;
    }
    {
        V2Ready::DrawPhases::Phase ph{V2Ready::Active(), V2Ready::PhB_DynState};
        PassLight::StatsScope light_dyn{PassLight::Stat::DynEmit};
        if (pass_starts && scheduler.PendingPassCut()) {
            // BB_PASS_MT: the deferred segment cut must happen at the pass boundary but before this
            // draw's dynamic state is recorded, or the new segment's first draws have none
            // (validation VUID 04876...). EndRendering first: a cut inside an open pass would end the
            // command buffer with the pass still open.
            scheduler.EndRendering();
            scheduler.CutPendingSegmentBeforePass();
            // A cut that became pending after the draw's vertex/index commands were recorded leaves
            // them in the previous segment; record them again in the new one.
            if (pipeline != nullptr && pipeline->VertexPulled()) {
                V2VertexPull::EnsureVertexInput(scheduler, instance.IsVertexInputDynamicState());
            } else {
                EmitVertexBuffers(ctx);
            }
            if (is_indexed) {
                EmitIndexBuffer(ctx);
            }
        }
        if (dynamic_always) {
            scheduler.GetDynamicState().Invalidate();
            scheduler.InvalidateCommandDedup();
        } else if (pass_starts) {
            scheduler.GetDynamicState().InvalidateViewports();
        }
        UpdateDynamicStateForDraw(pipeline, is_indexed, ctx);
    }
    // BB_DISPLAY_WATCH=1 (diagnostics): every draw into a display buffer, with its sizes and state.
    static const bool display_watch = bb_env("BB_DISPLAY_WATCH") != nullptr;
    // BB_DISPLAY_WATCH_TARGET=addr: also every draw into that color target.
    static const VAddr watch_target = [] {
        const char* env = bb_env("BB_DISPLAY_WATCH_TARGET");
        return env ? VAddr(std::strtoull(env, nullptr, 16)) : VAddr{0};
    }();
    if (display_watch && Regs().color_buffers[0] &&
        (FrameCapture::IsDisplayBuffer(Regs().color_buffers[0].Address()) ||
         Regs().color_buffers[0].Address() == watch_target)) {
        const auto& rvp = Regs().viewports[0];
        std::printf("Display watch regs: vp0 %g %g %g %g vte %#x jitter %g,%g new pass %d\n", rvp.xscale,
                    rvp.xoffset, rvp.yscale, rvp.yoffset, std::bit_cast<u32>(Regs().viewport_control),
                    draw_jitter[0], draw_jitter[1], int(scheduler.WillBeginRendering(draw_state)));
        const auto& ds = scheduler.GetDynamicState();
        const auto& vps = ds.CurrentViewports();
        const auto& scs = ds.CurrentScissors();
        const auto* ps = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
        const auto& image = texture_cache.GetImage(ctx.cb_descs[0].first).info;
        std::printf("Display watch: gpu frame %llu flips %llu vs %08x ps %08x pass %ux%u image %ux%u scale %g,%g "
                    "vp %g,%g %gx%g sc %d,%d %ux%u clipoff %d push %g,%g,%g,%g\n",
                    (unsigned long long)BbStats::gpu_frames.load(std::memory_order_relaxed),
                    (unsigned long long)FrameCapture::Flips(),
                    u32(pipeline->GetStage(Shader::SwStage::Vertex).pgm_hash), u32(ps ? ps->pgm_hash : 0),
                    draw_state.width, draw_state.height, image.size.width, image.size.height, target_scale[0],
                    target_scale[1], vps.empty() ? 0.f : vps[0].x, vps.empty() ? 0.f : vps[0].y,
                    vps.empty() ? 0.f : vps[0].width, vps.empty() ? 0.f : vps[0].height,
                    scs.empty() ? 0 : scs[0].offset.x, scs.empty() ? 0 : scs[0].offset.y,
                    scs.empty() ? 0u : scs[0].extent.width, scs.empty() ? 0u : scs[0].extent.height,
                    int(Regs().IsClipDisabled()), ctx.push_data.xscale, ctx.push_data.xoffset,
                    ctx.push_data.yscale, ctx.push_data.yoffset);
    }
    MarkPass(pipeline, draw_state, ctx);
    const bool pass_begins = scheduler.WillBeginRendering(draw_state);
    if (occlusion) {
        occlusion->SetPassScale(target_scale[0] * target_scale[1]); // samples at the game's size
    }
    if (PassMt::Enabled()) {
        PassMt::NoteGeneration(PassGeneration());
    }
    {
        V2Ready::DrawPhases::Phase ph{V2Ready::Active(), V2Ready::PhB_DynPass};
        scheduler.BeginRendering(draw_state);
    }
    if (pass_begins) {
        // A new render pass resolves its attachments and layouts: a memo captured in the old
        // one must not be replayed into it.
        V2SetSkip::Invalidate();
    }
    // BB_GPU_PROFILE_DRAWS=1: the pass's beginning (what its boundary recorded, its load ops) apart
    // from its draws.
    if (auto* profiler = GpuProfiler::Get(); profiler && pass_begins) {
        static const bool per_draw = bb_env_on("BB_GPU_PROFILE_DRAWS");
        if (per_draw) {
            profiler->MarkInPass(0xB361'0000ull, [] { return std::string{"(a pass begun: boundary, load ops)"}; });
        }
    }
    // Push constants after the pass begins: beginning it may record the occlusion results' compute
    // dispatch (OcclusionQueries::Suspend), and the driver keeps one set of push constants for
    // compute and graphics. Its 8 bytes over xoffset/yoffset drew single frames shifted by half the
    // screen (docs/Flicker_2026-10-18.ru.md).
    {
        V2Ready::DrawPhases::Phase ph{V2Ready::Active(), V2Ready::PhB_DynPush};
        PassLight::StatsScope light_pushes{PassLight::Stat::Pushes};
        RecordDrawBindings(*pipeline, ctx);
    }
    if (split_verify) {
        CheckDrawSplit(ctx);
    }
}


} // namespace Vulkan
