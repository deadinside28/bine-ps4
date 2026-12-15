// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: Rasterizer, the draw and dispatch entry points: pipeline selection, then recording here or on the
// draw recording thread (raster_pipe.cpp), and the per-frame bookkeeping.

#include <mutex>
#include <optional>
#include "buffers/memory_model.h"
#include "gnm_lib/bbport_gnm_admit_contracts.h"
#include "gnm_lib/bbport_gnm_consts.h"
#include "render/vk_occlusion.h"
#include "gnm_lib/bbport_gnm_ready.h"
#include "render/ready_key_shadow.h"
#include "shim/bb_env.h"
#include <set>
#include <string>
#include <filesystem>
#include "render/settled_census.h"
#include "render/pass_pool_caches_lock.h"
#include "render/pass_runner.h"
#include "render/raster_internal.h"
#include "render/ready_draw_pool.h"
#include "render/ready_pass_shadow.h"
#include "render/bindless.h"
#include "render/multi_draw.h"
#include "memory/writer_census.h"
#include "render/shader_v2.h"
#include "render/skip_census.h"
#include "render/v2_set_skip.h"
#include "render/v2_jitter_shader.h"
#include "render/v2_table.h"
#include "render/v2_vertex_pull.h"
#include "render/v2_ready_ce_ring.h"
#include "render/v2_ready_reads.h"
#include "render/v2_ready.h"
#include "render/game_vk_execute.h"
#include "render/game_vk_scale_history.h"
#include "render/game_vk_recorder.h"
#include "render/v2_direct_bindless_row.h"
#include "render/compute_dispatch_cache.h"
#include "render/game_vk_recorder_internal.h"
#include "render/worker_command_stream.h"
#include "render/game_vk_prep_arena.h"
#include "render/game_vk_dirty_cache.h"
#include "render/game_vk_pass_scale.h"
#include "render/game_vk_state.h"
#include "render/pipeline_rendering_formats.h"
#include "layer/bblayer_gpu_memory.h"
#include "render/v2_ready_census.h"
#include "render/v2_ready_cpu.h"
#include "render/v2_series.h"
#include "render/pass_mt.h"
#include "render/pass_light.h"
#include "render/pass_pool.h"
#include "render/pass_record.h"
#include "gnm_lib/bbport_game_async.h"
#include "platforms/ps4/render/inf_display_fsr1.h"
#include "upscale/upscaler_hints.h"
#include <vk_mem_alloc.h>

namespace Vulkan {

namespace {
using BoundTargetPair = std::pair<VideoCore::ImageId, VideoCore::TextureCache::ImageDesc>;

GameVkDirect::PrimaryPassSignature BuildLivePrimaryPassSignature(
    VideoCore::TextureCache& texture_cache,
    std::span<const BoundTargetPair> cb_descs,
    const BoundTargetPair& db_desc,
    const RenderState& state) noexcept {
    GameVkDirect::PrimaryPassSignature sig{};
    sig.color_count = std::min<u32>(state.num_color_attachments, u32(sig.colors.size()));
    sig.render_area = vk::Rect2D{.offset = {0, 0}, .extent = {state.width, state.height}};
    for (u32 i = 0; i < sig.color_count; ++i) {
        const auto& att = state.color_attachments[i];
        if (!att.image_view) {
            continue;
        }
        auto& dst = sig.colors[i];
        dst.image_view = att.image_view;
        dst.layout = att.image_layout;
        dst.width = state.width;
        dst.height = state.height;
        dst.layer_count = std::max<u32>(1u, state.num_layers);
        if (i < cb_descs.size() && cb_descs[i].first) {
            const auto& img = texture_cache.GetImage(cb_descs[i].first);
            const auto& vinfo = cb_descs[i].second.view_info;
            dst.image = img.GetImage();
            dst.format = vinfo.format;
            dst.num_samples =
                std::max<u32>(1u, img.backing ? img.backing->num_samples : img.info.num_samples);
            dst.base_mip_level = vinfo.range.base.level;
            dst.layer_count = std::max<u32>(1u, vinfo.range.extent.layers);
        }
    }
    const auto& ds = state.depth_stencil_attachment;
    if (ds.image_view && (ds.has_depth != 0 || ds.has_stencil != 0)) {
        sig.has_depth = true;
        sig.depth.image_view = ds.image_view;
        sig.depth.layout = ds.image_layout;
        sig.depth.width = state.width;
        sig.depth.height = state.height;
        sig.depth.layer_count = std::max<u32>(1u, state.num_layers);
        sig.depth.is_depth = ds.has_depth != 0;
        sig.depth.has_stencil = ds.has_stencil != 0;
        if (db_desc.first) {
            const auto& img = texture_cache.GetImage(db_desc.first);
            const auto& vinfo = db_desc.second.view_info;
            sig.depth.image = img.GetImage();
            sig.depth.format = vinfo.format;
            sig.depth.num_samples =
                std::max<u32>(1u, img.backing ? img.backing->num_samples : img.info.num_samples);
            sig.depth.base_mip_level = vinfo.range.base.level;
            sig.depth.layer_count = std::max<u32>(1u, vinfo.range.extent.layers);
        }
    }
    return sig;
}
} // namespace

Rasterizer::Rasterizer(const Instance& instance_, Scheduler& scheduler_, Runtime& runtime_,
                       BbCp::CommandProcessor* liverpool_)
    : instance{instance_}, scheduler{scheduler_}, runtime{runtime_}, page_watch{this},
      buffer_cache{instance, scheduler, runtime, liverpool_, texture_cache, page_watch},
      texture_cache{instance, scheduler, runtime, liverpool_, buffer_cache, page_watch},
      liverpool{liverpool_}, memory{Core::Memory::Instance()},
      pipeline_cache{instance, scheduler, liverpool, buffer_cache.GetSparsePageShift()},
      guest_markers_enabled{EmulatorSettings.IsVkGuestMarkersEnabled()},
      host_markers_enabled{EmulatorSettings.IsVkHostMarkersEnabled()},
      primary_fixup_pool{EmulatorSettings.IsNullGPU() ? vk::Device{} : instance.GetDevice(),
                         instance.GetGraphicsQueueFamilyIndex()} {
    const BbGnmConsts::Mode direct_const_mode = BbGnmConsts::GetMode();
    const bool track_small_uma =
        direct_const_mode == BbGnmConsts::Mode::Uma &&
        VideoCore::SmallReadsInPlace(instance.IsIntegrated());
    BbGnmConsts::SetSliceTracking(direct_const_mode == BbGnmConsts::Mode::On ||
                                  direct_const_mode == BbGnmConsts::Mode::Shadow ||
                                  track_small_uma);
    // BB_V2_BINDLESS: the set-1 arrays exist before the first v2 module is compiled (the
    // selection asks Bindless::Available()).
    if (Bindless::Requested() || ShaderV2::ReadyWanted()) {
        (void)Bindless::Initialize(instance);
    }
    // BB_V2_TABLE: the set-2 row buffer exists before the first v2 module is compiled.
    if (V2Table::Requested()) {
        (void)V2Table::Initialize(instance, buffer_cache, scheduler);
    }
    v2_jitter_shader = std::make_unique<V2JitterShader>(instance);
    V2Ready::Initialize(instance, scheduler, runtime, buffer_cache);
    V2ReadyCeRing::Initialize(instance, scheduler, UseDrawPipe());
    GameVkDirect::RecorderInitialize(instance, scheduler, &BbLayer::GpuMemory::Get(), &buffer_cache);
    // Before the rasterizer is bound: Liverpool enqueues buffers only once it sees it.
    draw_prep = std::make_unique<DrawPreparation>(pipeline_cache);
    // A program (or fetch shader) that does not look like one yet: the game may have copied it
    // into place with the GPU (DMA) in work recorded but not run yet (another game: all-zero
    // programs, the load hung). Called on the GPU command thread, inside a draw: the work
    // handed to the recording thread and recorded before it runs, so a
    // program the GPU copies into place (in place in guest memory) is there. No read back of
    // GPU-modified ranges here: downloading 512 KiB windows at draws overwrote what the CPU had
    // written there with older GPU data (another game: shader code zeroed, characters missing,
    // 5 FPS), and asking this very thread for one waited forever.
    pipeline_cache.SetProgramWriteSync(
        [this](VAddr address, u64 size) { SyncProgramWrites(address, size); });
    pipeline_cache.SetProgramMemorySync([this](VAddr address, u64 size) {
        // Only a GPU write still queued over the range can bring the program (the copies into
        // memory were synced just before, SyncProgramWrites). Without one the drain and the GPU
        // wait change nothing: inFAMOUS draws with two all-zero programs every frame, and each
        // retry cost the PC a full pipeline drain (22 % of stage A).
        FlushPost();
        if (!PendingWriteOverlaps(address, size)) {
            return;
        }
        DrainDrawPipe(); // a copy into place may still be a packet for the recording thread
        Finish();
    });
    scene_targets = std::make_unique<SceneTargets>(instance, scheduler, runtime, texture_cache);
    // Allocate the motion buffers before compiling any shader that accesses them.
    object_motion = std::make_unique<ObjectMotion>(instance, scheduler);
    pipeline_cache.Preload();
    camera_motion = std::make_unique<CameraMotion>(instance, scheduler, texture_cache, runtime);
    camera_motion->SetObjectMotion(object_motion.get());
    upscaler = std::make_unique<TemporalUpscaler>(instance, scheduler, texture_cache, runtime,
                                                  *camera_motion, *scene_targets);
    UpdateReadyMipBias();
    inf_taa_fsr = std::make_unique<InfTaaFsr>(instance, scheduler, texture_cache, runtime);
    scene_jitter_source = inf_taa_fsr.get();
    inf_display_fsr1 =
        std::make_unique<InfDisplayFsr1>(instance, scheduler, texture_cache, runtime);
    upscaler->display_override = [this](VAddr address, TemporalUpscaler::Display& display) {
        return InfDisplayOverride(address, display);
    };
    vbao = std::make_unique<Vbao>(instance, scheduler, texture_cache, runtime, *camera_motion);
    upscaler->on_upscaled = [this](vk::Image output, u32 width, u32 height) {
        vbao->OnUpscaled(output, width, height);
    };
    prompts = std::make_unique<ButtonPrompts>(instance, scheduler, buffer_cache);
    if (!EmulatorSettings.IsNullGPU()) {
        liverpool->BindRasterizer(this);
    }
    BbGuestMemory::Install(instance); // bbport: before the runtime maps direct memory
    memory->SetRasterizer(this);
    // Stage A's per-stage ring bindings (PostDraw): heap, not thread_local, because the static
    // TLS block is carved out of the guest thread's stack (PT_TLS).
    post_draw_rings =
        std::make_unique<std::array<boost::container::static_vector<RingBinding, MaxRingBindings>,
                                    Shader::MaxStageTypes>>();

    GpuProfiler::Init(instance, scheduler);
    ReadyDrawPool::SetCache(&pipeline_cache);
    PassRecord::SetCache(&pipeline_cache);
    ReadyKeyShadow::SetSampleCaps(instance.IsMixedAnySamplesSupported(),
                                  instance.IsMixedDepthSamplesSupported());
    ReadyPassShadow::Register();
    if (DrawPipeWanted()) {
        constant_ring = std::make_unique<ConstantRing>(instance, scheduler);
        draw_pipe = std::make_unique<DrawPipe>(&RunDrawPacket, this);
        StartPostThread();
        buffer_cache.in_place_read_context = this;
        buffer_cache.in_place_read_hook = [](void* context, VAddr address, u64 size) {
            auto& self = *static_cast<Rasterizer*>(context);
            if (DrawPipe::OnStageB()) {
                self.gpu_reads.Note(address, size, self.W().stage_b_packet);
            }
        };
        // BB_RESOLVE_WORKERS=n (stage 2, docs/pipeline_4stage.ru.md): threads that check and copy
        // the constants of draws between the GPU command thread and the recording thread. Off by
        // default (=0) so stage A keeps its direct ring memo and avoids atomic PendingReads CAS;
        // set BB_RESOLVE_WORKERS=1..4 to offload copies to resolve workers.
        static const u32 resolvers = [] {
            if (const char* env = bb_env("BB_RESOLVE_WORKERS")) {
                return u32(std::clamp(std::atoi(env), 0, 4));
            }
            return 0u;
        }();
        // Without resolve workers stage A is the only thread noting reads (PendingReads::Raise).
        pending_reads.single_writer = resolvers == 0;
        pending_resolve.single_writer = true;
        // The in-place reads are noted by the stage B hook only (it checks OnStageB), so one
        // thread writes this table too.
        gpu_reads.single_writer = true;
        if (resolvers != 0) {
            for (u32 i = 0; i < resolvers; ++i) {
                worker_rings.push_back(std::make_unique<ConstantRing>(instance, scheduler));
            }
            draw_pipe->StartResolvers(&ResolvePacket, resolvers);
            std::printf("GPU: %u constant resolve workers (BB_RESOLVE_WORKERS)\n", resolvers);
        }
    }
    // bbport: this thread joins the texture binding helper before it changes image state.
    runtime.SetImageAccessHook(&JoinBindHelper, this);
    scheduler.SetSubmitCallback([this](Vulkan::SubmitInfo& info) {
        // With pass workers this may run on the sequencer while they use the same buffer lists.
        const PassPoolCaches::Scope caches;
        runtime.FlushBarriers();
        buffer_cache.SubmitPendingArenaBinds(info);
    });
    primary_stream_hook_state.allow_direct_lookup = [](void* ctx) noexcept -> bool {
        const auto* const self = static_cast<const Rasterizer*>(ctx);
        return self == nullptr ||
               self->primary_direct_target_dir_allowed.load(std::memory_order_relaxed);
    };
    primary_stream_hook_state.allow_ctx = this;
    primary_stream_hook_state.dld = &VULKAN_HPP_DEFAULT_DISPATCHER;
    primary_stream_hook_state.has_buffer_marker2 = instance.IsBufferMarker2Supported();
    primary_stream_hook_state.defer_ambiguous_readonly_stencil = true;
    primary_stream_hook_state.rasterizer_ctx = this;
    auto primary_hooks = GameVkDirect::MakeWave5PrimaryStreamHooks(&primary_stream_hook_state);
    primary_hooks.resolve_compute_context =
        [](u64 cs_pgm_addr, const std::array<u32, 16>& cs_user_data,
           GameVkDirect::PrimaryComputeContext& out_ctx, void* user_data) noexcept -> bool {
        const auto* const cfg =
            static_cast<const GameVkDirect::PrimaryStreamWave5HookState*>(user_data);
        if (cfg == nullptr || cfg->rasterizer_ctx == nullptr ||
            !DirectCompute::DirectComputeEnabled()) {
            return false;
        }
        auto* const self = static_cast<Rasterizer*>(cfg->rasterizer_ctx);
        auto& cache = DirectCompute::ComputeDispatchCache::For(self);
        DirectCompute::ComputeDispatchCache::PublishedComputeProgram pub{};
        if (!cache.LookupPublishedProgram(cs_pgm_addr, cs_user_data, pub)) {
            return false;
        }
        out_ctx.cache = &cache;
        out_ctx.pipeline_key = pub.pipeline_key;
        out_ctx.pipeline = vk::Pipeline{std::bit_cast<VkPipeline>(pub.vk_pipeline)};
        out_ctx.layout = vk::PipelineLayout{std::bit_cast<VkPipelineLayout>(pub.vk_layout)};
        out_ctx.uses_push_descriptors = pub.uses_push_descriptors;
        out_ctx.buffer_binding_gen = self->buffer_cache.BindingGeneration();
        out_ctx.texture_registry_gen = self->texture_cache.RegistryGeneration();
        out_ctx.texture_sampler_epoch = self->texture_cache.SamplerEpoch();
        out_ctx.image_state_epoch = VideoCore::ImageStateEpoch();
        out_ctx.max_push_descriptors = pub.max_push_descriptors;
        return true;
    };
    GameVkDirect::SetPrimaryStreamHooks(primary_hooks);
    RefreshFrameFastFlags();
}

Rasterizer::~Rasterizer() {
    // Stop the pipeline's own threads before RecorderShutdown destroys every game context: their
    // stage B packets and drain may still enter a recorder hook (a raw context or a secondary
    // push), and shutdown's contract is that no hook runs after it. PostDrawThread goes first
    // (declared after draw_pipe: it must run its last records into the pipe, and the pipe drains
    // before it goes).
    post_thread.reset();
    draw_pipe.reset();
    if (pending_game_vk.active) {
        // No scheduler work during destruction: only give the arena chunks and secondaries back
        // (their owners' pools are destroyed by RecorderShutdown just below).
        for (PendingGameVkSpan& span : pending_game_vk.spans) {
            for (const GameVkDirect::SlotChunk& chunk : span.slot_chunks) {
                GameVkDirect::DiscardChunk(chunk.first_slot, chunk.count);
            }
            GameVkDirect::RecyclePrimaryStreamDirect(span.owner, span.primary_stream,
                                                     span.secondary_cmdbuf, 0);
        }
        pending_game_vk = {};
    }
    if (GameVkDirect::GetPrimaryStreamHooks().user_data == &primary_stream_hook_state) {
        GameVkDirect::SetPrimaryStreamHooks({});
    }
    GameVkDirect::RecorderShutdown();
    primary_fixup_pool.Shutdown();
    V2ReadyCeRing::Shutdown();
    pipeline_cache.StopGplBackgroundTasks();
    V2Ready::Shutdown();
}

bool Rasterizer::InfDisplayOverride(VAddr address, TemporalUpscaler::Display& display) {
    if (!inf_display_fsr1) {
        return false;
    }
    InfDisplayFsr1::Display image;
    if (!inf_display_fsr1->Override(address, image)) {
        return false;
    }
    // BB_PRESENT_DUMP_TRIGGER: this path bypasses the upscaler's own dump of a scaled frame.
    if (upscaler->PresentDumpDue()) {
        upscaler->DumpPresented(image.image, image.width, image.height, image.format);
    }
    display = {image.image, image.format, image.width, image.height};
    return true;
}


void Rasterizer::Draw(bool is_indexed, u32 index_offset, const PreparedDraw* prepared,
                      u64 guest_draw_addr, u64 submit_stamp) {
    FlushPendingGameVkSpans();
    BB_SECTION(ADraw);
    // BB_SECTIONS: per-phase TSC ticks of a Ready draw; the accumulator publishes nothing unless
    // the selected pipeline uses the Ready path (DrawPhases::publish below).
    V2Ready::DrawPhases ready_cpu{V2Ready::CpuA,
                                  V2Ready::CpuEnabled() && ShaderV2::ReadyWanted(), false};
    V2Ready::ActivePhases active_phases{ready_cpu};
    BbStats::draws.fetch_add(1, std::memory_order_relaxed);

    // bbport: with the draw pipeline this thread only selects the pipeline and hands the draw
    // to the recording thread (DrawRecord there); draws FilterDraw handles itself run here.
    const bool pipelined = UseDrawPipe();
    // BB_PASS_RECORD_SKIP: the draw that does not go through SkipDraw below (a filtered,
    // prepared or post-thread draw) ends an open skip here. Otherwise a drain waits for the
    // replay worker's 50 ms timeout, or a special draw overtakes the skipped tail. A pass pool
    // worker is not required: without BB_PASS_POOL=worker|record the marker packet is replayed
    // by the stage B sequencer in submission order (the target workerless path of
    // BB_VK_GAME_SECONDARIES=1).
    const bool skip_site = prepared == nullptr && pipelined && FilterDrawPasses() &&
                           !PostThreadTakes();
    if (PassRecord::SkipEnabled() && !skip_site) {
        PassRecord::FlushOpenSkip();
    }
    if (pipelined && !FilterDrawPasses() &&
        !BbToggle::Disabled(BbToggle::PipelinedMemoryWrites)) {
        SkipCensus::NoteDraw(SkipCensus::Site::PassPacket);
        PostDraw(nullptr, nullptr, false, 0);
        return;
    }
    if (!pipelined || !FilterDrawPasses()) {
        DrainDrawPipe(DrawPipe::ReasonDraw);
        FrameCapture::Poll();
        RefreshFrameFastFlags();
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
    }
    // BB_GAME_ASYNC: the pipeline selection below and the V# read in PostDraw both need the slot
    // the submission thread published for this packet. Hold it once around the whole draw: the
    // selection used to look it up again, and the second lookup ran 15 lines after the first for
    // the same (guest_draw_addr, submit_stamp). Prepared draws have their own flat data.
    //
    // The Ready admission epoch is sampled before the slot: a table epoch reset (a bindless view
    // release off this thread) between the CP's admission and the record must invalidate this
    // draw. Sampled after selection it could name the new epoch while the draw's T#/S# were only
    // registered in the old one, and the GPU would look them up in the reset table (verify miss).
    const u64 ready_epoch_at_draw = V2Ready::InvalidationEpoch();
    // BB_PASS_RECORD_SKIP: a certified pass of the record is replayed on a pool worker. The
    // decision comes before the pipeline selection and the admission slot: stage A neither picks
    // the pipeline nor packs a draw packet for these draws (the marker packet, sent on the first
    // draw, carries the pass's starting registers). The post thread's path keeps its own records.
    if (skip_site && PassRecord::SkipEnabled()) {
        const PassRecord::SkipDecision skip =
            PassRecord::SkipDraw(guest_draw_addr, submit_stamp, liverpool->regs,
                                 liverpool->pipe_dirty, ready_epoch_at_draw);
        if (skip.action == PassRecord::SkipAction::Marker) {
            if (GameVkDirect::ReportEnabled()) {
                GameVkDirect::NoteZeroAbInlineReason(
                    GameVkDirect::ResolveZeroAbInlineReason(guest_draw_addr, nullptr));
            }
            PostRecordedPass(skip.pass, guest_draw_addr, submit_stamp);
            return;
        }
        if (skip.action == PassRecord::SkipAction::Draw) {
            if (GameVkDirect::ReportEnabled()) {
                GameVkDirect::NoteZeroAbInlineReason(
                    GameVkDirect::ResolveZeroAbInlineReason(guest_draw_addr, nullptr));
            }
            return;
        }
    }
    std::optional<BbGameAsync::ScopedDraw> game_async_slot;
    std::optional<BbGnmReady::ScopedDraw> gnm_ready_slot;
    const u64 slots_start = ready_cpu.enabled ? V2Ready::CpuNow() : 0;
    if (prepared == nullptr) {
        game_async_slot.emplace(guest_draw_addr, submit_stamp);
    }
    if (guest_draw_addr != 0) {
        if (GameVkDirect::OnDemandAdmitEnabled()) {
            gnm_ready_slot.emplace(BbGnmReady::OnDemandTag{}, liverpool->regs, guest_draw_addr,
                                   submit_stamp, direct_dcb_lo, direct_dcb_hi, direct_ib_lo,
                                   direct_ib_hi);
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
                                   submit_stamp, direct_dcb_lo, direct_dcb_hi, direct_ib_lo,
                                   direct_ib_hi);
        }
    }
    const u64 slots_ticks = slots_start ? V2Ready::CpuNow() - slots_start : 0;
    if (ShaderV2::ReadyWanted()) {
        UpdateReadyMipBias();
    }
    const u64 pipeline_start = ready_cpu.enabled ? V2Ready::CpuNow() : 0;
    const auto retry_admission = [&] {
        static const bool retry = !bb_env_off("BB_V2_READY_RETRY_PUBLISHED");
        if (!retry || pipelined || !guest_draw_addr || !GameVkDirect::OnDemandAdmitEnabled()) {
            return false;
        }
        const auto admit = [&] {
            gnm_ready_slot.emplace(BbGnmReady::OnDemandTag{}, liverpool->regs, guest_draw_addr,
                                   submit_stamp, direct_dcb_lo, direct_dcb_hi, direct_ib_lo, direct_ib_hi);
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
    const GraphicsPipeline* pipeline =
        pipeline_cache.GetGraphicsPipeline({}, prepared, false, retry_admission);
    const u64 pipeline_ticks = pipeline_start ? V2Ready::CpuNow() - pipeline_start : 0;
    const PreparedDraw* used_prepared = pipeline_cache.UsedPrepared();
    const bool ready_draw = pipeline && pipeline->UsesReady() && pipelined;
    ready_cpu.publish = ready_draw;
    // BB_V2_READY_TRACE_UNADMITTED (diagnostic, default off). Read once per process.
    static const bool trace_unadmitted = bb_env_on("BB_V2_READY_TRACE_UNADMITTED");
    if (trace_unadmitted && pipeline != nullptr && !pipeline->UsesReady() &&
        pipeline->ReadyRefusal() == ShaderV2::ReadyRefusal::GateGnm) {
        // The selection ran inside the draw's ScopedDraw on this (stage A) thread: the admission
        // refusal is thread-local here, while RecordBindings (the census' other call site) runs on
        // the post thread and cannot see it.
        V2ReadyCensus::NoteGateGnmSlotRefusal(*pipeline, BbGnmReady::LastSlotRefusal());
    }
    if (ready_draw) {
        ready_cpu.Note(V2Ready::PhA_Slots, slots_ticks);
        ready_cpu.Note(V2Ready::PhA_Pipeline, pipeline_ticks);
        // BB_V2_READY_TRACE_UNADMITTED (diagnostic, default off): a Ready pipeline whose stages
        // read admitted images/samplers was selected for a draw the CP did not admit. That is the
        // gate hole the cached-pipeline paths can leave open.
        if (trace_unadmitted) {
            bool needs_admission = false;
            for (const auto* stage : pipeline->GetStages()) {
                if (stage != nullptr &&
                    pipeline->StageHasReadyResources(u32(stage->sw_stage))) {
                    needs_admission = true;
                    break;
                }
            }
            if (needs_admission && !BbGnmReady::HasAdmittedDraw()) {
                static std::atomic<u32> lines{0};
                if (lines.fetch_add(1, std::memory_order_relaxed) < 200) {
                    std::printf("V2 trace unadmitted-ready:");
                    for (const auto* stage : pipeline->GetStages()) {
                        if (stage == nullptr) {
                            continue;
                        }
                        std::printf(" stage=%u pgm=%016llx state=%016llx res=%u",
                                    u32(stage->sw_stage),
                                    static_cast<unsigned long long>(stage->pgm_hash),
                                    static_cast<unsigned long long>(
                                        pipeline->ReadyStageState(u32(stage->sw_stage))),
                                    u32(pipeline->StageHasReadyResources(u32(stage->sw_stage))));
                    }
                    std::printf("\n");
                }
            }
        }
    }
    if (prepared) {
        const u32 state = prepared->state.load(std::memory_order_acquire);
        draw_prep->Count(used_prepared != nullptr,
                         state == PreparedDraw::Pending       ? DrawPreparation::NotReady
                         : state == PreparedDraw::Unavailable ? DrawPreparation::Unavailable
                         : prepared->reg_checksum != liverpool->gfx_reg_checksum
                             ? DrawPreparation::OtherRegisters
                             : DrawPreparation::OtherPrograms);
    }
    if (!pipeline) {
        if (GameVkDirect::ReportEnabled()) {
            GameVkDirect::NoteZeroAbInlineReason(
                GameVkDirect::ResolveZeroAbInlineReason(guest_draw_addr, nullptr));
        }
        SkipCensus::NoteDraw(SkipCensus::Site::NoPipeline, SkipCensus::TakeReason());
        return;
    }
    // PostDrawOn omits Stage-A ring/SRT-root/flat_ud snapshots and per-range read tracking for
    // Ready pipelines, so a late Stage-B fallback (or deferred Stage-B flat-row build after
    // world-entry mirror compaction / CE reuse) reads live overwritten guest SRT pages. Switch
    // pipelined draws on Stage A to their non-Ready twin unless BB_DRAW_PIPE_READY=1 is requested.
    static const bool draw_pipe_ready = bb_env_on("BB_DRAW_PIPE_READY") != 0;
    if (pipelined && pipeline->UsesReady() &&
        (!draw_pipe_ready ||
         (FilterDrawPasses() && pipeline->UsesReadyImages() && scene_targets != nullptr &&
          scene_targets->Reduced()))) {
        if (const GraphicsPipeline* const fb = pipeline->NonReadyFallback()) {
            V2Ready::NoteRecordFallback();
            ready_cpu.publish = false;
            pipeline = fb;
            used_prepared = nullptr;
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
    const u64 ready_inv_epoch = pipeline->UsesReady() ? ready_epoch_at_draw : 0;
    const u64 ready_req_seq =
        (pipeline->UsesReady() && gnm_ready_slot && gnm_ready_slot->active)
            ? BbGnmReady::CurrentRequiredSeq()
            : 0;
    // BB_V2_READY_INDEX_ON_WORKERS: the admission worker already resolved this draw; take its
    // index block with the draw it belongs to (the slot is held here) instead of looking it up by
    // address later. A block whose stamps moved by the time stage B records it is dropped there.
    Vulkan::V2Ready::IndexBlock v2_ready_index{};
    if (pipeline->UsesReady() && Vulkan::V2Ready::IndexOnWorkersWanted() && gnm_ready_slot &&
        gnm_ready_slot->active) {
        BineReadyIndexBlock abi_index{};
        if (BbGnmReady::CurrentIndexBlock(abi_index)) {
            std::memcpy(v2_ready_index.image.data(), abi_index.image, sizeof(v2_ready_index.image));
            std::memcpy(v2_ready_index.sampler.data(), abi_index.sampler,
                        sizeof(v2_ready_index.sampler));
            v2_ready_index.epoch = abi_index.epoch;
            v2_ready_index.generation = abi_index.generation;
            v2_ready_index.valid = (abi_index.valid != 0);
            v2_ready_index.gate_built = (abi_index.gate_built != 0);
        }
    }
    const Vulkan::V2Ready::IndexBlock* v2_ready_index_ptr =
        v2_ready_index.valid ? &v2_ready_index : nullptr;
    SkipCensus::NoteDraw(SkipCensus::Site::Recorded);
    if (pipeline->V2Stages() != 0) {
        BbStats::v2_draws.fetch_add(1, std::memory_order_relaxed);
    }
    if (pipelined && FilterDrawPasses()) {
        if (GameVkDirect::ReportEnabled()) {
            GameVkDirect::NoteZeroAbInlineReason(
                GameVkDirect::ResolveZeroAbInlineReason(guest_draw_addr, pipeline));
        }
        if (PostThreadTakes()) {
            EnqueuePostDraw(pipeline, used_prepared, is_indexed, index_offset, ready_inv_epoch,
                            ready_req_seq, guest_draw_addr, submit_stamp, v2_ready_index_ptr);
            return;
        }
        PostDraw(pipeline, used_prepared, is_indexed, index_offset, nullptr, nullptr,
                 ready_inv_epoch, ready_req_seq, guest_draw_addr, submit_stamp,
                 v2_ready_index_ptr);
        return;
    }
    if (GameVkDirect::ReportEnabled()) {
        GameVkDirect::NoteZeroAbInlineReason(
            GameVkDirect::ResolveZeroAbInlineReason(guest_draw_addr, pipeline));
    }
    {
        const GameVkDirect::DirectProfScope bine_prof{GameVkDirect::DirectProf::InlineDraw};
        DrawRecord(pipeline, used_prepared, is_indexed, index_offset, ready_inv_epoch,
                   ready_req_seq, v2_ready_index_ptr);
    }
}



bool Rasterizer::CanBatchOcclusionEvent() const noexcept {
    if (!pending_game_vk.active) {
        return false;
    }
    if (UseDrawPipe() && !BbToggle::Disabled(BbToggle::PipelinedMemoryWrites)) {
        return false;
    }
    return pending_game_vk.occlusion_events.size() < 64;
}

namespace {
[[nodiscard]] inline bool GpuCommSpanFastOn() noexcept {
    static const bool on = !bb_env_off("BB_GPUCOMM_SPAN_FAST");
    return on;
}
} // namespace

bool Rasterizer::IsOnGpuCommThread() const noexcept {
    if (liverpool == nullptr) {
        return true;
    }
    if (!GpuCommSpanFastOn()) {
        return std::this_thread::get_id() == liverpool->GetGpuCommandProcessorThread();
    }
    struct TlsCommCheck {
        const BbCp::CommandProcessor* cp = nullptr;
        std::thread::id cp_tid{};
        bool valid = false;
    };
    static thread_local TlsCommCheck tls_chk{};
    const auto expected_tid = liverpool->GetGpuCommandProcessorThread();
    if (tls_chk.valid && tls_chk.cp == liverpool && tls_chk.cp_tid == expected_tid) {
        static thread_local const std::thread::id self_tid = std::this_thread::get_id();
        return self_tid == expected_tid;
    }
    tls_chk.cp = liverpool;
    tls_chk.cp_tid = expected_tid;
    tls_chk.valid = true;
    return std::this_thread::get_id() == expected_tid;
}

bool Rasterizer::EnqueuePendingGameVkOcclusion(VAddr address, u32 pairs) {
    if (!CanBatchOcclusionEvent() || pairs == 0) {
        return false;
    }
    if (!IsOnGpuCommThread()) {
        return false;
    }
    pending_game_vk.occlusion_events.push_back(
        {u32(pending_game_vk.spans.size()), address, pairs});
    return true;
}

void Rasterizer::FlushPendingGameVkSpans(bool retire_at_submission) {
    if (!pending_game_vk.active) {
        return;
    }
    // Only the command processor thread records and recycles here: a game thread's wait/CRC hook
    // must not record into stage A's stream or recycle a secondary the run still owns.
    if (!IsOnGpuCommThread()) {
        return;
    }
    const GameVkDirect::DirectProfScope bine_prof{GameVkDirect::DirectProf::FlushBatch};
    // Take the run apart before anything below can re-enter this function (BeginRendering and
    // the scheduler's callbacks run inside it).
    PendingGameVkBatch batch = std::move(pending_game_vk);
    if (GameVkDirect::ExecOptEnabled()) {
        pending_game_vk = std::move(spare_game_vk_batch);
    } else {
        pending_game_vk = {};
    }
    pending_game_vk.active = false;
    if (Scheduler::AvoidDirectSyncEnabled() && scheduler.InDirectSegment()) {
        scheduler.KickRecording();
    }

    boost::container::small_vector<GameVkDirect::SlotChunk, 16> all_chunks;
    boost::container::small_vector<vk::CommandBuffer, 16> secondaries;
    all_chunks.reserve(batch.total_chunks);
    secondaries.reserve(batch.spans.size());
    for (PendingGameVkSpan& span : batch.spans) {
        all_chunks.insert(all_chunks.end(), span.slot_chunks.begin(), span.slot_chunks.end());
        secondaries.push_back(span.secondary_cmdbuf);
    }
    // BB_V2_READY_WRITE_WAIT: the batch's draws run in the submission this tick carries, so a
    // CPU fallback of an ordered command write (DMA fill/copy, WRITE_DATA, GPU clock copy) must
    // find their reads in the table before it stores. Stage B logs each draw as it records it; a
    // D1 span was recorded on a game thread, so its draws are logged here with the flush's tick.
    // The call sits immediately before the recording that puts the secondaries into the tick:
    // the tick must be the one that will carry them, and on the default D1 path (no draw pipe)
    // the GPU command thread is the only producer, so nothing can flush between the two.
    const auto log_ready_reads = [&batch, this] {
        if (!V2ReadyReads::RangesWanted()) {
            return;
        }
        const GameVkDirect::DirectProfScope bine_prof_nd{GameVkDirect::DirectProf::FlushNoteDraw};
        const u64 tick = scheduler.CurrentTick();
        V2ReadyCeRing::TouchActiveSegments(tick);
        const bool batch_notes = V2ReadyReads::NoteBatchEnabled();
        const bool bounded_dedup = V2ReadyReads::SpanDedupBoundedEnabled();
        if (bounded_dedup && V2Ready::Available()) {
            V2DirectBindless::SyncObservedEpochs(V2Ready::PublishedEpoch(),
                                                 V2Ready::InvalidationEpoch(),
                                                 V2DirectBindless::CurrentBindlessGen());
        }
        for (const PendingGameVkSpan& span : batch.spans) {
            if (span.span_dedup_reads.active) {
                V2ReadyReads::NoteSpanDedupedChunks(span.span_dedup_reads, tick, !bounded_dedup);
            } else if (!span.ready_reads.empty() && batch_notes) {
                V2ReadyReads::NoteDrawsBatch(span.ready_reads, tick, true);
            } else if (!span.ready_reads.empty()) {
                for (const GameVkDirect::ReadyDrawReads& read : span.ready_reads) {
                    if (read.pipeline != nullptr) {
                        V2ReadyReads::NoteDraw(*read.pipeline, read.vs_ud, read.ps_ud, tick, true,
                                               read.ce_redirected_mask);
                    }
                }
            }
        }
    };
    u32 dispatch_count = 0;
    // BB_V2_JITTER_SHADER: the jitter buffer is per pass, not per draw. A run opened here must
    // hold the value its draws were recorded with; a run may append to a pass that is already
    // open only when that pass holds the same value (the secondary cannot write it itself).
    const bool jitter_on =
        v2_jitter_shader != nullptr && V2JitterShader::Enabled() &&
        V2JitterShader::BufferAddress() != 0;
    const bool jitter_open_matches =
        !jitter_on || (jitter_pass_valid && jitter_pass_ndc == batch.jitter_ndc);
    // D1 registers the draws' T#/S# on the game threads after the batch was enqueued; the flush
    // is where the batch's registration sequence must be published before the prep rows read the
    // tables. Protect the batch's targets while PreparePass runs PublishReadyResources: the
    // ScopeCleanup of the opening span cleared is_target, so without this guard re-queued targets
    // would transit to sampled layouts right before the pass's own secondaries use them.
    const auto prepare_ready_tables = [&batch, this] {
        const bool written_targets =
            V2Ready::BarrierFixEnabled() && V2Ready::HasWrittenTargets();
        if (!V2Ready::Available() ||
            !(V2Ready::HasPendingWork() || written_targets || V2Ready::NeedsEpochSync() ||
              !V2Ready::IsPublishedSeqCovered(batch.max_ready_req_seq))) {
            if (V2Ready::BarrierFixEnabled() && runtime.HasPendingWriteBarriers()) {
                if (scheduler.IsRendering()) {
                    scheduler.EndRendering();
                }
                runtime.FlushBarriers();
            }
            return;
        }
        boost::container::small_vector<std::pair<VideoCore::ImageId, u32>, 10> saved_targets;
        saved_targets.reserve(batch.target_images.size());
        for (const VideoCore::ImageId id : batch.target_images) {
            if (!id) {
                continue;
            }
            auto& binding_state = texture_cache.GetImage(id).BindingState();
            saved_targets.emplace_back(id, u32{binding_state.is_target});
            binding_state.is_target = 1u;
        }
        (void)V2Ready::PreparePass(*this, GameVkDirect::PreDispatchEnabled());
        for (auto it = saved_targets.rbegin(); it != saved_targets.rend(); ++it) {
            texture_cache.GetImage(it->first).BindingState().is_target = it->second;
        }
    };
    // The batch's draws read Set 2: if their sequence is still unpublished after the prepare
    // (a table allocation failure), the rows read NoIndex. The guest packets are already skipped,
    // so the flush cannot fall back per draw; count it instead of misrendering silently.
    const auto note_ready_coverage = [&batch] {
        if (V2Ready::Available() && !V2Ready::IsPublishedSeqCovered(batch.max_ready_req_seq)) {
            GameVkDirect::NoteFlushReadyUncovered();
        }
    };
    const auto emit_mirror_barriers = [&batch, this] {
        if (!batch.has_mirror_ib && !batch.has_mirror_vb && !batch.has_indirect_barrier) {
            return;
        }
        vk::PipelineStageFlags2 dst_stage{};
        vk::AccessFlags2 dst_access{};
        if (batch.has_mirror_ib) {
            dst_stage |= vk::PipelineStageFlagBits2::eIndexInput;
            dst_access |= vk::AccessFlagBits2::eIndexRead;
        }
        if (batch.has_mirror_vb) {
            dst_stage |= vk::PipelineStageFlagBits2::eVertexAttributeInput;
            dst_access |= vk::AccessFlagBits2::eVertexAttributeRead;
        }
        if (batch.has_indirect_barrier) {
            dst_stage |= vk::PipelineStageFlagBits2::eDrawIndirect;
            dst_access |= vk::AccessFlagBits2::eIndirectCommandRead;
        }
        scheduler.Record([dst_stage, dst_access](vk::CommandBuffer cmd) {
            const vk::MemoryBarrier2 barrier{
                .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader |
                                vk::PipelineStageFlagBits2::eTransfer |
                                vk::PipelineStageFlagBits2::eAllGraphics,
                .srcAccessMask = vk::AccessFlagBits2::eShaderWrite |
                                 vk::AccessFlagBits2::eTransferWrite,
                .dstStageMask = dst_stage,
                .dstAccessMask = dst_access,
            };
            cmd.pipelineBarrier2({.memoryBarrierCount = 1, .pMemoryBarriers = &barrier});
        });
    };
    const u32 occ_pairs = liverpool != nullptr ? liverpool->NumCounterPairs() : 8u;
    const vk::QueryPool span_occ_pool =
        batch.has_inline_occlusion ? GameVkDirect::SpanOcclusionQueryPool() : vk::QueryPool{};
    const auto prepare_inline_occlusion_before_pass = [&] {
        if (!batch.has_inline_occlusion) {
            return;
        }
        if (scheduler.IsRendering()) {
            scheduler.EndRendering();
        }
        if (!occlusion && OcclusionTranslated()) {
            occlusion = std::make_unique<OcclusionQueries>(instance, scheduler, buffer_cache);
        }
        if (occlusion) {
            occlusion->SetPassScale(batch.target_scale[0] * batch.target_scale[1]);
            occlusion->SuspendForInlineSpan();
        }
        if (span_occ_pool) {
            struct ResetRun {
                u32 first = 0;
                u32 count = 0;
            };
            std::vector<ResetRun> runs;
            for (const PendingGameVkSpan& sp : batch.spans) {
                for (const u32 q : sp.occlusion_query_slots) {
                    if (!runs.empty() && runs.back().first + runs.back().count == q) {
                        ++runs.back().count;
                    } else {
                        runs.push_back(ResetRun{q, 1u});
                    }
                }
            }
            if (!runs.empty()) {
                scheduler.Record(
                    [span_occ_pool, runs = std::move(runs)](vk::CommandBuffer cmdbuf) {
                        for (const ResetRun& r : runs) {
                            cmdbuf.resetQueryPool(span_occ_pool, r.first, r.count);
                        }
                    });
            }
        }
    };
    const auto ingest_span_range_occlusion = [&](u32 begin_idx, u32 end_idx) {
        if (!batch.has_inline_occlusion) {
            return;
        }
        if (scheduler.IsRendering()) {
            scheduler.EndRendering();
        }
        for (u32 idx = begin_idx; idx < end_idx && idx < batch.spans.size(); ++idx) {
            const PendingGameVkSpan& sp = batch.spans[idx];
            if (sp.occlusion_events.empty() && sp.occlusion_query_slots.empty()) {
                continue;
            }
            for (const auto& ev : sp.occlusion_events) {
                BbGnmAdmitContracts::NoteGpuCommandWrite(ev.address, u64(occ_pairs) * 16);
            }
            if (occlusion && OcclusionTranslated()) {
                occlusion->IngestSpanOcclusion(span_occ_pool, sp.occlusion_query_slots,
                                               sp.occlusion_events, occ_pairs);
            }
        }
    };
    const bool batch_is_primary =
        GameVkDirect::PrimaryWorkerStreamsEnabled() && !batch.spans.empty() &&
        batch.spans[0].primary_stream != nullptr;
    bool retired_on_primary_submit = false;
    const auto execute_primary_batch = [&](bool initial_resume) {
        prepare_inline_occlusion_before_pass();
        if (scheduler.IsRendering()) {
            scheduler.EndRendering();
        }
        if (batch.has_clear && !initial_resume) {
            scheduler.BeginRendering(batch.state);
            scheduler.EndRendering();
        }
        const auto is_fixup_tick_free = [this](u64 tick) { return scheduler.IsFree(tick); };
        const auto flush_primary_slice = [&](u32 begin_idx, u32 end_idx) {
            if (begin_idx >= end_idx) {
                return;
            }
            boost::container::small_vector<GameVkDirect::WorkerCommandStream*, 16> streams;
            streams.reserve(end_idx - begin_idx);
            u32 slice_computes = 0;
            for (u32 idx = begin_idx; idx < end_idx; ++idx) {
                auto* const ws = batch.spans[idx].primary_stream;
                if (ws != nullptr) {
                    streams.push_back(ws);
                    slice_computes += ws->compute_count;
                }
            }
            GameVkDirect::PrimaryFixupBatchToken fixup_token{};
            const GameVkDirect::PrimarySubmitPlan plan =
                GameVkDirect::StitchPrimaryStreamsWithFixupPool(
                    std::span<const GameVkDirect::WorkerCommandStream* const>{streams.data(),
                                                                              streams.size()},
                    primary_fixup_pool, is_fixup_tick_free, &fixup_token);
            GameVkDirect::NotePrimaryStreamsSubmitted(
                u32(streams.size()), plan.merged_boundaries, plan.fixup_cbs_elided,
                plan.fixup_cbs_used, slice_computes);
            if (!plan.submit_order.empty()) {
                runtime.FlushBarriers();
                scheduler.SubmitExternalPrimaryCommandBuffers(plan.submit_order);
                if (!fixup_token.Empty()) {
                    scheduler.DeferToSubmission(std::move(fixup_token));
                }
                for (u32 idx = begin_idx; idx < end_idx; ++idx) {
                    PendingGameVkSpan& sp = batch.spans[idx];
                    GameVkDirect::DeferPrimarySpanRetire(scheduler, sp.owner, sp.primary_stream,
                                                         sp.secondary_cmdbuf, sp.slot_chunks, true,
                                                         sp.occlusion_query_slots);
                }
                scheduler.ResumeRendering(batch.state);
            } else {
                fixup_token.CompleteWithTick(0);
            }
            ingest_span_range_occlusion(begin_idx, end_idx);
        };
        if (batch.occlusion_events.empty()) {
            flush_primary_slice(0, u32(batch.spans.size()));
        } else {
            u32 cursor = 0;
            for (const auto& ev : batch.occlusion_events) {
                flush_primary_slice(cursor, ev.after_span_idx);
                cursor = ev.after_span_idx;
                OcclusionEvent(ev.address, ev.pairs);
            }
            flush_primary_slice(cursor, u32(batch.spans.size()));
        }
        retired_on_primary_submit = true;
    };
    const auto execute_interleaved = [&](bool pre_dispatch_mode, bool initial_resume) {
        if (batch_is_primary) {
            execute_primary_batch(initial_resume);
            return;
        }
        const GameVkDirect::DirectProfScope bine_prof_es{GameVkDirect::DirectProf::FlushExecSec};
        prepare_inline_occlusion_before_pass();
        const bool keep_open = pre_dispatch_mode && !batch.has_inline_occlusion;
        const bool batch_exec_cmds = GameVkDirect::BatchExecuteCommandsEnabled();
        const auto dispatch_slice = [&](std::span<const vk::CommandBuffer> slice,
                                        bool& io_resume) {
            if (slice.empty()) {
                return;
            }
            if (batch_exec_cmds || slice.size() == 1) {
                if (!keep_open) {
                    scheduler.ExecutePreRecordedSecondaries(batch.state, slice, io_resume);
                } else {
                    scheduler.ExecutePreRecordedSecondariesKeepOpen(batch.state, slice, io_resume);
                }
                io_resume = true;
                return;
            }
            for (const vk::CommandBuffer cb : slice) {
                const std::span<const vk::CommandBuffer> one(&cb, 1);
                if (!keep_open) {
                    scheduler.ExecutePreRecordedSecondaries(batch.state, one, io_resume);
                } else {
                    scheduler.ExecutePreRecordedSecondariesKeepOpen(batch.state, one, io_resume);
                }
                io_resume = true;
            }
        };
        if (batch.occlusion_events.empty()) {
            bool resume_flag = initial_resume;
            dispatch_slice(secondaries, resume_flag);
            ingest_span_range_occlusion(0, u32(batch.spans.size()));
            return;
        }
        bool resume_if_open = initial_resume;
        u32 cursor = 0;
        const auto exec_slice = [&](u32 begin_idx, u32 end_idx) {
            if (begin_idx >= end_idx) {
                return;
            }
            if (batch.has_inline_occlusion && occlusion) {
                if (scheduler.IsRendering()) {
                    scheduler.EndRendering();
                }
                occlusion->SuspendForInlineSpan();
            }
            const std::span<const vk::CommandBuffer> slice(secondaries.data() + begin_idx,
                                                           end_idx - begin_idx);
            dispatch_slice(slice, resume_if_open);
            ingest_span_range_occlusion(begin_idx, end_idx);
        };
        for (const auto& ev : batch.occlusion_events) {
            exec_slice(cursor, ev.after_span_idx);
            cursor = ev.after_span_idx;
            // pending_game_vk is already cleared above, so OcclusionEvent will not recurse.
            OcclusionEvent(ev.address, ev.pairs);
        }
        exec_slice(cursor, u32(secondaries.size()));
    };
    if (GameVkDirect::PreDispatchEnabled()) {
        const u64 live_inv_epoch =
            V2Ready::Available() ? V2Ready::InvalidationEpoch() : batch.invalidation_epoch;
        const bool ready_clean =
            !V2Ready::Available() ||
            (!V2Ready::HasPendingWork() && !V2Ready::NeedsEpochSync() &&
             !V2Ready::HasWrittenTargets() &&
             V2Ready::IsPublishedSeqCovered(batch.max_ready_req_seq));
        static const bool per_slot_vram_sync = !bb_env_off("BB_DGPU_DIRECT_ROW_VRAM_SYNC_FIX");
        const bool pending_db_host =
            (V2DirectBindless::FastEnabled() &&
             (V2DirectBindless::HasPendingHostRowWrites() ||
              (per_slot_vram_sync && GameVkDirect::DgpuHostPrepVramRowsActive() &&
               V2DirectBindless::HasAnyDirectVramDirty(all_chunks)))) ||
            !GameVkDirect::AreChunksPreDispatched(all_chunks, batch.table_epoch, live_inv_epoch,
                                                  batch.set2);
        if (!batch_is_primary && batch.in_open_pass && !pending_db_host &&
            batch.invalidation_epoch == live_inv_epoch && ready_clean &&
            jitter_open_matches && scheduler.CanAppendPreRecordedSecondaries(batch.state)) {
            // The prep rows were dispatched before the pass opened and no table work or
            // invalidation landed since: just append the secondaries.
            if (jitter_on) {
                // The open pass holds this value; keep the environment's copy in sync so a later
                // inline draw of the pass publishes what the buffer really holds.
                b_pass_jitter_ndc = batch.jitter_ndc;
            }
            log_ready_reads();
            execute_interleaved(true, true);
        } else {
            if (scheduler.IsRendering()) {
                scheduler.EndRendering();
            }
            if (jitter_on) {
                if (!jitter_pass_valid || jitter_pass_ndc != batch.jitter_ndc) {
                    // force_write: the cache is per instance but the recording thread that last
                    // wrote the buffer may be another one; the value changed, so write it.
                    v2_jitter_shader->UpdatePassJitter(scheduler, batch.jitter_ndc, true);
                }
                jitter_pass_ndc = batch.jitter_ndc;
                jitter_pass_valid = true;
                b_pass_jitter_ndc = batch.jitter_ndc;
            }
            prepare_ready_tables();
            note_ready_coverage();
            const u64 dispatch_inv_epoch =
                V2Ready::Available() ? V2Ready::InvalidationEpoch() : live_inv_epoch;
            std::vector<GameVkDirect::SlotChunk> local_compute_chunks{};
            auto& compute_chunks =
                GpuCommSpanFastOn() ? scratch_compute_chunks_ : local_compute_chunks;
            compute_chunks.clear();
            // Readiness and retirement metadata belong to individual prep arena chunks.
            // PreDispatchReadyChunks merges the remaining work after checking each chunk.
            V2DirectBindless::FilterAndCoalesceComputeChunks(all_chunks, compute_chunks, nullptr,
                                                            false);
            GameVkDirect::PreDispatchResult pre{};
            if (!compute_chunks.empty()) {
                pre = GameVkDirect::PreDispatchReadyChunks(
                    scheduler, batch.set2, batch.table_epoch, dispatch_inv_epoch, compute_chunks);
                GameVkDirect::NotePreDispatch(pre.waves, pre.chunks, pre.dispatches);
            }
            GameVkDirect::SyncHostPreppedRows(scheduler, all_chunks);
            dispatch_count = pre.dispatches;
            // BB_GPU_PROFILE_SPLIT: the border before the secondaries' pass is charged here (a
            // Mark ends the open pass), with a label naming what runs next.
            if (auto* profiler = GpuProfiler::Get()) {
                profiler->Mark(0x6A4E'0000ull ^ batch.formats_hash, [&batch] {
                    return fmt::format("game vk secondaries {}x{} x {} ({} chunks), {} colours",
                                       batch.state.width, batch.state.height,
                                       batch.spans.size(), batch.total_chunks,
                                       batch.state.num_color_attachments);
                });
            }
            log_ready_reads();
            if (V2DirectBindless::FastEnabled()) {
                V2DirectBindless::FlushBatchHostWriteBarrier(&scheduler, scheduler.CurrentTick());
            }
            emit_mirror_barriers();
            execute_interleaved(true, batch.was_rendering_same_pass);
        }
    } else {
        // Adjacent 16-slot chunks become one contiguous run: one dispatch per run instead of one
        // per chunk. The tracker below still sees the original chunks, so slots are retired per
        // chunk. Pre-dispatch off still needs the pass's jitter in the buffer: no dispatch may
        // sit inside a render pass, so end it and write the value first.
        if (scheduler.IsRendering()) {
            scheduler.EndRendering();
        }
        if (jitter_on) {
            if (!jitter_pass_valid || jitter_pass_ndc != batch.jitter_ndc) {
                v2_jitter_shader->UpdatePassJitter(scheduler, batch.jitter_ndc, true);
            }
            jitter_pass_ndc = batch.jitter_ndc;
            jitter_pass_valid = true;
            b_pass_jitter_ndc = batch.jitter_ndc;
        }
        // Pre-dispatch off: the same table publication contract applies to the batch's draws.
        prepare_ready_tables();
        note_ready_coverage();
        std::vector<GameVkDirect::SlotChunk> coalesced_chunks;
        V2DirectBindless::FilterAndCoalesceComputeChunks(all_chunks, coalesced_chunks);
        dispatch_count = u32(coalesced_chunks.size());
        if (!coalesced_chunks.empty()) {
            // The compute prep reads guest tables the game may have republished since the rows were
            // recorded: patch the sealed inputs with the live epoch/masks and bind the live Set 2.
            GameVkDirect::RefreshInputEnv(coalesced_chunks);
            const vk::DescriptorSet ready_set =
                V2Ready::Available() && V2Ready::Set() ? V2Ready::Set() : batch.set2;
            const bool need_transfer = GameVkDirect::ConsumePrepTransferDirty();
            scheduler.Record([chunks = std::move(coalesced_chunks),
                              ready_set, need_transfer](vk::CommandBuffer cmdbuf) {
                GameVkDirect::DispatchChunks(cmdbuf, ready_set, chunks, 0, need_transfer);
            });
        }
        GameVkDirect::SyncHostPreppedRows(scheduler, all_chunks);
        log_ready_reads();
        if (V2DirectBindless::FastEnabled()) {
            V2DirectBindless::FlushBatchHostWriteBarrier(&scheduler, scheduler.CurrentTick());
        }
        emit_mirror_barriers();
        execute_interleaved(false, batch.was_rendering_same_pass);
    }
    if (V2ReadyCeRing::Enabled() && GameVkDirect::SubmitTickEnabled()) {
        scheduler.DeferToSubmission([](u64 submit_tick) noexcept {
            V2ReadyCeRing::TouchActiveSegments(submit_tick);
        });
    }
    if (!retired_on_primary_submit) {
        for (PendingGameVkSpan& span : batch.spans) {
            GameVkDirect::DeferSpanRetire(scheduler, span.owner, span.secondary_cmdbuf,
                                          span.slot_chunks, retire_at_submission,
                                          span.occlusion_query_slots);
        }
    }
    if (Scheduler::CopyShaderPreludeEnabled() && scheduler.IsRendering()) {
        const u64 cur_serial = scheduler.RenderPassSerial();
        if (prelude_d1_pass_serial != cur_serial) {
            prelude_d1_pass_serial = cur_serial;
            prelude_d1_reads.clear();
        }
        for (const PendingGameVkSpan& sp : batch.spans) {
            prelude_d1_reads.insert(prelude_d1_reads.end(), sp.exact_read_ranges.begin(),
                                    sp.exact_read_ranges.end());
        }
    }
    GameVkDirect::NoteBatchFlushed(u32(batch.spans.size()), batch.total_chunks, dispatch_count);
    if (Scheduler::AvoidDirectSyncEnabled()) {
        scheduler.KickRecording();
    }
    GameVkDirect::RetireCompleted(scheduler);
    if (GameVkDirect::ExecOptEnabled()) {
        batch.spans.clear();
        batch.target_images.clear();
        batch.occlusion_events.clear();
        batch.verified_pass_reg_gen = ~0ull;
        batch.active = false;
        spare_game_vk_batch = std::move(batch);
    }
}

// BB_GAME_VK_DIRECT_WRITE_BARRIERS (default on): a span joins an open pass unless a write or an image
// transition is pending; =0 restores the old check that also counted read-only stages.
static bool SpanPendingBarriers(Runtime& runtime) {
    static const bool write_only = !bb_env_off("BB_GAME_VK_DIRECT_WRITE_BARRIERS");
    return write_only ? runtime.HasPendingWriteBarriers() : runtime.HasPendingBarriers();
}

static bool D1GbufferProxiesEnabled() noexcept {
    static const bool on = !bb_env_off("BB_D1_GBUFFER_PROXIES");
    return on;
}

static bool SelectiveReadyProxyEnabled() noexcept {
    static const bool on = !bb_env_off("BB_READY_SELECTIVE_PROXY");
    return on;
}

static bool ReadyProxyViewsEnabled(bool integrated) noexcept {
    static const bool on = VideoCore::DeviceClassEnvOn("BB_READY_PROXY_VIEWS", integrated);
    return on;
}

bool Rasterizer::ScenePassUsesProxies(const GraphicsPipeline& pipeline) const noexcept {
    // Include the G-buffer opener before BeginRenderingFull sets scene_started; exclude the
    // post-upscale UI phase (scene_started stays true until display_pass, while RunScaled has
    // already finished reading reduced proxies once FastUpscalerInUiPhase() becomes true).
    const bool is_gbuffer = std::popcount(pipeline.GetGraphicsKey().mrt_mask & 0x7fu) >= 5;
    const bool in_proxy_scene =
        upscaler != nullptr && upscaler->RasterScaling() && !FastUpscalerInUiPhase() &&
        (scene_started || is_gbuffer);
    if (!in_proxy_scene) {
        return false;
    }
    if (!D1GbufferProxiesEnabled()) {
        return true;
    }
    if (ReadyProxyViewsEnabled(instance.IsIntegrated()) && !pipeline.UsesNativeImageOps()) {
        return false;
    }
    // >=5-MRT G-buffer writers write to reduced proxy attachments bound by BeginRendering and
    // sample static material textures (excluded from SceneTargets::Eligible); draws without
    // Ready Set-2 images read no sampled views at all. Only <5-MRT post-G-buffer scene passes
    // that sample images must stay inline for SceneTargets::SampleProxy (91d5bfd / bf7d26e).
    return pipeline.UsesReadyImages() && !is_gbuffer;
}

bool Rasterizer::PrepareNativeReadyImages(const GraphicsPipeline& pipeline) {
    if (!pipeline.UsesReadyImages() || scene_targets == nullptr || !scene_targets->Reduced()) {
        return true;
    }
    if (!InOrder() || ScenePassUsesProxies(pipeline)) {
        return false;
    }
    const bool is_gbuffer = std::popcount(pipeline.GetGraphicsKey().mrt_mask & 0x7fu) >= 5;
    const bool in_proxy_scene =
        upscaler != nullptr && upscaler->RasterScaling() && !FastUpscalerInUiPhase() &&
        (scene_started || is_gbuffer);
    if (!in_proxy_scene && scene_targets->HasPendingNativeResolve()) {
        if (scheduler.InSecondary()) {
            return false;
        }
        FlushPendingGameVkSpans();
        scene_targets->ResolveAll();
    }
    return true;
}

bool Rasterizer::ExecuteGameVkSpan(GameVkDirect::RecordedSpan& span) {
    const GameVkDirect::DirectProfScope bine_prof{GameVkDirect::DirectProf::ExecuteSpan};
    const auto reject = [&span](GameVkDirect::ExecuteReject reason) {
        GameVkDirect::NoteExecuteReject(reason);
        if (GameVkDirect::ReportEnabled()) {
            GameVkDirect::NoteZeroAbSpanFate(span.draw_addrs,
                                             GameVkDirect::ZeroAbInlineReason::ExecOther);
        }
        GameVkDirect::ReleaseUnusedSpan(span);
        return false;
    };
    const GameVkDirect::PublishedPipeline* const published = span.published;
    const auto& regs = Regs();
    // The display pass is the frame boundary (V2Ready::OnFrameBoundary and the profiler run
    // there); the game's own recorded draws do not describe it.
    static const bool taa_resize_fix = !bb_env_off("BB_TAA_RESIZE_FIX");
    // Ready tables describe native views. Keep the proxy-rendered part of the frame on the
    // inline path, including the draw that can start it. Outside that part D1 can use the native
    // views after resolving outstanding proxy writes.
    static const bool d1_allow_reduced = bb_env_on("BB_D1_ALLOW_REDUCED");
    const bool guard_scene_proxies =
        taa_resize_fix && !d1_allow_reduced && scene_targets != nullptr && scene_targets->Reduced();
    bool span_uses_ready_images = span.any_ready_images;
    bool is_gbuffer = false;
    bool in_proxy_scene = false;
    bool span_uses_proxies = false;
    if (published != nullptr && published->pipeline != nullptr) {
        span_uses_ready_images = span_uses_ready_images || published->pipeline->UsesReadyImages();
        is_gbuffer =
            std::popcount(published->pipeline->GetGraphicsKey().mrt_mask & 0x7fu) >= 5;
        in_proxy_scene = upscaler != nullptr && upscaler->RasterScaling() &&
                         !FastUpscalerInUiPhase() && (scene_started || is_gbuffer);
        const bool span_may_sample_proxy =
            !SelectiveReadyProxyEnabled() || span.any_written_target_image;
        const bool span_uses_native_image_ops =
            span.any_native_image_ops || published->pipeline->UsesNativeImageOps();
        span_uses_proxies =
            in_proxy_scene &&
            (!D1GbufferProxiesEnabled() ||
             (span_uses_ready_images && !is_gbuffer && span_may_sample_proxy &&
              (!ReadyProxyViewsEnabled(instance.IsIntegrated()) || span_uses_native_image_ops)));
    }
    // Keep blended reads in submission order. Only batch a run with complete
    // prep inputs and deferred GPU lookup. PublishBuild excludes written targets
    // from speculative dispatch, so these rows see the preceding batch's stores.
    const bool translucent_scene = (span.any_written_target_image || !SelectiveReadyProxyEnabled()) &&
                                   scene_started && !is_gbuffer && !FastUpscalerInUiPhase() &&
                                   span_uses_ready_images && regs.blend_control[0].enable &&
                                   !regs.depth_control.depth_write_enable;
    static const bool late_blend = !bb_env_off("BB_READY_LATE_BLEND");
    const bool ordered_blend =
        translucent_scene && late_blend && guard_scene_proxies && in_proxy_scene &&
        ReadyProxyViewsEnabled(instance.IsIntegrated()) && span.any_written_target_image &&
        span.draws > 1 && span.any_gpu_prep_needed && !span.inputs_omitted &&
        !span.any_native_image_ops && !span.any_depth_write && !span.any_stencil_write &&
        !span.primary_stream && GameVkDirect::PreDispatchEnabled() &&
        !GameVkDirect::PreDispatchLookaheadEnabled();
    // A standalone prep dispatch and its barriers cost more than walking a
    // short run inline. Keep host-prepared rows and long runs on D1.
    static const bool inline_short = !bb_env_off("BB_READY_INLINE_SHORT");
    const bool short_prep = inline_short && guard_scene_proxies &&
                            ReadyProxyViewsEnabled(instance.IsIntegrated()) &&
                            span.any_gpu_prep_needed && span.draws <= 5;
    if (ordered_blend && !short_prep) {
        FlushPendingGameVkSpans();
    }
    if (short_prep || (translucent_scene && !ordered_blend) || FastFrameCaptureActive() ||
        !span.secondary_cmdbuf || published == nullptr ||
        published->pipeline == nullptr || (guard_scene_proxies && span_uses_proxies) ||
        (regs.color_buffers[0] && FrameCapture::IsDisplayBuffer(regs.color_buffers[0].Address())) ||
        !FilterDrawPasses()) {
        // This span's fallback runs inline: whatever is pending must execute before it.
        FlushPendingGameVkSpans();
        return reject(GameVkDirect::ExecuteReject::Other);
    }
    if (guard_scene_proxies && !in_proxy_scene && span_uses_ready_images &&
        scene_targets->HasPendingNativeResolve()) {
        FlushPendingGameVkSpans();
        scene_targets->ResolveAll();
    }
    const GraphicsPipeline* const pipeline = published->pipeline;
    // The invalidation epoch only gates whether the rows are still dispatched, the table masks
    // are what the rows were hashed with; the epoch is refreshed after PreparePass below.
    u64 live_inv_epoch = V2Ready::InvalidationEpoch();
    const u32 live_table_masks = V2Ready::PublishedTableMasks();
    const bool native_viewport =
        UiComposition::NativeViewport(regs.viewports[0].xscale * 2, regs.viewports[0].yscale * 2) ||
        (regs.IsClipDisabled() && !regs.viewport_control.xscale_enable &&
         !regs.viewport_control.yscale_enable);
    const auto& key = pipeline->GetGraphicsKey();
    const bool span_has_inline_occ =
        !span.occlusion_events.empty() || !span.occlusion_query_slots.empty();
    const bool eff_depth_enable = bool(regs.depth_control.depth_enable) || span.any_depth_write;
    const bool eff_depth_write =
        bool(regs.depth_control.depth_write_enable) || span.any_depth_write;
    const bool eff_stencil_enable =
        bool(regs.depth_control.stencil_enable) || span.any_stencil_write;

    // Fast join path: a continuing run of the same pass needs no target resolve, no prepare and
    // no pass begin of its own; the whole run executes when a packet a secondary cannot carry
    // ends it (the flush hooks) or this span no longer fits the run.
    if (pending_game_vk.active) {
        const bool join_color_match =
            span.formats.num_color_attachments == pending_game_vk.formats.num_color_attachments &&
            span.formats.color_formats == pending_game_vk.formats.color_formats &&
            span.formats.color_samples == pending_game_vk.formats.color_samples;
        const bool join_depth_match =
            span.formats.depth_format == pending_game_vk.formats.depth_format &&
            span.formats.stencil_format == pending_game_vk.formats.stencil_format;
        const bool join_depth_unused_ok =
            span.formats.depth_format == vk::Format::eUndefined &&
            span.formats.stencil_format == vk::Format::eUndefined &&
            !regs.depth_control.depth_enable &&
            !regs.depth_control.stencil_enable &&
            !regs.depth_control.depth_bounds_enable &&
            (GameVkDirect::TmaskInPassEnabled() || GameVkDirect::SmaskInPassEnabled() ||
             GameVkDirect::OcclusionBatchEnabled());
        const bool join_unused_attachments_ok =
            instance.HasDynamicRenderingUnusedAttachments() &&
            join_color_match &&
            (join_depth_match || join_depth_unused_ok) &&
            span.formats.rasterization_samples == pending_game_vk.formats.rasterization_samples &&
            span.formats.mixed_depth_samples == pending_game_vk.formats.mixed_depth_samples &&
            span.formats.sample_counts.depthStencilAttachmentSamples ==
                pending_game_vk.formats.sample_counts.depthStencilAttachmentSamples;
        const bool batch_primary =
            GameVkDirect::PrimaryWorkerStreamsEnabled() && !pending_game_vk.spans.empty() &&
            pending_game_vk.spans[0].primary_stream != nullptr;
        const bool span_primary = span.primary_stream != nullptr;
        const bool ok_primary_mode =
            (span_primary == batch_primary) &&
            (!span_primary || [&]() noexcept {
                const auto* const prev_ws = pending_game_vk.spans.back().primary_stream;
                return prev_ws != nullptr &&
                       prev_ws->close_sig.CompatibleForSuspendResume(
                           span.primary_stream->open_sig);
            }());
        const bool ok_basic =
            ok_primary_mode && GameVkDirect::BatchEnabled() && !pending_game_vk.has_clear &&
            !span.has_ib_barrier && !pending_game_vk.has_mirror_ib &&
            (!(span.has_vb_barrier || pending_game_vk.has_mirror_vb ||
               span.has_indirect_barrier || pending_game_vk.has_indirect_barrier) ||
             !pending_game_vk.in_open_pass) &&
            (!span_has_inline_occ || !pending_game_vk.in_open_pass) &&
            pending_game_vk.spans.size() < 128 &&
            pending_game_vk.total_chunks + u32(span.slot_chunks.size()) <= 512;
        const bool ok_occ =
            (pending_game_vk.occlusion_events.empty() ||
             (!span_has_inline_occ && span.inherited_queries &&
              pending_game_vk.occlusion_events.size() < 64));
        const bool ok_fmt =
            join_unused_attachments_ok ||
            (span.formats_hash == pending_game_vk.formats_hash &&
             GameVkDirect::SameRenderingFormats(span.formats, pending_game_vk.formats));
        const bool can_patch_join_bda =
            V2Ready::PassParamsBdaUsable() && !span.pass_param_slots.empty();
        const bool ok_scale =
            (can_patch_join_bda ||
             (span.recorded_cpass.scene_size == pending_game_vk.scene_size &&
              (!GameVkDirect::MotionKeyEnabled() ||
               span.recorded_cpass.motion_param == pending_game_vk.motion_param))) &&
            span.recorded_target_scale == pending_game_vk.target_scale &&
            target_scale[0] == pending_game_vk.target_scale[0] &&
            target_scale[1] == pending_game_vk.target_scale[1] &&
            [&]() noexcept {
                if (!v2_jitter_shader || !V2JitterShader::Enabled()) {
                    return true;
                }
                if (!GameVkDirect::UpscalerEnabled()) {
                    return span.jitter_ndc == pending_game_vk.jitter_ndc;
                }
                static const bool jitter_join_fix = !bb_env_off("BB_GAME_VK_JITTER_JOIN_FIX");
                if (!jitter_join_fix || regs.IsClipDisabled()) {
                    return true;
                }
                std::array<float, 2> join_pixel_jitter{};
                if (inf_taa_fsr && FastInfTaaSceneJitterEnabled() && InOrder() &&
                    b_scene_jitter.scene_pass) {
                    join_pixel_jitter = inf_taa_fsr->JitterForPhase(b_scene_jitter.phase);
                } else if (FastUpscalerEnabled()) {
                    const bool span_binds_depth =
                        (regs.depth_control.depth_enable && regs.depth_buffer.DepthValid()) ||
                        (regs.depth_control.stencil_enable && regs.depth_buffer.StencilValid());
                    const VideoCore::ImageId batch_depth = W().draw_bindings.db_desc.first;
                    if (span_binds_depth && batch_depth && batch_depth == camera_motion->Depth()) {
                        join_pixel_jitter = upscaler->Jitter();
                    }
                }
                float jxscale = b_scene_jitter.gbuffer_vp_scale[0];
                float jyscale = b_scene_jitter.gbuffer_vp_scale[1];
                const auto& jctl = regs.viewport_control;
                const auto& jvp = regs.viewports[0];
                if (jctl.xscale_enable && jctl.yscale_enable &&
                    jvp.xscale != 0.0f && jvp.yscale != 0.0f) {
                    jxscale = jvp.xscale;
                    jyscale = jvp.yscale;
                }
                const auto join_ndc = V2JitterShader::ComputeNdcJitter(
                    join_pixel_jitter, jxscale, jyscale, target_scale);
                return join_ndc == pending_game_vk.jitter_ndc;
            }();
        const bool ok_ready =
            span.table_epoch == pending_game_vk.table_epoch &&
            span.table_masks == live_table_masks &&
            pending_game_vk.table_masks == live_table_masks &&
            (pending_game_vk.invalidation_epoch == live_inv_epoch ||
             (GameVkDirect::BatchAcrossReadyWork() && !pending_game_vk.in_open_pass)) &&
            span.set1 == pending_game_vk.set1 && span.set2 == pending_game_vk.set2 &&
            (!span.inputs_omitted ||
             (span.host_inv_epoch == live_inv_epoch &&
              !V2Ready::HasPendingWork() && !V2Ready::NeedsEpochSync() &&
              !V2Ready::HasWrittenTargets() &&
              span.host_resolve_snapshot == V2Ready::ResolveSnapshot(buffer_cache))) &&
            (!pending_game_vk.in_open_pass ||
             (span.dynamic_motion.empty() && span.ce_draws.empty() && [&]() noexcept {
                 std::vector<GameVkDirect::SlotChunk> local_join_compute_chunks{};
                 auto& join_compute_chunks =
                     GpuCommSpanFastOn() ? scratch_compute_chunks_ : local_join_compute_chunks;
                 join_compute_chunks.clear();
                 V2DirectBindless::FilterAndCoalesceComputeChunks(span.slot_chunks,
                                                                   join_compute_chunks, nullptr,
                                                                   false);
                 return GameVkDirect::AreChunksPreDispatched(
                     join_compute_chunks, span.table_epoch, live_inv_epoch, span.set2);
             }())) &&
            V2Ready::Available() &&
            V2Ready::IsPublishedSeqCovered(span.ready_req_seq) &&
            ((!GameVkDirect::BatchAcrossReadyWork() || pending_game_vk.in_open_pass)
                 ? (!V2Ready::HasPendingWork() && !V2Ready::NeedsEpochSync())
                 : true) &&
            pending_game_vk.table_epoch == V2Ready::PublishedEpoch();
        const bool ok_mrt =
            key.mrt_mask == pending_game_vk.mrt_mask ||
            (GameVkDirect::TmaskInPassEnabled() && instance.IsDynamicColorWriteMaskSupported() &&
             instance.HasDynamicRenderingUnusedAttachments() && key.mrt_mask == 0 &&
             regs.color_target_mask.raw == 0 && pending_game_vk.mrt_mask != 0 &&
             span.formats.num_color_attachments == pending_game_vk.formats.num_color_attachments);
        const bool merge_flags_on = GameVkDirect::TmaskInPassEnabled() ||
                                    GameVkDirect::SmaskInPassEnabled() ||
                                    GameVkDirect::OcclusionBatchEnabled() ||
                                    GameVkDirect::SpanOcclusionEnabled();
        const bool ok_depth =
            (eff_depth_enable == pending_game_vk.depth_enable ||
             (merge_flags_on && instance.HasDynamicRenderingUnusedAttachments() &&
              pending_game_vk.depth_enable && !eff_depth_enable &&
              !regs.depth_control.depth_bounds_enable)) &&
            (eff_depth_write == pending_game_vk.depth_write_enable ||
             (pending_game_vk.depth_write_enable && !eff_depth_write)) &&
            (eff_stencil_enable == pending_game_vk.stencil_enable ||
             (merge_flags_on && instance.HasDynamicRenderingUnusedAttachments() &&
              pending_game_vk.stencil_enable && !eff_stencil_enable &&
              !regs.depth_control.depth_bounds_enable));
        const bool ok_misc =
            key.num_samples == pending_game_vk.num_samples &&
            key.motion_vectors == pending_game_vk.motion_vectors &&
            key.color_samples == pending_game_vk.color_samples &&
            native_viewport == pending_game_vk.native_viewport &&
            scene_started == pending_game_vk.scene_started &&
            texture_cache.RegistryGeneration() == pending_game_vk.registry_generation &&
            u32(upscaler->RedirectState()) == pending_game_vk.upscaler_redirect &&
            (inf_taa_fsr != nullptr ? u32(inf_taa_fsr->RedirectState()) : 0) ==
                pending_game_vk.inf_taa_redirect;
        static const bool inpass_pass_filter =
            !bb_env_off("BB_GAME_VK_DIRECT_INPASS_PASS_FILTER");
        bool ok_pass_regs = false;
        if (GpuCommSpanFastOn() && liverpool != nullptr &&
            pending_game_vk.verified_pass_reg_gen == liverpool->reg_gen) {
            ok_pass_regs = true;
        } else {
            ok_pass_regs = GameVkDirect::MatchesPassRangeWords(
                regs, pending_game_vk.pass_regs.data(),
                GameVkDirect::TmaskInPassEnabled() && instance.IsDynamicColorWriteMaskSupported(),
                GameVkDirect::SmaskInPassEnabled(),
                inpass_pass_filter && GameVkDirect::DbCtlFilterEnabled());
            if (ok_pass_regs && GpuCommSpanFastOn() && liverpool != nullptr) {
                pending_game_vk.verified_pass_reg_gen = liverpool->reg_gen;
            }
        }
        bool joins = ok_basic && ok_occ && ok_fmt && ok_scale && ok_ready && ok_mrt && ok_depth &&
                     ok_misc && ok_pass_regs;
        if (joins && FastUpscalerEnabled() && !span.upscaler_draws.empty()) {
            // The batch's pass was begun before this span's draws would reach the upscaler (its
            // UI phase is entered per frame). A draw that starts that phase, or that would
            // prepare the UI depth of this pass, must begin its own redirected pass: the hook's
            // upscale/UI commands belong after the batch's draws, so flush the batch and let the
            // full path report them. The pass targets are the batch's (the join key requires the
            // same pass registers): color/depth are read from its context here.
            const DrawBindingContext& batch_ctx = W().draw_bindings;
            const VideoCore::ImageId batch_color = batch_ctx.cb_descs[0].first;
            const VideoCore::ImageId batch_depth = batch_ctx.db_desc.first;
            bool hook_changes_state =
                FastUpscalerInUiPhase() && upscaler->UiDepthChange(batch_depth) &&
                (!batch_color || upscaler->IsUiColor(batch_color));
            for (const GameVkDirect::SpanUpscalerDraw& note : span.upscaler_draws) {
                if (!hook_changes_state && note.pipeline != nullptr &&
                    upscaler->UiPhaseCandidate(
                        note.pipeline->GetStage(Shader::SwStage::Vertex).pgm_hash,
                        note.native_viewport)) {
                    hook_changes_state = true;
                }
            }
            if (hook_changes_state) {
                joins = false;
            }
        }
        if (joins) {
            if (can_patch_join_bda) {
                GameVkDirect::PatchSpanPassParams(
                    span, pending_game_vk.scene_size, pending_game_vk.motion_param,
                    V2Ready::PublishedEpoch(), live_table_masks);
            }
            if (GameVkDirect::UpscalerEnabled()) {
                CaptureSceneCameraConstants(*pipeline);
            }
            PrepareSpanDynamicMotion(span);
            PrepareSpanCeConstants(span);
            const u32 chunks = u32(span.slot_chunks.size());
            static const bool want_span_reads =
                !GameVkDirect::SpanPoolOptEnabled() ||
                bb_env_on("BB_GAME_VK_DIRECT_DEFER_PREPASS_DMA") != 0 ||
                Scheduler::CopyShaderPreludeEnabled();
            std::vector<GameVkDirect::SpanByteRange> span_reads;
            if (!want_span_reads) {
                // Skip dead span_reads allocation when pre-pass DMA deferral is disabled.
            } else if (!span.exact_vb_ranges.empty() || !span.exact_ib_ranges.empty()) {
                span_reads.reserve(span.exact_vb_ranges.size() + span.exact_ib_ranges.size());
                span_reads.insert(span_reads.end(), span.exact_vb_ranges.begin(),
                                  span.exact_vb_ranges.end());
                span_reads.insert(span_reads.end(), span.exact_ib_ranges.begin(),
                                  span.exact_ib_ranges.end());
            } else if (!span.in_place_ranges.empty()) {
                const u32 block_shift = BbLayer::GpuMemory::Get().BlockShift();
                span_reads.reserve(span.in_place_ranges.size());
                for (const auto& br : span.in_place_ranges) {
                    if (br.end_block > br.first_block) {
                        const u64 begin = br.first_block << block_shift;
                        const u64 bytes = GameVkDirect::SpanIndexRangeBytes(br, block_shift);
                        const u64 end = (bytes > ~u64{0} - begin) ? ~u64{0} : (begin + bytes);
                        span_reads.push_back({begin, end});
                    }
                }
            }
            pending_game_vk.spans.push_back({span.secondary_cmdbuf, span.primary_stream,
                                             span.owner, std::move(span.slot_chunks),
                                             std::move(span.ready_reads),
                                             std::move(span.occlusion_query_slots),
                                             std::move(span.occlusion_events),
                                             std::move(span_reads),
                                             std::move(span.span_dedup_reads)});
            pending_game_vk.total_chunks += chunks;
            pending_game_vk.max_ready_req_seq =
                std::max(pending_game_vk.max_ready_req_seq, span.ready_req_seq);
            pending_game_vk.has_mirror_vb =
                pending_game_vk.has_mirror_vb || span.has_vb_barrier;
            pending_game_vk.has_indirect_barrier =
                pending_game_vk.has_indirect_barrier || span.has_indirect_barrier;
            pending_game_vk.has_inline_occlusion =
                pending_game_vk.has_inline_occlusion || span_has_inline_occ;
            span.primary_stream = nullptr;
            span.secondary_cmdbuf = nullptr;
            span.owner = nullptr;
            span.slot_chunks.clear();
            GameVkDirect::NoteSpanExecuted();
            GameVkDirect::NoteDynamicHit(*published, span.draws);
            BbStats::span_draws.fetch_add(span.draws, std::memory_order_relaxed);
            if (GameVkDirect::ReportEnabled()) {
                GameVkDirect::NoteZeroAbSpanDraws(span.draws);
            }
            NoteGameVkIdleWork(span.draws);
            return true;
        }
        // A different pass, or a state the recorded secondaries cannot share: execute what is
        // pending before this span resolves its own pass.
        FlushPendingGameVkSpans();
    }

    // Resolve the targets and begin the pass exactly as the draw's own path would: the clear,
    // the layout transitions, the target uploads and the pass contents are the primary's. Only
    // the draw commands come from the secondary.
    DrawBindingContext& ctx = W().draw_bindings;
    // Do not reset the whole context: `cb_descs`/`db_desc` are the memoized target descriptions
    // `W().last_targets` hands back without refilling (FindTargetMemoized returns the id alone on
    // a hit). Wiping them made the pass bind dummy R8G8B8A8Unorm descriptions while the ids were
    // valid. Only the per-draw transient state is dropped.
    ctx.bound_images.clear();
    ctx.bound_buffers.clear();
    ctx.needs_barrier = false;
    ctx.attachment_feedback_loop = false;
    ctx.push_data.scene_size = 0;
    // The span's draws carry the motion parameter its own pass was recorded with; a stale value
    // from an earlier inline draw (a dynamic motion draw's history slot or a UI edge parameter)
    // would reject the first static motion span after it as `other (scale_or_scene)`.
    ctx.push_data.motion_param = 0;
    ctx.clear_keep.clear();
    // Every exit, an early reject and a normal return alike, must clear the images this draw
    // marked as targets (`is_target` outliving the span breaks the next binding) and flush the
    // barriers it armed (a pending barrier may not land inside a render pass).
    struct ScopeCleanup {
        Rasterizer& self;
        DrawBindingContext& ctx;
        ~ScopeCleanup() {
            if (ctx.needs_barrier) {
                if (self.scheduler.IsRendering()) {
                    self.scheduler.EndRendering();
                }
                self.runtime.FlushBarriers();
                V2SetSkip::Invalidate();
                ctx.needs_barrier = false;
            }
            for (const auto id : ctx.bound_images) {
                self.texture_cache.GetImage(id).BindingState() = {};
            }
            ctx.bound_images.clear();
            ctx.bound_buffers.clear();
            ctx.attachment_feedback_loop = false;
        }
    } scope_cleanup{*this, ctx};
    // If the span starts with depth_write_enable=0 (e.g. an occlusion bounding-box draw) and a
    // later draw inside the same continuing secondary enables depth/stencil writes via
    // vkCmdSetDepthWriteEnable, promote the primary render pass's depth attachment to a writable
    // layout (VUID-vkCmdDrawIndexed-depthWriteEnable-06886) while resolving/beginning the pass.
    struct DepthWritePromoteGuard {
        BbCp::CommandProcessor* cp = nullptr;
        u32 saved_depth_ctl = 0;
        u32 saved_stencil_ctl = 0;
        u32 saved_stencil_ref_front = 0;
        u32 saved_db_render_ctl = 0;
        bool active = false;
        DepthWritePromoteGuard(BbCp::CommandProcessor* c, bool want_dw, bool want_st, bool want_sw)
            : cp{c} {
            if (cp == nullptr) {
                return;
            }
            auto& dc = cp->regs.depth_control;
            const bool cur_sw = GameVkDirect::EffectiveStencilWrites(cp->regs);
            if ((want_dw && (!dc.depth_enable || !dc.depth_write_enable)) ||
                ((want_st || want_sw) && !dc.stencil_enable) || (want_sw && !cur_sw)) {
                saved_depth_ctl = cp->regs.reg_array[0xA200];
                saved_stencil_ctl = cp->regs.reg_array[0xA10B];
                saved_stencil_ref_front = cp->regs.reg_array[0xA10C];
                saved_db_render_ctl = cp->regs.reg_array[0xA000];
                active = true;
                if (want_dw) {
                    dc.depth_enable = 1;
                    dc.depth_write_enable = 1;
                }
                if (want_sw) {
                    dc.stencil_enable = 1;
                    cp->regs.depth_render_control.stencil_clear_enable = 0;
                    cp->regs.stencil_ref_front.stencil_write_mask = 0xFFu;
                    cp->regs.stencil_control.stencil_zpass_front = Gcn::StencilFunc::ReplaceTest;
                } else if (want_st && !dc.stencil_enable) {
                    dc.stencil_enable = 1;
                    cp->regs.stencil_ref_front.stencil_write_mask = 0u;
                    cp->regs.stencil_control.stencil_fail_front = Gcn::StencilFunc::Keep;
                    cp->regs.stencil_control.stencil_zpass_front = Gcn::StencilFunc::Keep;
                    cp->regs.stencil_control.stencil_zfail_front = Gcn::StencilFunc::Keep;
                }
            }
        }
        ~DepthWritePromoteGuard() {
            if (active && cp != nullptr) {
                cp->regs.reg_array[0xA200] = saved_depth_ctl;
                cp->regs.reg_array[0xA10B] = saved_stencil_ctl;
                cp->regs.reg_array[0xA10C] = saved_stencil_ref_front;
                cp->regs.reg_array[0xA000] = saved_db_render_ctl;
            }
        }
    };
    RenderState state{};
    {
        const GameVkDirect::DirectProfScope bine_prof_targets{GameVkDirect::DirectProf::ExecTargets};
        DepthWritePromoteGuard promote_guard{liverpool, span.any_depth_write,
                                             span.any_stencil_test, span.any_stencil_write};
        static const bool reset_motion_param = !bb_env_off("BB_GAME_VK_RESET_MOTION_PARAM");
        if (reset_motion_param) {
            ctx.push_data.motion_param = 0;
        }
        PrepareRenderState(pipeline, ctx);
        NoteUpscalerSpan(span, ctx);
        state = BeginRendering(pipeline, ctx);
        if (GameVkDirect::UpscalerEnabled()) {
            CaptureSceneCameraConstants(*pipeline);
        }
        if (((__atomic_load_n(&frame_fast_flags_, __ATOMIC_RELAXED) & kRasterFastInfTaaActive) != 0u &&
             inf_taa_fsr != nullptr && !inf_taa_fsr->Active()) ||
            (FastUpscalerRasterScaling() != (upscaler != nullptr && upscaler->RasterScaling()))) {
            RefreshFrameFastFlags();
        }
    }
    GameVkDirect::PrimaryPassSignature live_primary_sig{};
    if (GameVkDirect::PrimaryWorkerStreamsEnabled()) {
        const bool no_upscaler_redirect =
            (!FastUpscalerEnabled() ||
             (!FastUpscalerRasterScaling() && u32(upscaler->RedirectState()) == 0)) &&
            (!FastInfTaaEnabled() || u32(inf_taa_fsr->RedirectState()) == 0);
        primary_direct_target_dir_allowed.store(no_upscaler_redirect, std::memory_order_relaxed);
        live_primary_sig = BuildLivePrimaryPassSignature(
            texture_cache,
            std::span<const BoundTargetPair>{ctx.cb_descs.data(), ctx.cb_descs.size()},
            ctx.db_desc, state);
        GameVkDirect::PublishLivePrimaryPassSignature(regs, target_scale.data(), live_primary_sig);
    }
    // BB_GAME_VK_DIRECT_CLEAR_KEEP: the begin above consumed the colour targets' clear meta. A
    // reject below lets the inline replay begin the same pass again, and without the bits put
    // back the game's requested clear would never execute (stale/white target contents).
    const auto restore_kept_clears = [&ctx, &state, this] {
        for (const auto& kept : ctx.clear_keep) {
            texture_cache.TouchMeta(kept.first, kept.second, true);
        }
        ctx.clear_keep.clear();
        static const bool restore_motion_clear = !bb_env_off("BB_OBJECT_MOTION_RESTORE_CLEAR");
        constexpr u32 motion_slot = Shader::MotionVectors::Output;
        if (restore_motion_clear && object_motion && object_motion->Enabled() &&
            state.num_color_attachments > motion_slot &&
            state.color_attachments[motion_slot].is_clear != 0) {
            object_motion->RestoreClear(state.width, state.height);
        }
    };
    const auto reject_after_begin = [&](GameVkDirect::ExecuteReject reason) {
        restore_kept_clears();
        return reject(reason);
    };
    if (span.primary_stream != nullptr &&
        !span.primary_stream->open_sig.CompatibleForSuspendResume(live_primary_sig)) {
        return reject_after_begin(GameVkDirect::ExecuteReject::Formats);
    }
    if (scheduler.SecondaryAborted()) {
        GameVkDirect::ReportExecuteReject(GameVkDirect::ExecuteReject::Other, span, 0, 0,
                                          "secondary_aborted");
        return reject_after_begin(GameVkDirect::ExecuteReject::Other);
    }
    // The secondary's draws read the pass constants its own recording resolved; a republished
    // scene size, a moved target scale or a changed motion parameter would change them under the
    // recorded commands. `motion_param` is the history slot of a motion pipeline but the UI-edge
    // parameter of every other one: only a motion span's value belongs to the draw itself (the
    // gated class records 0). The UI-edge value is the environment's and Execute ran no inline
    // draw to republish it, so the live value here is always 0; the recorder closes a UI span
    // when the environment value moves (BB_GAME_VK_DIRECT_MOTION_KEY) instead.
    const bool can_patch_pass_bda =
        V2Ready::PassParamsBdaUsable() && !span.pass_param_slots.empty();
    static const bool predict_scale = !bb_env_off("BB_GAME_VK_DIRECT_SCALE_HISTORY");
    if (predict_scale && guard_scene_proxies && !FastUpscalerInUiPhase()) {
        using History = GameVkDirect::ScaleHistory;
        if (ctx.push_data.scene_size != 0) {
            History::Observe(pipeline, History::Mode::Scene);
        } else if (target_scale[0] == 1.0f && target_scale[1] == 1.0f) {
            History::Observe(pipeline, History::Mode::Native);
        }
    }
    const bool scale_mismatch =
        target_scale[0] != span.recorded_target_scale[0] ||
        target_scale[1] != span.recorded_target_scale[1];
    const bool pass_params_mismatch =
        ctx.push_data.scene_size != span.recorded_cpass.scene_size ||
        (published->motion_vectors &&
         ctx.push_data.motion_param != span.recorded_cpass.motion_param);
    if (scale_mismatch || (pass_params_mismatch && !can_patch_pass_bda)) {
        GameVkDirect::ReportScaleOrSceneReject(
            span, ctx.push_data.scene_size, ctx.push_data.motion_param, target_scale.data(),
            FastUpscalerInUiPhase(), scene_started);
        return reject_after_begin(GameVkDirect::ExecuteReject::Other);
    }
    if (can_patch_pass_bda) {
        GameVkDirect::PatchSpanPassParams(
            span, ctx.push_data.scene_size, ctx.push_data.motion_param,
            V2Ready::PublishedEpoch(), live_table_masks);
    }
    // The secondary was recorded with its own inheritance info; executing it inside this pass
    // is only legal while the live instance names exactly the same attachments (VUIDs
    // 06774/06775 for depth/stencil, 06053 for the sample count, 06019 for the colour count).
    PipelineRenderingFormats live_formats{};
    const bool live_fits =
        FillInheritanceRenderingFormats(instance, pipeline->GetGraphicsKey(), state, live_formats);
    bool formats_ok = live_fits && GameVkDirect::SameRenderingFormats(live_formats, span.formats);
    if (!formats_ok && GameVkDirect::DepthMaskEnabled() &&
        instance.HasDynamicRenderingUnusedAttachments() &&
        GameVkDirect::SameRenderingFormats(live_formats, span.formats)) {
        // The primary's instance and the recorded secondary agree — both omit the inactive
        // depth/stencil — but the pipeline key still names it, so InheritanceFormatsFit refuses.
        // VK_EXT_dynamic_rendering_unused_attachments permits that when the draw neither tests
        // nor writes depth/stencil and depth bounds are off: the feature lifts the 08913/08916
        // format requirement for an absent attachment (08914/08915 are the match rules for a
        // bound one). The secondary's inheritance still has to repeat the instance (VUIDs
        // 06774/06775), and the pipeline's remaining formats must still describe the live
        // instance exactly.
        PipelineRenderingFormats key_formats{};
        FillPipelineRenderingFormats(instance, pipeline->GetGraphicsKey(), key_formats);
        const auto& ds = state.depth_stencil_attachment;
        const bool no_live_depth = ds.has_depth == 0 && ds.has_stencil == 0;
        const bool no_key_depth =
            key_formats.depth_format == vk::Format::eUndefined &&
            key_formats.stencil_format == vk::Format::eUndefined &&
            !regs.depth_control.depth_enable && !regs.depth_control.stencil_enable &&
            !regs.depth_control.depth_bounds_enable;
        const bool allow_empty = GameVkDirect::DepthOnlyFmtEnabled();
        bool color_match = (no_live_depth || no_key_depth) &&
                           (allow_empty || live_formats.num_color_attachments > 0) &&
                           live_formats.num_color_attachments ==
                               key_formats.num_color_attachments &&
                           live_formats.rasterization_samples ==
                               key_formats.rasterization_samples;
        for (u32 i = 0; color_match && i < key_formats.num_color_attachments; ++i) {
            color_match = live_formats.color_formats[i] == key_formats.color_formats[i];
        }
        formats_ok = color_match;
    }
    if (!formats_ok) {
        PipelineRenderingFormats key_formats{};
        FillPipelineRenderingFormats(instance, pipeline->GetGraphicsKey(), key_formats);
        const auto& ds = state.depth_stencil_attachment;
        const bool live_declares_fit = InheritanceFormatsFit(
            live_formats, key_formats, state.num_color_attachments, ds.has_depth, ds.has_stencil);
        const bool span_fits =
            InheritanceFormatsFit(span.formats, key_formats, span.formats.num_color_attachments,
                                  span.formats.depth_format != vk::Format::eUndefined,
                                  span.formats.stencil_format != vk::Format::eUndefined);
        GameVkDirect::ReportExecuteFormats(span, live_formats, span_fits, live_declares_fit,
                                           GameVkDirect::HashRenderingFormats(live_formats));
        return reject_after_begin(GameVkDirect::ExecuteReject::Formats);
    }
    // A pass that begins by clearing an attachment cannot share its instance with the spans
    // before it: the run holds one span per clear.
    const bool color_clear = HasColorAttachmentClear(state);
    const bool has_clear = color_clear ||
                           state.depth_stencil_attachment.depth_clear != 0 ||
                           state.depth_stencil_attachment.stencil_clear != 0;
    std::array<float, 2> pass_pixel_jitter{};
    std::array<float, 2> pass_jitter_ndc{};
    if (GameVkDirect::UpscalerEnabled() && v2_jitter_shader && V2JitterShader::Enabled()) {
        ComputeScenePassJitter(ctx, pass_pixel_jitter, pass_jitter_ndc);
    }
    const auto enqueue_batch = [&](bool in_open_pass, bool was_open) {
        pending_game_vk = {};
        pending_game_vk.active = true;
        pending_game_vk.was_rendering_same_pass = was_open;
        pending_game_vk.has_clear = has_clear;
        pending_game_vk.has_mirror_ib = span.has_ib_barrier;
        pending_game_vk.has_mirror_vb = span.has_vb_barrier;
        pending_game_vk.has_indirect_barrier = span.has_indirect_barrier;
        pending_game_vk.has_inline_occlusion = span_has_inline_occ;
        pending_game_vk.in_open_pass = in_open_pass;
        pending_game_vk.state = state;
        pending_game_vk.target_images.assign(ctx.bound_images.begin(), ctx.bound_images.end());
        pending_game_vk.formats = span.formats;
        pending_game_vk.formats_hash = span.formats_hash;
        pending_game_vk.table_epoch = span.table_epoch;
        pending_game_vk.table_masks = span.table_masks;
        pending_game_vk.max_ready_req_seq = span.ready_req_seq;
        // The live epoch, not the span's: the flush hands it to PreDispatchReadyChunks so
        // chunks a bump staled are re-dispatched, and AreChunksPreDispatched joins only when
        // the batch's chunks were dispatched under that same live epoch.
        pending_game_vk.invalidation_epoch = live_inv_epoch;
        pending_game_vk.set1 = span.set1;
        pending_game_vk.set2 = span.set2;
        pending_game_vk.scene_size = ctx.push_data.scene_size;
        pending_game_vk.motion_param = ctx.push_data.motion_param;
        pending_game_vk.target_scale = {target_scale[0], target_scale[1]};
        if (GameVkDirect::UpscalerEnabled()) {
            pending_game_vk.jitter_scene =
                pass_pixel_jitter[0] != 0.0f || pass_pixel_jitter[1] != 0.0f;
            pending_game_vk.jitter_ndc = pass_jitter_ndc;
            b_pass_pixel_jitter = pass_pixel_jitter;
            b_pass_jitter_ndc = pass_jitter_ndc;
        } else {
            pending_game_vk.jitter_scene = span.jitter_scene;
            pending_game_vk.jitter_ndc = span.jitter_ndc;
        }
        pending_game_vk.registry_generation = texture_cache.RegistryGeneration();
        pending_game_vk.scene_started = scene_started;
        pending_game_vk.upscaler_redirect = u32(upscaler->RedirectState());
        pending_game_vk.inf_taa_redirect =
            inf_taa_fsr != nullptr ? u32(inf_taa_fsr->RedirectState()) : 0;
        pending_game_vk.mrt_mask = key.mrt_mask;
        pending_game_vk.num_samples = key.num_samples;
        pending_game_vk.motion_vectors = key.motion_vectors;
        pending_game_vk.color_samples = key.color_samples;
        pending_game_vk.depth_enable = eff_depth_enable;
        pending_game_vk.depth_write_enable = eff_depth_write;
        pending_game_vk.stencil_enable = eff_stencil_enable;
        pending_game_vk.native_viewport = native_viewport;
        GameVkDirect::CopyPassRangeWords(regs, pending_game_vk.pass_regs.data());
        pending_game_vk.verified_pass_reg_gen =
            (GpuCommSpanFastOn() && liverpool != nullptr) ? liverpool->reg_gen : ~0ull;
        static const bool want_open_span_reads =
            !GameVkDirect::SpanPoolOptEnabled() ||
            bb_env_on("BB_GAME_VK_DIRECT_DEFER_PREPASS_DMA") != 0 ||
            Scheduler::CopyShaderPreludeEnabled();
        std::vector<GameVkDirect::SpanByteRange> open_span_reads;
        if (!want_open_span_reads) {
            // Skip dead open_span_reads allocation when pre-pass DMA deferral is disabled.
        } else if (!span.exact_vb_ranges.empty() || !span.exact_ib_ranges.empty()) {
            open_span_reads.reserve(span.exact_vb_ranges.size() + span.exact_ib_ranges.size());
            open_span_reads.insert(open_span_reads.end(), span.exact_vb_ranges.begin(),
                                   span.exact_vb_ranges.end());
            open_span_reads.insert(open_span_reads.end(), span.exact_ib_ranges.begin(),
                                   span.exact_ib_ranges.end());
        } else if (!span.in_place_ranges.empty()) {
            const u32 block_shift = BbLayer::GpuMemory::Get().BlockShift();
            open_span_reads.reserve(span.in_place_ranges.size());
            for (const auto& br : span.in_place_ranges) {
                if (br.end_block > br.first_block) {
                    const u64 begin = br.first_block << block_shift;
                    const u64 bytes = GameVkDirect::SpanIndexRangeBytes(br, block_shift);
                    const u64 end = (bytes > ~u64{0} - begin) ? ~u64{0} : (begin + bytes);
                    open_span_reads.push_back({begin, end});
                }
            }
        }
        pending_game_vk.spans.push_back({span.secondary_cmdbuf, span.primary_stream,
                                         span.owner, std::move(span.slot_chunks),
                                         std::move(span.ready_reads),
                                         std::move(span.occlusion_query_slots),
                                         std::move(span.occlusion_events),
                                         std::move(open_span_reads),
                                         std::move(span.span_dedup_reads)});
        pending_game_vk.total_chunks = u32(pending_game_vk.spans[0].slot_chunks.size());
        // Cleanup of a taken span must not recycle it a second time.
        span.primary_stream = nullptr;
        span.secondary_cmdbuf = nullptr;
        span.owner = nullptr;
        span.slot_chunks.clear();
        // This pass instance really executes: the consumed clear bits are part of it now.
        ctx.clear_keep.clear();
        GameVkDirect::NoteSpanExecuted();
        GameVkDirect::NoteDynamicHit(*published, span.draws);
        BbStats::span_draws.fetch_add(span.draws, std::memory_order_relaxed);
        if (GameVkDirect::ReportEnabled()) {
            GameVkDirect::NoteZeroAbSpanDraws(span.draws);
        }
    };
    PrepareSpanDynamicMotion(span);
    PrepareSpanCeConstants(span);
    if (span.primary_stream == nullptr && GameVkDirect::PreDispatchEnabled()) {
        // BB_GAME_VK_DIRECT_PREDISPATCH: the prep rows of this span may already be in the device
        // table from its publication. Then the span can be appended to the pass that is already
        // open for secondary contents: no EndRendering, no compute dispatch, no pass reopen.
        // The invalidation epoch is live, not the span's: a chunk dispatched before the bump is
        // stale and must not count as ready, while the span itself embeds no epoch.
        const bool already_predispatched = [&]() noexcept {
            if (span.inputs_omitted &&
                (span.host_inv_epoch != live_inv_epoch ||
                 span.host_resolve_snapshot != V2Ready::ResolveSnapshot(buffer_cache))) {
                return false;
            }
            std::vector<GameVkDirect::SlotChunk> local_open_compute_chunks{};
            auto& open_compute_chunks =
                GpuCommSpanFastOn() ? scratch_compute_chunks_ : local_open_compute_chunks;
            open_compute_chunks.clear();
            V2DirectBindless::FilterAndCoalesceComputeChunks(span.slot_chunks,
                                                              open_compute_chunks, nullptr, false);
            return GameVkDirect::AreChunksPreDispatched(
                open_compute_chunks, span.table_epoch, live_inv_epoch, span.set2);
        }();
        const bool set1_ok = Bindless::Available() && bool(Bindless::Set()) && span.set1 &&
                             span.set1 == Bindless::Set();
        const bool ready_ok = V2Ready::Available() && !V2Ready::HasPendingWork() &&
                              !V2Ready::NeedsEpochSync() &&
                              V2Ready::IsPublishedSeqCovered(span.ready_req_seq) &&
                              span.table_epoch == V2Ready::PublishedEpoch() &&
                              span.table_masks == live_table_masks &&
                              span.set2 == V2Ready::Set();
        static const bool jitter_join_fix_open = !bb_env_off("BB_GAME_VK_JITTER_JOIN_FIX");
        const bool jitter_on_open =
            v2_jitter_shader != nullptr && V2JitterShader::Enabled() &&
            V2JitterShader::BufferAddress() != 0;
        const std::array<float, 2> live_open_jitter_ndc =
            GameVkDirect::UpscalerEnabled() ? pass_jitter_ndc : span.jitter_ndc;
        const bool jitter_open_ok =
            !jitter_join_fix_open || !jitter_on_open || regs.IsClipDisabled() ||
            (jitter_pass_valid && jitter_pass_ndc == live_open_jitter_ndc);
        if (already_predispatched && span.dynamic_motion.empty() && span.ce_draws.empty() &&
            !span_has_inline_occ && !has_clear &&
            !span.has_ib_barrier && !span.has_vb_barrier && !span.has_indirect_barrier &&
            !ctx.needs_barrier &&
            !SpanPendingBarriers(runtime) &&
            jitter_open_ok &&
            scheduler.CanAppendPreRecordedSecondaries(state) && set1_ok && ready_ok) {
            // The secondary executes inside the pass this inline stream keeps open: an active
            // occlusion scope of the primary may only be inherited, never entered by a secondary
            // that was recorded without inheritedQueries.
            ASSERT(!scheduler.HasCarriedScope() || span.inherited_queries);
            enqueue_batch(true, true);
            if (jitter_join_fix_open && GameVkDirect::ScaleKeyEnabled()) {
                PublishGameVkDrawEnv(ctx);
            }
            GameVkDirect::NoteSpanInPass();
            if (!GameVkDirect::BatchEnabled()) {
                FlushPendingGameVkSpans();
            }
            NoteGameVkIdleWork(span.draws);
            return true;
        }
        // Wave G14 diagnostics: which precondition of the branch above failed first. Only
        // counted while pre-dispatch is on (the branch that could have taken the span).
        if (!scheduler.IsRendering()) {
            GameVkDirect::NoteInPassMiss(GameVkDirect::InPassMiss::NotRendering);
        } else if (!scheduler.PassIsSecondaryContents()) {
            GameVkDirect::NoteInPassMiss(GameVkDirect::InPassMiss::NotSecondary);
        } else if (has_clear) {
            GameVkDirect::NoteInPassMiss(GameVkDirect::InPassMiss::HasClear);
        } else if (!scheduler.CanAppendPreRecordedSecondaries(state)) {
            GameVkDirect::NoteInPassMiss(GameVkDirect::InPassMiss::DiffState);
        } else if (ctx.needs_barrier) {
            GameVkDirect::NoteInPassMiss(GameVkDirect::InPassMiss::CtxBarrier);
        } else if (SpanPendingBarriers(runtime)) {
            GameVkDirect::NoteInPassMiss(GameVkDirect::InPassMiss::RuntimeBarrier);
        } else if (!already_predispatched) {
            GameVkDirect::NoteInPassMiss(GameVkDirect::InPassMiss::NotPreDispatched);
        } else if (!set1_ok) {
            GameVkDirect::NoteInPassMiss(GameVkDirect::InPassMiss::BadSet1);
        } else if (!ready_ok) {
            GameVkDirect::NoteInPassMiss(GameVkDirect::InPassMiss::NotReady);
        }
    }
    // The prep rows the secondary's draws read are built by its own dispatch and a barrier,
    // neither of which a render pass instance may hold. Remember whether the primary already had
    // this exact pass open. A newly consumed color clear still needs a fresh begin.
    const bool was_open_same_pass = !color_clear && scheduler.IsRenderingWith(state);
    const bool was_rendering_same_pass =
        !color_clear && (scheduler.IsRenderingWith(state) || scheduler.IsResumingWith(state));
    scheduler.EndRendering();
    // The written targets are still marked (`is_target`) here: the image table entries the
    // secondary's draws read have to be republished before its commands, and a pass instance
    // cannot hold the prepare's dispatches. Only a pass genuinely still open (IsRenderingWith)
    // continues uninterrupted attachments; a suspended KeepOpen pass (IsResumingWith) was closed
    // by an intervening Compute/Clear/Copy command that may have written textures sampled next.
    const bool skip_written_targets_prep =
        !span.inputs_omitted &&
        (V2Ready::BarrierFixEnabled() ? was_open_same_pass : was_rendering_same_pass);
    if (V2Ready::HasPendingWork() || V2Ready::NeedsEpochSync() ||
        !V2Ready::IsPublishedSeqCovered(span.ready_req_seq) ||
        (!skip_written_targets_prep && V2Ready::HasWrittenTargets())) {
        const GameVkDirect::DirectProfScope bine_prof_rp{GameVkDirect::DirectProf::ExecReadyPrep};
        // PreparePass returns whether it emitted a coarse barrier (or updated the page table),
        // not whether the tables are ready; a republished written target that needed no layout
        // transition returns false while the span may still run. The epoch re-check below is the
        // actual precondition.
        (void)V2Ready::PreparePass(*this, GameVkDirect::PreDispatchEnabled());
    }
    // PreparePass may have published a grown table and bumped the invalidation epoch; the batch
    // recorded below must carry the epoch its prep rows are actually dispatched under.
    live_inv_epoch = V2Ready::InvalidationEpoch();
    const vk::DescriptorSet set1 = Bindless::Available() ? Bindless::Set() : vk::DescriptorSet{};
    // Read the masks fresh after PreparePass may have published a grown table: the rows the
    // secondary reads were hashed with the span's masks, and a changed mask makes them stale.
    const u64 post_prep_snap = span.inputs_omitted ? V2Ready::ResolveSnapshot(buffer_cache) : 0ull;
    const bool omitted_inputs_stale =
        span.inputs_omitted &&
        (span.host_inv_epoch != live_inv_epoch ||
         (span.host_resolve_snapshot != post_prep_snap &&
          !GameVkDirect::TryReprepOmittedSpan(span, buffer_cache, live_inv_epoch,
                                              post_prep_snap)));
    if (!V2Ready::Available() || omitted_inputs_stale ||
        span.table_epoch != V2Ready::PublishedEpoch() ||
        span.table_masks != V2Ready::PublishedTableMasks() || !set1 || !span.set1 ||
        span.set1 != set1 || span.set2 != V2Ready::Set()) {
        const char* why = !V2Ready::Available()                                ? "!avail"
                          : omitted_inputs_stale                               ? "omitted_inputs_stale"
                          : span.table_epoch != V2Ready::PublishedEpoch()      ? "table_epoch"
                          : span.table_masks != V2Ready::PublishedTableMasks() ? "table_masks"
                          : (!set1 || !span.set1)                              ? "!set1"
                          : span.set1 != set1                                  ? "set1_diff"
                                                                               : "set2_diff";
        char detail[64];
        std::snprintf(detail, sizeof(detail), "post_prepare_epoch %s", why);
        GameVkDirect::ReportExecuteReject(GameVkDirect::ExecuteReject::Epoch, span,
                                          span.table_epoch, V2Ready::PublishedEpoch(), detail);
        if (was_rendering_same_pass) {
            // The pass this span belonged to was closed for the prepare and is replayed inline:
            // its attachments already hold the pass's content, so the replay must load it.
            scheduler.ResumeRendering(state);
        }
        return reject_after_begin(GameVkDirect::ExecuteReject::Epoch);
    }
    // The draws' own T#/S# must be registered and published before the prep rows read Set 2:
    // otherwise the lookup misses by value and the module reads NoIndex. The prepare above runs
    // because the sequence was uncovered; a table failure (allocation, context unavailable)
    // leaves it uncovered, and this is the last point a real fallback still exists: reject, and
    // the command processor draws the packets inline (the ordinary admission path registers them
    // and falls back to the non-Ready twin if it must).
    if (!V2Ready::IsPublishedSeqCovered(span.ready_req_seq)) {
        GameVkDirect::ReportExecuteReject(GameVkDirect::ExecuteReject::ReadySeq, span,
                                          span.ready_req_seq, V2Ready::PublishedSeq(),
                                          "post_prepare_seq");
        if (was_rendering_same_pass) {
            scheduler.ResumeRendering(state);
        }
        return reject_after_begin(GameVkDirect::ExecuteReject::ReadySeq);
    }
    if (ctx.needs_barrier) {
        V2SetSkip::Invalidate();
        ctx.needs_barrier = false;
    }
    runtime.FlushBarriers();
    enqueue_batch(false, was_rendering_same_pass);
    if (GameVkDirect::ScaleKeyEnabled()) {
        PublishGameVkDrawEnv(ctx);
    }
    if (!GameVkDirect::BatchEnabled() || has_clear) {
        FlushPendingGameVkSpans();
    }
    NoteGameVkIdleWork(span.draws);
    return true;
}

void Rasterizer::DrawRecord(const GraphicsPipeline* pipeline, const PreparedDraw* used_prepared,
                            bool is_indexed, u32 index_offset, u64 ready_inv_epoch,
                            u64 ready_req_seq,
                            const Vulkan::V2Ready::IndexBlock* ready_index,
                            const Vulkan::V2Ready::GpuPrepDraw* pre_dispatched) {
    NoteStreamWork(); // BB_STREAM_SUBMIT: an inline draw is GPU work a mid-decode flush may hand over
    // A pass kept open for a pre-dispatched game span may hold only executeCommands: no inline
    // draw may enter it. Close it (and clear a suspended secondary bit) so the next BeginRendering
    // loads instead of clearing.
    scheduler.PrepareInlinePass();
    // BB_SECTIONS: per-phase TSC ticks of this Ready draw; the total is published unless the
    // draw falls back off the Ready path below.
    V2Ready::DrawPhases ready_cpu{V2Ready::CpuB,
                                  pipeline && pipeline->UsesReady() && V2Ready::CpuEnabled()};
    V2Ready::ActivePhases active_phases{ready_cpu};
    auto& ctx = W().draw_bindings;
    ctx.clear_keep.clear();
    ctx.ready_index = ready_index != nullptr ? *ready_index : Vulkan::V2Ready::IndexBlock{};
    const bool split_verify = draw_split_verify;
    BB_SECTION(DrawRecord);
    // BB_EXP_CALLS_PHASES (diagnostic, BB_PASS_POOL_LOCK=calls): the pool's cache lock around phases
    // of a worker's draw (1 state, 2 BindResources, 4 BeginRendering + inputs, 8 the rest).
    static const u32 phase_locks = u32(bb_env_int("BB_EXP_CALLS_PHASES", 0));
    std::unique_lock<std::recursive_mutex> phase_lock;
    const auto phase = [&](u32 bit) {
        phase_lock = {};
        if ((phase_locks & bit) != 0 && DrawPipe::InPassWorker()) {
            phase_lock = buffer_cache.PoolLock();
        }
    };
    phase(1);
    {
        V2Ready::DrawPhases::Phase ph{ready_cpu, V2Ready::PhB_Flush};
        std::optional<SettledCensus::Draw> settled_census;
        if (SettledCensus::Enabled()) {
            settled_census.emplace();
        }
        if (PassMt::Enabled()) {
            PassMt::NoteDraw();
            // Before this draw's first BindResources: a generation move during it must reject the
            // pass this draw opens (a pass's slices are captured after binding).
            PassMt::NotePassStart(PassGeneration());
        }
        // A capture keeps the packet's housekeeping out: Maintain records copies a secondary
        // cannot hold, and the traps and uploads it consumes are what the inline replay needs.
        if (!scheduler.InSecondary()) {
            FlushForIdleGpu();
            // BB_GAME_VK_IDLE_FLUSH: an inline (fallback) draw is GPU work of the direct decode,
            // recorded in the same stream as the spans; it counts toward the D1 submission cap.
            NoteGameVkIdleWork(1);
            buffer_cache.NewPacket();
        }
        if (DrawPipe::OnStageB()) {
            FrameCapture::Poll();
            RefreshFrameFastFlags();
            scheduler.PopPendingOperations();
        }
        // Deferred work (a dead image, an ordered task) had to run: nothing of this draw may
        // reach the dead secondary, and no binding of it was made yet.
        if (scheduler.SecondaryAborted()) {
            return;
        }
    }
    const auto& regs = Regs();
    V2Ready::DrawPhases::Phase ph_frame{ready_cpu, V2Ready::PhB_Frame};
    ++work_after_early;
    // Frame generation goes after the display pass's draw, so on leaving this function.
    struct AfterDisplayPass {
        Rasterizer* self = nullptr;
        bool run_frame_gen = false;
        bool display_pass = false;
        ~AfterDisplayPass() {
            if (self) {
                if (run_frame_gen) {
                    self->RecordPendingFrameGeneration();
                    if (self->inf_taa_fsr) {
                        self->inf_taa_fsr->OnDisplayPassDrawn();
                    }
                    // Without the draw pipe stage A is this thread: the frame's phase ends here.
                    if (display_pass && V2JitterShader::Enabled()) {
                        self->EndStageBSceneJitterFrame();
                    } else if (display_pass && !DrawPipe::OnStageB()) {
                        ++self->scene_jitter.phase;
                        self->scene_jitter.copies = 0;
                    }
                }
                if (display_pass) {
                    if (self->upscaler) {
                        self->upscaler->OnDisplayPassEnd();
                    }
                    self->OnFrameStart(/*after_display_pass=*/true);
                }
            }
        }
    } after_display_pass;
    // bbport: the pass copying a finished frame to a display buffer; the previous draw's
    // target is that frame.
    const bool display_pass = regs.color_buffers[0] &&
                              FrameCapture::IsDisplayBuffer(regs.color_buffers[0].Address());
    // BB_VK_GAME_SECONDARIES: the display draw ends the frame (a ready epoch boundary, a
    // profiler frame, the capture's own frame boundary). Those are host state a pass tail
    // recorded into a secondary cannot describe: refuse before any of them runs.
    if (display_pass && scheduler.InSecondary()) {
        scheduler.RefuseSecondary(VkGameSecondaries::AbortReason::PassBegin);
        return;
    }
    // BB_GPU_PROFILE: the display pass is the frame boundary. It used to be NoteFrameStart's
    // job, but that runs only with camera motion (an upscaler), so with BB_UPSCALER=none the
    // profile's slices never rotated and never printed.
    if (display_pass) {
        V2Ready::OnFrameBoundary(*this);
        if (GameVkDirect::Enabled()) {
            GameVkDirect::OnFrameBoundary(scheduler);
            if (GameVkDirect::ReportEnabled()) {
                GameVkDirect::NoteZeroAbFrame();
                static std::atomic<u64> frames{0};
                if ((frames.fetch_add(1, std::memory_order_relaxed) % 120) == 0) {
                    GameVkDirect::Report();
                    GameVkDirect::PrintPrimaryStreamReportIfAny();
                }
            }
        }
        if (auto* profiler = GpuProfiler::Get()) {
            profiler->BeginFrame();
        }
    }
    if (display_pass) {
        const bool want_frame_gen = FastCameraMotionEnabled() || FastInfTaaEnabled() ||
                                    FastInfTaaSceneJitterEnabled();
        if (want_frame_gen) {
            after_display_pass.self = this;
            after_display_pass.run_frame_gen = true;
            after_display_pass.display_pass = true;
        } else if (RasterFrameFlagsEnabled() || SpanAdmitFrameStartEnabled()) {
            after_display_pass.self = this;
            after_display_pass.display_pass = true;
        }
    }
    if (FastCameraMotionEnabled() && regs.color_buffers[0] && display_pass) {
        scene_started = false;
        DumpTracedInputs();
        DumpPassImages('p');
        upscaler->OnDisplayPassStart(regs.color_buffers[0].Address());
        vbao->OnDisplayPass(ctx.cb_descs[0].first);
        camera_motion->OnDisplayPass(ctx.cb_descs[0].first);
        if (upscaler->OnFrameStart()) {
            object_motion->InvalidateHistory();
            camera_motion->InvalidateHistory();
        }
        camera_motion->SetJitter(upscaler->Jitter());
        object_motion->OnFrameStart();
        NoteFrameStart();
        OnFrameStart(/*after_display_pass=*/false);
        static const char* scene_debug = bb_env("BB_SCENE_DEBUG");
        scene_debug_frame = scene_debug && std::remove(scene_debug) == 0;
        scene_targets->debug = scene_debug_frame;
    }
    // bbport: the game's display pass replaced by FSR 1 over the finished frame (inFAMOUS,
    // BB_INF_FSR1=1): the previous draw's target is the frame, the host image is presented.
    // One upscaler at a time: with the generic upscaler on, its (possibly reduced) scene is not
    // the finished frame this path expects, so leave the display pass alone (as the TAA hook).
    if (inf_display_fsr1 && regs.color_buffers[0] && display_pass &&
        !FastUpscalerAccumulating() && !FastUpscalerRasterScaling()) {
        const VideoCore::ImageInfo display_info{regs.color_buffers[0], CbExtent(0)};
        if (inf_display_fsr1->OnDisplayDraw(regs.color_buffers[0].Address(), ctx.cb_descs[0].first,
                                            display_info.pixel_format)) {
            if (!FastCameraMotionEnabled()) {
                NoteFrameStart();
                OnFrameStart(/*after_display_pass=*/false);
            }
            return;
        }
    }
    if (display_pass && !FastCameraMotionEnabled()) {
        NoteFrameStart();
        OnFrameStart(/*after_display_pass=*/false);
    }
    // BB_SKIP_PS=hash[,hash...] (diagnostics): draws with these pixel shaders are left out.
    static const std::vector<u64> skipped_ps = [] {
        std::vector<u64> hashes;
        if (const char* env = bb_env("BB_SKIP_PS")) {
            for (const char* at = env; *at;) {
                char* end = nullptr;
                hashes.push_back(std::strtoull(at, &end, 16));
                at = *end ? end + 1 : end;
            }
        }
        return hashes;
    }();
    if (!skipped_ps.empty()) {
        const auto* ps = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
        if (ps && std::ranges::find(skipped_ps, ps->pgm_hash) != skipped_ps.end()) {
            return;
        }
    }
    if (IsNoopDraw(regs, pipeline)) {
        return;
    }
    // bbport: the key guide icons for the device in use (a change: uploaded before this draw).
    prompts->Update();
    ctx.bind_prepared = used_prepared;
    W().motion_draw = pipeline->GetGraphicsKey().motion_vectors;
    W().motion_geometry = 0;

    // BB_EXP_FINISH_BEFORE_TARGET=addr (experiment, the flicker): the GPU runs everything before
    // a draw into that color target before the draw is recorded.
    static const VAddr finish_target = [] {
        const char* env = bb_env("BB_EXP_FINISH_BEFORE_TARGET");
        return env ? VAddr(std::strtoull(env, nullptr, 16)) : VAddr{0};
    }();
    if (finish_target && Regs().color_buffers[0] &&
        Regs().color_buffers[0].Address() == finish_target) {
        scheduler.Finish();
    }
    // BB_PASS_DUMP_AT=addr (diagnostics): BB_PASS_DUMP's images also before the first draw of a
    // pass into that color target ('q' files).
    static const VAddr dump_at = [] {
        const char* env = bb_env("BB_PASS_DUMP_AT");
        return env ? VAddr(std::strtoull(env, nullptr, 16)) : VAddr{0};
    }();
    if (dump_at && Regs().color_buffers[0] && Regs().color_buffers[0].Address() == dump_at &&
        !scheduler.IsRendering()) {
        const auto* q_ps = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
        std::printf("Pass dump q stages vs %08x ps %08x\n",
                    u32(pipeline->GetStage(Shader::SwStage::Vertex).pgm_hash), u32(q_ps ? q_ps->pgm_hash : 0));
        DumpPassImages('q');
    }
    // BB_EXP_TRANSIT_TARGET=addr (experiment): the target image goes through TransferSrcOptimal
    // before the first draw of a pass into it (what BB_PASS_DUMP_AT does, without the copy).
    static const VAddr transit_target = [] {
        const char* env = bb_env("BB_EXP_TRANSIT_TARGET");
        return env ? VAddr(std::strtoull(env, nullptr, 16)) : VAddr{0};
    }();
    if (transit_target && Regs().color_buffers[0] &&
        Regs().color_buffers[0].Address() == transit_target && !scheduler.IsRendering()) {
        VideoCore::Image* found = nullptr;
        texture_cache.ForEachImageInRegion(transit_target, 1, [&](VideoCore::ImageId, VideoCore::Image& image) {
            if (image.info.guest_address == transit_target) found = &image;
        });
        if (found) {
            runtime.Transit(found, vk::ImageLayout::eTransferSrcOptimal,
                            vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferRead);
            runtime.FlushBarriers();
        }
    }
    // BB_EXP_BARRIER_TARGET=addr (experiment): a full memory barrier before each draw into that
    // color target (its render pass is ended first).
    static const VAddr barrier_target = [] {
        const char* env = bb_env("BB_EXP_BARRIER_TARGET");
        return env ? VAddr(std::strtoull(env, nullptr, 16)) : VAddr{0};
    }();
    if (barrier_target && Regs().color_buffers[0] &&
        Regs().color_buffers[0].Address() == barrier_target) {
        scheduler.EndRendering();
        scheduler.Record([](vk::CommandBuffer cmd) {
            const vk::MemoryBarrier2 all{
                .srcStageMask = vk::PipelineStageFlagBits2::eAllCommands,
                .srcAccessMask = vk::AccessFlagBits2::eMemoryWrite | vk::AccessFlagBits2::eMemoryRead,
                .dstStageMask = vk::PipelineStageFlagBits2::eAllCommands,
                .dstAccessMask = vk::AccessFlagBits2::eMemoryWrite | vk::AccessFlagBits2::eMemoryRead,
            };
            cmd.pipelineBarrier2({.memoryBarrierCount = 1, .pMemoryBarriers = &all});
        });
    }
    const size_t prepared_before = split_verify ? scheduler.CurrentRecordBytes() : 0;
    ph_frame.End();
    V2Ready::DrawPhases::Phase ph_prepare{ready_cpu, V2Ready::PhB_Prepare};
    // The pass light path: the pool cuts on the target registers, so a certified pass resolves
    // its targets once and its Ready draws reuse them (pass_light.h).
    RenderState light_state;
    // The targets whose descriptions this draw resolved itself (the fast pass path copies only
    // the ids): a capture must not take a description that belongs to another image.
    bool light_targets_resolved = false;
    bool light_reused = false;
    {
        PassLight::StatsScope light_targets{PassLight::Stat::Targets};
        light_reused = PassLight::Active() && ReusePassLightState(ctx, light_state, pipeline);
        if (!light_reused) {
            PrepareRenderState(pipeline, ctx);
            light_targets_resolved = !W().fast_pass_hit;
        } else {
            // PrepareRenderState feeds the upscaler's per-draw hints before it resolves targets.
            UpscalerHints::NoteDraw(pipeline->V2Upscale(u32(Shader::SwStage::Vertex)),
                                    pipeline->V2Upscale(u32(Shader::SwStage::Fragment)));
        }
    }
    // BB_VK_GAME_SECONDARIES: resolving the state may have refused the capture (a target change,
    // a publish). Nothing of this draw may reach the dead secondary, and its bindings must not
    // outlive it for the inline replay.
    if (scheduler.SecondaryAborted()) {
        DiscardAbortedDrawBindings(ctx);
        return;
    }
    // BB_SKIP_EMPTY_DRAWS=1 (experiment): a draw without a pixel shader, colour targets or a depth
    // or stencil test writes nothing here (the game's depth decompress and resummarize passes:
    // full-screen, a 16384x16384 area; 1.75 ms a frame on a Steam Deck). Their samples still
    // reach the occlusion count otherwise; skipped, they do not.
    static const bool skip_empty = bb_env_on("BB_SKIP_EMPTY_DRAWS");
    const bool empty_draw =
        !pipeline->GetStages()[u32(Shader::SwStage::Fragment)] && !ctx.db_desc.first &&
        std::ranges::none_of(std::span{ctx.cb_descs}.first(std::bit_width(
                                 pipeline->GetGraphicsKey().mrt_mask)),
                             [](const auto& cb) { return bool(cb.first); });
    // The game's depth decompress passes (DB_RENDER_CONTROL compress disables, resummarize,
    // decompress): Vulkan keeps the depth compression itself, so they are drawn without the depth
    // buffer, i.e. without any output, over a 16384x16384 area: 0.5-1.7 ms a frame of rasterizing
    // on a Steam Deck, more with a reduced preset live. Skipped (BB_KEEP_DECOMPRESS_DRAWS=1: drawn).
    static const bool keep_decompress = bb_env_on("BB_KEEP_DECOMPRESS_DRAWS");
    const auto& render_control = Regs().depth_render_control;
    const bool decompress_pass = render_control.depth_compress_disable ||
                                 render_control.stencil_compress_disable ||
                                 render_control.resummarize_enable || render_control.decompress_enable;
    if (empty_draw && (skip_empty || (decompress_pass && !keep_decompress))) {
        ctx.bind_prepared = nullptr;
        return;
    }
    ph_prepare.End();
    V2Ready::DrawPhases::Phase ph_gate{ready_cpu, V2Ready::PhB_Gate};
    // The Ready gates below may hand this draw to its non-Ready twin: the plain pipeline reads
    // the same state through the old path. BindResources (below) prepares its bindings, so the
    // answer must be taken before it; the swapped pointer is what the record and the draw use.
    const auto use_non_ready_twin = [&]() -> bool {
        const GraphicsPipeline* fb = pipeline->NonReadyFallback();
        if (fb == nullptr && !DrawPipe::OnStageB() && !DrawPipe::InPassWorker()) {
            fb = pipeline_cache.GetOrBuildNonReadyFallback(pipeline, {}, false);
        }
        if (fb == nullptr) {
            return false;
        }
        pipeline = fb;
        ready_cpu.publish = false;
        used_prepared = nullptr;
        ctx.bind_prepared = nullptr;
        W().motion_draw = pipeline->GetGraphicsKey().motion_vectors;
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
        return true;
    };
    // Ready's table contains native views. Preserve Ready publication outside the part of
    // the frame that needs proxy sampling, including for a newly compiled native pipeline.
    // Under BB_READY_SELECTIVE_PROXY (default 1), <5-MRT scene draws stay on Ready unless
    // GateReadyIndex observes a sampled image marked as a SceneTargets proxy.
    bool reject_scene_proxy = false;
    if (!PrepareNativeReadyImages(*pipeline)) {
        if (SelectiveReadyProxyEnabled() && InOrder() && D1GbufferProxiesEnabled() &&
            ScenePassUsesProxies(*pipeline)) {
            reject_scene_proxy = true;
        } else {
            V2Ready::NoteRecordFallback();
            if (!use_non_ready_twin()) {
                scheduler.RefuseSecondary(VkGameSecondaries::AbortReason::NonReady);
                DiscardAbortedDrawBindings(ctx);
                SkipCensus::NoteDraw(SkipCensus::Site::NoPipeline, SkipCensus::Reason::AsyncPending);
                return;
            }
        }
    }
    // Avoid mutating V2Ready::shadow_images (and bumping global image_rebind_gen twice per frame)
    // when the single display pass redirects ui_color to the upscaled ui_image.
    static const bool display_redirect_no_rebind =
        !bb_env_off("BB_DISPLAY_REDIRECT_NO_REBIND_BUMP");
    if (display_redirect_no_rebind && pipeline->UsesReady() && display_pass &&
        upscaler != nullptr && upscaler->DisplayRedirectActive()) {
        (void)use_non_ready_twin();
    }
    // The light path's pass certified this draw (pass_light.h): its admission, publication and
    // mip-bias state were checked just before the record, and the capture says the pass began.
    if (pipeline->UsesReady() && !PassLight::Active()) {
        if (V2Ready::Available()) {
            // The scene mip bias is upscaler state that RecordAllowed reads to keep a G-buffer
            // Ready draw off the Ready path while the bias is active. PreparePass used to be its
            // only updater, and BB_V2_READY_B_SKIP_IDLE may skip it for a whole frame: refresh it
            // where it decides this draw (review 4.2).
            if (pipeline->UsesReadyImages() &&
                std::popcount(pipeline->GetGraphicsKey().mrt_mask & 0xffu) >= 5) {
                UpdateReadyMipBias();
            }
            static const bool gate_defer = bb_env_int("BB_V2_READY_B_GATE_DEFER", 1) != 0;
            const bool epoch = V2Ready::NeedsEpochSync();
            const bool pending = V2Ready::HasPendingWork();
            // What this draw must have published before its own BindResources: the tables its
            // pipeline requires (RecordAllowed's ready_req_seq) and an epoch the pipeline's
            // snapshot matches. Everything else (barriers, entries of later draws, modified
            // targets, page-table copies made by bind/vertex) is published by the dynamic-state
            // PreparePass in BeginDraw, which runs before this draw is recorded.
            // GateReadyIndex copies indices before BeginDraw. Publish proxy writes first.
            const bool proxy_write = scene_targets &&
                                     ReadyProxyViewsEnabled(instance.IsIntegrated()) &&
                                     scene_targets->Reduced() && pipeline->UsesReadyImages() &&
                                     V2Ready::HasWrittenTargets();
            const bool need = proxy_write || epoch || (pending && (!gate_defer ||
                                                     !V2Ready::IsPublishedSeqCovered(ready_req_seq)));
            if (need) {
                const bool ended = scheduler.IsRendering();
                if (ended) {
                    scheduler.EndRendering();
                }
                if (V2Ready::PrepareCountersEnabled()) {
                    u32 reasons = 0;
                    if (pending) {
                        reasons |= V2Ready::CallPending;
                    }
                    if (epoch) {
                        reasons |= V2Ready::CallEpoch;
                    }
                    V2Ready::NotePrepareCall(V2Ready::PrepareSite::Gate, reasons,
                                             V2Ready::PendingWorkMask(), ended);
                }
                V2Ready::PreparePass(*this);
            }
        }
        std::string_view bine_record_reason;
        const bool ok = V2Ready::Available() &&
                        V2Ready::RecordAllowed(*pipeline, ready_inv_epoch, ready_req_seq,
                                               &bine_record_reason);
        if (!ok) {
            V2ReadyCensus::NoteRecordFallback(bine_record_reason);
            if (use_non_ready_twin()) {
                V2Ready::NoteRecordFallback();
            }
        }
    }
    // BB_V2_READY_TSHARP_INDEX: the push block's T#/S# entries must still be the mirror's
    // answer. NoteImageDeleted and an epoch reset clear the mirror and the GPU entries without
    // an epoch change; a matched sharp left at ReadyNoIndex would send the shader to the GPU
    // hash lookup that was cleared with it (verify miss). The gate walks the descriptors here,
    // in the prepare phase, and parks the block for the record phase; a miss takes the plain
    // twin before BindResources prepares this draw's bindings.
    // BB_V2_GPU_FLAT_PREP: the pass recorder already prepared this draw and dispatched its row
    // in a batch before the pass opened. A row dispatched under a table epoch the GPU no longer
    // holds is stale: fall back to the ordinary gate (which prepares a fresh row or a host row)
    // instead of letting the shader use indices resolved against the old tables.
    const bool pre_gpu = !reject_scene_proxy && pre_dispatched != nullptr &&
                         pre_dispatched->enabled && pre_dispatched->gpu && pipeline->UsesReady() &&
                         pre_dispatched->table_epoch == Vulkan::V2Ready::PublishedEpoch();
    ctx.gpu_prep = {};
    if (pre_gpu) {
        ctx.gpu_prep = *pre_dispatched;
        // No gate walk here: in production the compute shader resolved the row's T#/S#, and the
        // record phase must not repeat the CPU descent. Verify still answers its own question
        // from the CPU inside RecordReadyBindings, against the reference row built before the
        // batch dispatch; the packet's admission block is kept for it when still current.
        ctx.ready_flat_row = {};
        ctx.ready_aux_index = {};
    } else if (pipeline->UsesReady() && !GateReadyIndex(*pipeline, ctx, reject_scene_proxy)) {
        V2ReadyCensus::NoteRecordFallback(reject_scene_proxy ? "scene_proxy" : "index_missing");
        if (use_non_ready_twin()) {
            V2Ready::NoteRecordFallback();
        }
    }
    // BB_VK_GAME_SECONDARIES: a capture holds only Ready draws. A draw that fell back to its
    // non-Ready twin (or never had the snapshot/vertex pull) would record commands whose
    // descriptors the secondary's own state does not describe; the pass is replayed inline.
    if (scheduler.InSecondary() && (!pipeline->UsesReady() || !pipeline->VertexPulled())) {
        scheduler.RefuseSecondary(VkGameSecondaries::AbortReason::NonReady);
        DiscardAbortedDrawBindings(ctx);
        return;
    }
    NoteUpscalerDraw(pipeline, ctx);
    ph_gate.End();
    V2Ready::DrawPhases::Phase ph_bind{ready_cpu, V2Ready::PhB_Bind};    const PreparedDraw* draw_prepared = ctx.bind_prepared;
    // bbport: vertex and index buffers are resolved while the helper binds textures (their
    // commands are recorded after BeginRendering, as before).
    ctx.draw_inputs = {pipeline, draw_prepared, index_offset, is_indexed, true, false};
    read_draw = {pipeline, index_offset, is_indexed};
    ui_trace_draw = {index_offset, is_indexed};
    // The frame debugger's key must describe this draw only: ResolveVertexBuffers leaves these
    // alone when a draw has no vertex bindings, and a non-indexed draw would inherit the index
    // address of the previous one.
    ctx.census_guest_vertices = 0;
    ctx.census_guest_index = 0;
    // Without the draw pipe, this thread packs and records the draw: pick the pass's jitter
    // before its constants are copied. With it, PostDraw did so on stage A.
    if (V2JitterShader::Enabled()) {
        if (InOrder()) {
            UpdateStageBSceneJitter(pipeline);
        }
    } else if (!DrawPipe::OnStageB()) {
        UpdateJitterPass(pipeline);
    }
    phase(2);
    const bool bound = BindResources(pipeline, ctx);
    if (split_verify && scheduler.CurrentRecordBytes() != prepared_before) {
        split_prepare_records.fetch_add(1, std::memory_order_relaxed);
    }
    ctx.bind_prepared = nullptr; // indirect draws and dispatches bind without prepared sharps
    bool inputs_resolved = ctx.draw_inputs.resolved;
    ctx.draw_inputs.pending = false;
    if (!bound) {
        DiscardAbortedDrawBindings(ctx);
        return;
    }
    if (scheduler.SecondaryAborted()) {
        // Binding refused the capture (a target change, a transfer): nothing more goes in.
        DiscardAbortedDrawBindings(ctx);
        return;
    }
    ph_bind.End();
    V2Ready::DrawPhases::Phase ph_begin{ready_cpu, V2Ready::PhB_Begin};
    // bbport frame debugger: hide this draw, or isolate one. A display pass always goes through:
    // skipping it would leave the presented image unchanged. The key is computed only while a
    // capture or a filter is on (`WantsDraws` is two relaxed loads otherwise).
    u64 debug_key = 0;
    if (FrameCapture::WantsDraws()) {
        const auto [debug_vertex, debug_instance] = GetDrawOffsets(
            regs, pipeline->GetStage(Shader::SwStage::Vertex), pipeline->GetFetchShader());
        debug_key = FrameDebugKey(pipeline, ctx, is_indexed, index_offset, regs.num_indices,
                                  regs.num_instances.NumInstances(), debug_vertex, debug_instance);
        if (!display_pass && FrameCapture::ShouldSkip(debug_key)) {
            read_draw = {};
            ResetBindings(false, ctx);
            scheduler.KickRecording();
            return;
        }
    }
    // bbport: FSR 3 in place of inFAMOUS's own TAA resolve (BB_INF_TAA_FSR=1). The compute
    // dispatch lands where the guest draw would; its colour and depth are already bound.
    // One temporal upscaler at a time: with the generic upscaler on, its (possibly reduced)
    // scene is not the input this module expects, so leave the game's resolve alone.
    if (FastInfTaaEnabled() && !FastUpscalerAccumulating() && !FastUpscalerRasterScaling() &&
        std::popcount(pipeline->GetGraphicsKey().mrt_mask) == 1 && !ctx.db_desc.first) {
        const auto* ps = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
        // The phase its packet carried on stage A: the scene draws of this frame had the same,
        // and so did the camera copies (the count says whether any were actually shifted).
        const bool stage_b_jitter = V2JitterShader::Enabled();
        const u32 jitter_phase = stage_b_jitter
                                     ? b_scene_jitter.phase
                                     : (DrawPipe::OnStageB() ? W().packet_jitter_phase : scene_jitter.phase);
        const u32 jitter_copies = stage_b_jitter
                                      ? b_scene_jitter.shifted_draws
                                      : (DrawPipe::OnStageB() ? W().packet_jitter_copies
                                                              : scene_jitter.copies);
        const std::array<float, 2> game_jitter = stage_b_jitter
                                                     ? b_scene_jitter.game_offset
                                                     : (DrawPipe::OnStageB() ? W().packet_game_jitter
                                                                             : scene_jitter.game_offset);
        // BB_PASS_DUMP=scene-color0,scene-depth: at the display pass the game may already have
        // cleared or reused the scene targets (the native TAA resolve in modes 3/4 does not keep
        // the depth alive the way the FSR replacement does). The TAA resolve draw still has them.
        if (ps && inf_taa_fsr->IsTaaResolve(ps->pgm_hash)) {
            static const bool log_jitter = bb_env_on("BB_INF_JITTER_LOG_TARGETS");
            static u64 logged_frame = ~0ull;
            const u64 frame = BbStats::gpu_frames.load(std::memory_order_relaxed);
            if (log_jitter && frame != logged_frame) {
                logged_frame = frame;
                std::printf("Inf jitter: copies %u packet %u phase %u\n", scene_jitter.copies,
                            jitter_copies, jitter_phase);
            }
            DumpPassImages('t');
        }
        if (ps && inf_taa_fsr->OnTaaDraw(ps->pgm_hash, ctx.cb_descs[0].first, ctx.bound_images,
                                         jitter_phase, jitter_copies, game_jitter)) {
            RefreshFrameFastFlags();
            ctx.bind_prepared = nullptr;
            ctx.draw_inputs = {};
            read_draw = {};
            ResetBindings(false, ctx);
            scheduler.KickRecording();
            return;
        }
        RefreshFrameFastFlags();
    }
    // BB_EXP_EXTRA_BREAKS=N (experiment): the render pass ended before every Nth draw, to measure
    // what a break costs.
    static const u32 extra_breaks = [] {
        const char* env = bb_env("BB_EXP_EXTRA_BREAKS");
        return env ? u32(std::strtoul(env, nullptr, 10)) : 0u;
    }();
    // Experiment bit 256: a break before every 10th draw, switched while the game runs.
    const u32 every = BbToggle::Experiment(256) ? 10u : extra_breaks;
    if (every) {
        static u32 draws = 0;
        if (++draws % every == 0) {
            scheduler.EndRendering();
        }
    }
    ++work_total;
    phase(4);
    // A light draw that binds one of the pass's own targets (or a target the cache wants rebound)
    // needs the ordinary beginning: only BindColorAttachments picks the feedback layout and
    // transitions the image, and a pass reopened with the captured layout would not match it.
    if (light_reused && PassLight::TargetsNeedOrdinaryBegin(texture_cache)) {
        light_reused = false;
    }
    RenderState begun_state;
    {
        PassLight::StatsScope light_targets{PassLight::Stat::Targets};
        if (light_reused && scheduler.IsRenderingWith(light_state)) {
            begun_state = light_state;
        } else {
            if (!light_targets_resolved) {
                // This draw had reused the pass (or the pass ended between the reuse and here): its
                // targets were not resolved by it. Do what the ordinary path does before beginning.
                PrepareRenderState(pipeline, ctx);
                light_targets_resolved = !W().fast_pass_hit;
            }
            begun_state = BeginRendering(pipeline, ctx);
            if (((__atomic_load_n(&frame_fast_flags_, __ATOMIC_RELAXED) &
                  kRasterFastInfTaaActive) != 0u &&
                 inf_taa_fsr != nullptr && !inf_taa_fsr->Active()) ||
                (FastUpscalerRasterScaling() != (upscaler != nullptr && upscaler->RasterScaling()))) {
                RefreshFrameFastFlags();
            }
            // BB_VK_GAME_SECONDARIES: the pass beginning refused the capture (its targets belong
            // to the primary). Nothing after it (a pass cut, a light capture, an index/vertex
            // resolve, ScaleToTarget) may run for a draw that is dropped, and the replay must
            // find the host state as the captured draws did not touch it.
            if (scheduler.SecondaryAborted()) {
                DiscardAbortedDrawBindings(ctx);
                return;
            }
            CutPendingPassBefore(begun_state);
            // The first draw of a pool pass with the light path on remembers the state the Ready
            // draws after it will reuse (one capture a pass, pass_light.h).
            if (!light_reused && PassLight::NeedCapture()) {
                (void)CapturePassLightState(begun_state, ctx, pipeline, light_targets_resolved);
            }
        }
    }
    const auto& state = begun_state;
    ph_begin.End();
    V2Ready::DrawPhases::Phase ph_vertex{ready_cpu, V2Ready::PhB_Vertex};
    // BB_V2_READY_B_COUNTERS: the vertex sub-phases cost nothing in the normal build.
    V2Ready::DrawPhases* const vtx_cpu =
        V2Ready::PrepareCountersEnabled() ? &ready_cpu : nullptr;
    static const bool vertex_trim = bb_env_int("BB_V2_READY_B_VERTEX_TRIM", 1) != 0;

    // BB_V2_READY_VERTEX_PULL: the vertex module loads its attributes itself; no vertex buffer
    // is resolved, bound or noted for this draw.
    const bool vertex_pulled = pipeline->VertexPulled();
    if (vertex_pulled) {
        ctx.vertex_binds.num_buffers = 0;
        if (!vertex_trim || VertexInPlaceDiag()) {
            // Only the in-place diagnostic reads the list; a pulled draw binds no streams, so
            // without the diagnostic a leftover of the thread's previous draw is not needed.
            W().in_place_streams.clear();
        }
        if (is_indexed && !inputs_resolved) {
            V2Ready::DrawPhases::Phase vtx{vtx_cpu, V2Ready::PhB_VertexIndex};
            PassLight::StatsScope light_index{PassLight::Stat::Index};
            ResolveIndexBuffer(index_offset, ctx);
        }
    } else if (!inputs_resolved) {
        {
            PassLight::StatsScope light_vertex{PassLight::Stat::Vertex};
            ResolveVertexBuffers(pipeline, draw_prepared, ctx);
        }
        if (is_indexed) {
            V2Ready::DrawPhases::Phase vtx{vtx_cpu, V2Ready::PhB_VertexIndex};
            PassLight::StatsScope light_index{PassLight::Stat::Index};
            ResolveIndexBuffer(index_offset, ctx);
        }
    }
    // BB_VK_GAME_SECONDARIES: resolving the index range refused the capture (housekeeping
    // pending, no read-only answer). The range's bindings belong to the inline replay.
    if (scheduler.SecondaryAborted()) {
        DiscardAbortedDrawBindings(ctx);
        return;
    }
    phase(8);
    read_draw = {};
    ctx.emit_index_offset = ~0ull;
    u32 draw_first_index = 0;
    if (is_indexed && IndexRebaseEnabled() && !FastFrameCaptureActive()) {
        const u32 elem_bytes = (ctx.index_bind.type == vk::IndexType::eUint16) ? 2u : 4u;
        if ((ctx.index_bind.offset & (elem_bytes - 1u)) == 0) {
            const u64 base_idx = ctx.index_bind.offset / elem_bytes;
            if (base_idx + static_cast<u64>(regs.num_indices) <= 0x7fffffffull) {
                draw_first_index = static_cast<u32>(base_idx);
                ctx.emit_index_offset = 0;
            }
        }
    }
    const auto& fetch_shader = pipeline->GetFetchShader();
    const auto& vs_info = pipeline->GetStage(Shader::SwStage::Vertex);
    const auto [vertex_offset, instance_offset] = GetDrawOffsets(regs, vs_info, fetch_shader);
    u32 first_vertex = vertex_offset;
    if (instance.IsVertexInputDynamicState() && pipeline->CanRebaseFirstVertex()) {
        auto& vb = ctx.vertex_binds;
        const u32 n_bufs = vb.num_buffers;
        std::span<vk::Buffer> bufs{vb.host_buffers.data(), n_bufs};
        std::span<vk::DeviceSize> offs{vb.host_offsets.data(), n_bufs};
        std::span<vk::DeviceSize> szs{vb.host_sizes.data(), n_bufs};
        const std::span<const vk::DeviceSize> strides{vb.host_strides.data(), n_bufs};
        first_vertex += MultiDrawVertexRebase(
            bufs, offs, szs, strides, std::span{vb.bindings.data(), vb.bindings.size()},
            first_vertex);
    }
    if (vertex_pulled) {
        V2VertexPull::NoteDraw();
        V2Ready::DrawPhases::Phase vtx{vtx_cpu, V2Ready::PhB_VertexInput};
        PassLight::StatsScope light_vertex{PassLight::Stat::Vertex};
        V2VertexPull::EnsureVertexInput(scheduler, instance.IsVertexInputDynamicState());
    } else {
        PassLight::StatsScope light_vertex{PassLight::Stat::Vertex};
        EmitVertexBuffers(ctx);
    }
    if (is_indexed) {
        V2Ready::DrawPhases::Phase vtx{vtx_cpu, V2Ready::PhB_VertexEmit};
        PassLight::StatsScope light_index{PassLight::Stat::Index};
        EmitIndexBuffer(ctx);
    }
    if (VertexInPlaceDiag() && !W().in_place_streams.empty()) {
        NoteInPlaceVertexReads(pipeline, is_indexed, index_offset);
    }
    ph_vertex.End();
    V2Ready::DrawPhases::Phase ph_dynamic{ready_cpu, V2Ready::PhB_Dynamic};

    if (ctx.needs_barrier) {
        runtime.FlushBarriers();
        V2SetSkip::Invalidate();
        // BB_VK_GAME_SECONDARIES: the barrier refused the capture before spending the runtime's
        // host-side access state; the inline replay records it again.
        if (scheduler.SecondaryAborted()) {
            DiscardAbortedDrawBindings(ctx);
            return;
        }
    }

    ScaleToTarget(pipeline, ctx);
    if (W().motion_draw && W().motion_geometry) {
        PrepareMotion(pipeline, ctx, is_indexed, index_offset);
    }
    // BB_TRACE_SHADER with BB_GPU_PROFILE: a mark before the traced vertex shader's draws too.
    if (auto* profiler = GpuProfiler::Get()) {
        static const char* traced = bb_env("BB_TRACE_SHADER");
        const u64 vs_hash = pipeline->GetStage(Shader::SwStage::Vertex).pgm_hash;
        if (traced && std::strtoull(traced, nullptr, 16) == vs_hash) {
            profiler->Mark(vs_hash ^ 0xBEF0'0000ull, [&] {
                return fmt::format("the draw of vs {:016x} (from before its pass begins)", vs_hash);
            });
        }
    }
    // Geometry drawn with the scene depth is jittered, full-screen passes are not (a shifted
    // full-screen quad leaves an edge column unwritten).
    // BB_TRACE_GPU_INPUTS=vs hash (diagnostics, the flicker): the buffer ranges this draw reads
    // (descriptors and vertex streams), copied by the GPU at the next display pass (DumpPassImages).
    if (static const u64 trace_inputs = [] {
            const char* env = bb_env("BB_TRACE_GPU_INPUTS");
            return env ? std::strtoull(env, nullptr, 16) : 0ull;
        }();
        trace_inputs && pipeline->GetStage(Shader::SwStage::Vertex).pgm_hash == trace_inputs) {
        traced_inputs.clear();
        for (const auto& info : ctx.buffer_infos) {
            if (info.buffer && info.range != VK_WHOLE_SIZE && info.range <= 65536) {
                traced_inputs.push_back({info.buffer, info.offset, info.range});
            }
        }
        for (u32 i = 0; i < ctx.vertex_binds.num_buffers; ++i) {
            if (ctx.vertex_binds.host_buffers[i] && ctx.vertex_binds.host_sizes[i] <= 65536) {
                traced_inputs.push_back({ctx.vertex_binds.host_buffers[i], ctx.vertex_binds.host_offsets[i],
                                         ctx.vertex_binds.host_sizes[i]});
            }
        }
        traced_inputs_frame = BbStats::gpu_frames.load(std::memory_order_relaxed);
    }
    const bool census_pass_begins =
        FastDrawCensusEnabled() && scheduler.WillBeginRendering(state);
    const u32 num_indices = regs.num_indices;
    const u32 num_instances = regs.num_instances.NumInstances();
    const u32 first_instance = instance_offset;
    if (scheduler.SecondaryAborted()) {
        // A prepare step above (a ready publish, a copy) refused the capture.
        DiscardAbortedDrawBindings(ctx);
        return;
    }
    // BB_GAME_VK_DIRECT=verify: the draw the walk reaches must select the pipeline the recorded
    // entry named and carry the same base offsets; the register delta alone cannot see either.
    if (GameVkDirect::VerifyMode() &&
        !(GameVkDirect::ZeroIndexEnabled() && num_indices == 0)) {
        GameVkDirect::VerifyPipeline(*pipeline, vertex_offset, instance_offset, index_offset);
    }
    BeginDraw(pipeline, state, is_indexed,
              regs.num_indices > 6 || regs.num_instances.NumInstances() > 1, ctx,
              pre_dispatched);
    // BB_VK_GAME_SECONDARIES: the bind that BeginDraw records can itself refuse the capture (an
    // indirect argument guard, an ordered task). The census and the draw below belong to a live
    // capture only; a dropped draw must leave the bindings to the inline replay.
    if (scheduler.SecondaryAborted()) {
        DiscardAbortedDrawBindings(ctx);
        return;
    }
    // BB_GAME_VK_DIRECT: the game's own GX threads find the Ready pipeline and the pass
    // environment here. Both are the values the draw was prepared and recorded with: the
    // handle (and the key the directory names) and the pass constants, sets and table epoch.
    if (GameVkDirect::Enabled() && GameVkDirect::ReportEnabled() && !pipeline->UsesReady() &&
        V2ReadyCensus::Enabled()) {
        GameVkDirect::NoteNonReadyDetail(*pipeline, u32(regs.primitive_type));
    }
    if (GameVkDirect::Enabled() && pipeline->UsesReady()) {
        // The drawn pipeline keeps the hardware vertex fetch; the catalog publishes its pulled
        // twin (a full selection cached per pipeline), because a recorded secondary binds no
        // vertex buffers. A draw whose fetch cannot be pulled publishes as it is. The drawn
        // handle goes along: verify's walk draws this pipeline, not the twin.
        //
        // A stage B worker only publishes: the twin's full selection would use the cache's
        // single-call selection state, which belongs to the GPU thread. The catalog is not
        // supported together with the draw pipe (Rasterizer::DrawPipeWanted turns stage B off
        // under BB_GAME_VK_DIRECT), so there the drawn pipeline is the publication.
        const bool hw_vfetch =
            GameVkDirect::HwVfetchEnabled() && instance.IsVertexInputDynamicState();
        const GraphicsPipeline* const catalog =
            (hw_vfetch || DrawPipe::OnStageB()) ? pipeline : pipeline_cache.CatalogTwin(pipeline);
        if (catalog != nullptr) {
            GameVkDirect::NotePublishPipeline(*catalog, *catalog, regs, pipeline->Handle());
            static const bool skip_sync_pulled_twin =
                !bb_env_off("BB_GPL_NO_SYNC_PULLED_TWIN") && bb_gpl_precompile_enabled();
            if (hw_vfetch && !DrawPipe::OnStageB() && !skip_sync_pulled_twin &&
                GameVkDirect::NeedsPulledTwin(*pipeline, regs)) {
                if (const GraphicsPipeline* const twin = pipeline_cache.CatalogTwin(pipeline);
                    twin != nullptr) {
                    GameVkDirect::AttachPulledTwin(*pipeline, *twin, regs);
                }
            }
        }
        // Only a scene pass reads the jitter buffer; every other pass must hold the zero the
        // inline pass start would write there, not the last scene value still kept above.
        PublishGameVkDrawEnv(ctx);
    }
    ph_dynamic.End();
    V2Ready::DrawPhases::Phase ph_census{ready_cpu, V2Ready::PhB_Census};

    if (FastDrawCensusEnabled()) {
        NoteDrawCensus(pipeline, state, census_pass_begins, is_indexed, vertex_offset,
                       instance_offset, ctx);
    }
    if (V2Series::CensusEnabled()) {
        NoteV2SeriesCensus(pipeline, scheduler.WillBeginRendering(state), ctx);
    }
    ph_census.End();
    V2Ready::DrawPhases::Phase ph_draw{ready_cpu, V2Ready::PhB_Draw};

    // The handle is taken where the draw is recorded: a deferred compile may still run.
    const Pipeline* const pipe = pipeline;
    // BB_TRACE_PIPELINE=vs hash (diagnostics, the flicker): its pipeline handle and push data,
    // printed when they differ from its previous draw.
    if (static const u64 traced_pipeline = [] {
            const char* env = bb_env("BB_TRACE_PIPELINE");
            return env ? std::strtoull(env, nullptr, 16) : 0ull;
        }();
        traced_pipeline && vs_info.pgm_hash == traced_pipeline) {
        static VkPipeline last_handle{};
        static std::array<float, 4> last_push{};
        const std::array<float, 4> push{ctx.push_data.xscale, ctx.push_data.xoffset, ctx.push_data.yscale,
                                        ctx.push_data.yoffset};
        static u32 prints = 0;
        const vk::Pipeline handle = pipeline->Handle();
        if ((VkPipeline(handle) != last_handle || push != last_push) && prints++ < 2000) {
            std::printf("Pipeline trace: gpu frame %llu vs %016llx handle %p push %g %g %g %g "
                        "clipoff %d vte %#x\n",
                        (unsigned long long)BbStats::gpu_frames.load(std::memory_order_relaxed),
                        (unsigned long long)vs_info.pgm_hash, (void*)VkPipeline(handle), push[0],
                        push[1], push[2], push[3], int(regs.IsClipDisabled()),
                        std::bit_cast<u32>(regs.viewport_control));
            last_handle = handle;
            last_push = push;
        }
    }
    const auto* ps_info = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
    const u64 check_vs = vs_info.pgm_hash, check_ps = ps_info ? ps_info->pgm_hash : 0;
    // BB_GPU_PROFILE=1 with BB_GPU_PROFILE_DRAWS=1: a timestamp before each draw labelled by its
    // shaders (the profile lists the dearest draws by shader pair).
    bool gpu_profile_per_draw = false;
    if (auto* profiler = GpuProfiler::Get()) {
        static const bool per_draw = bb_env_on("BB_GPU_PROFILE_DRAWS");
        if (per_draw) {
            gpu_profile_per_draw = true;
            // BB_GPU_PROFILE_DRAWS: the Ready and plain variants of a program are separate
            // labels, so the profile compares their cost per draw.
            const bool ready_draw = pipeline->UsesReady();
            const u64 key = (check_vs * 0x9E3779B97F4A7C15ull) ^ (check_ps + 0x1234567ull) ^
                            (ready_draw ? 0x8000'0000'0000'0000ull : 0ull);
            profiler->MarkInPass(key, [&] {
                return fmt::format("draw vs {:016x} ps {:016x} {}", check_vs, check_ps,
                                   ready_draw ? "ready" : "plain");
            });
        }
    }
    if (!Breadcrumbs::DrawCrumbsEnabled() && !DynCheck::Enabled() &&
        !FastFrameCaptureActive() && !gpu_profile_per_draw) {
        MultiDrawEmitDraw(scheduler, instance, pipe, is_indexed, num_indices, num_instances,
                          draw_first_index, first_vertex, first_instance, ctx.table_row);
    } else {
        // BB_V2_TABLE_DRAW_ID: this path records its own draw, so it names the series' base row
        // here (the merged path does it in MultiDrawEmitDraw).
        MultiDrawEnsureTableRow(scheduler, *pipe, ctx.table_row);
        Breadcrumbs::Crumb crumb{
            .kind = is_indexed ? Breadcrumbs::Kind::DrawIndexed : Breadcrumbs::Kind::Draw,
            .hash = {vs_info.pgm_hash, ps_info ? ps_info->pgm_hash : 0},
            .program = {vs_info.ProgramBase(), ps_info ? ps_info->ProgramBase() : 0},
            .count = {num_indices, num_instances, 0},
        };
        // On NVIDIA by default (its hangs give no fault address): it costs the recording thread a
        // few T# and V# reads a draw. BB_BREADCRUMB_READS=1 / 0: on / off everywhere.
        static const bool crumb_reads = [&] {
            const char* env = bb_env("BB_BREADCRUMB_READS");
            return env ? env[0] == '1' : instance.GetVendorID() == 0x10de;
        }();
        if (crumb_reads && Breadcrumbs::DrawCrumbsEnabled()) {
            NoteCrumbReads(crumb, pipeline, regs, is_indexed, index_offset);
        }
        const Scissors check_scissors =
            DynCheck::Enabled() ? scheduler.GetDynamicState().CurrentScissors() : Scissors{};
        const Viewports check_viewports =
            DynCheck::Enabled() ? scheduler.GetDynamicState().CurrentViewports() : Viewports{};
        if (Breadcrumbs::DrawCrumbsEnabled()) {
            scheduler.RecordCrumb(crumb, [=](vk::CommandBuffer cmdbuf) {
                const vk::Pipeline handle = pipe->Handle();
                if (!handle) {
                    return;
                }
                cmdbuf.bindPipeline(vk::PipelineBindPoint::eGraphics, handle);
                if (DynCheck::Enabled()) {
                    DynCheck::Draw(cmdbuf, check_viewports, check_scissors, check_vs, check_ps);
                }
                if (is_indexed) {
                    cmdbuf.drawIndexed(num_indices, num_instances, draw_first_index,
                                       s32(first_vertex), first_instance);
                } else {
                    cmdbuf.draw(num_indices, num_instances, first_vertex, first_instance);
                }
            });
        } else {
            scheduler.Record([=](vk::CommandBuffer cmdbuf) {
                const vk::Pipeline handle = pipe->Handle();
                if (!handle) {
                    return;
                }
                cmdbuf.bindPipeline(vk::PipelineBindPoint::eGraphics, handle);
                if (DynCheck::Enabled()) {
                    DynCheck::Draw(cmdbuf, check_viewports, check_scissors, check_vs, check_ps);
                }
                if (is_indexed) {
                    cmdbuf.drawIndexed(num_indices, num_instances, draw_first_index,
                                       s32(first_vertex), first_instance);
                } else {
                    cmdbuf.draw(num_indices, num_instances, first_vertex, first_instance);
                }
            });
        }
        scheduler.InvalidatePassDedup();
    }
    // BB_TRACE_SHADER with BB_GPU_PROFILE: a mark right after the traced vertex shader's draws,
    // so the profile splits their pass into the draw and what follows it unlabeled.
    if (auto* profiler = GpuProfiler::Get()) {
        static const char* traced = bb_env("BB_TRACE_SHADER");
        if (traced && std::strtoull(traced, nullptr, 16) == vs_info.pgm_hash) {
            profiler->Mark(vs_info.pgm_hash ^ 0xAF7E'0000ull, [&] {
                return fmt::format("after the draw of vs {:016x}", vs_info.pgm_hash);
            });
        }
    }
    // bbport: the game's AO is drawn (either path); VBAO overwrites its target (docs/vbao.md).
    ph_draw.End();
    V2Ready::DrawPhases::Phase ph_post{ready_cpu, V2Ready::PhB_Post};
    if (ps_info && Vbao::AoShader(ps_info->pgm_hash)) {
        // The G-buffer normals the game's SSAO reads (its texture 1): the normal-map detail.
        // On the V2 Ready path, TryReadySelection() does not refresh FlatUserData(), so reading
        // res.GetSharp(*ps_info) can return a stale T# pointing at a freed or unrelated texture
        // (GPUVM TCP fault in pass vbao). Resolve texture 1 live from ps_info->UserData().
        VideoCore::ImageId normals{};
        const bool ready_normals_fix = BB_ENV_CACHED_BOOL("BB_VBAO_READY_NORMALS_FIX", true);
        if (ready_normals_fix && pipeline->UsesReady()) {
            const auto descs = pipeline->V2Descriptors(u32(Shader::SwStage::Fragment));
            const auto ud = ps_info->UserData();
            u32 sampled_idx = 0;
            for (const auto& desc : descs) {
                if (desc.kind != ShaderV2::DescriptorKind::SampledImage) {
                    continue;
                }
                if (sampled_idx++ != 1u) {
                    continue;
                }
                std::array<u32, 8> dwords{};
                if (V2BindTables::Resolve(desc, ud, dwords)) {
                    Gcn::Image sharp{};
                    static_assert(sizeof(sharp) == sizeof(dwords));
                    std::memcpy(&sharp, dwords.data(), sizeof(sharp));
                    if (sharp.Valid() && memory->IsValidGpuMapping(sharp.Address(), 0)) {
                        Shader::ImageResource dummy_res{};
                        dummy_res.is_depth = false;
                        dummy_res.is_written = false;
                        dummy_res.is_array = false;
                        const auto& entry = CachedImageDescEntry(sharp, dummy_res);
                        if (texture_cache.HoldsRangeGeneration(entry.found_generation,
                                                               entry.desc.info.guest_address,
                                                               entry.desc.info.guest_size)) {
                            normals = entry.found_id;
                        }
                    }
                }
                break;
            }
        } else if (ps_info->images.size() > 1) {
            const auto& res = ps_info->images[1];
            const auto sharp = res.GetSharp(*ps_info);
            if (!ready_normals_fix ||
                (sharp.Valid() && memory->IsValidGpuMapping(sharp.Address(), 0))) {
                const auto& entry = CachedImageDescEntry(sharp, res);
                if (texture_cache.HoldsRangeGeneration(entry.found_generation,
                                                       entry.desc.info.guest_address,
                                                       entry.desc.info.guest_size)) {
                    normals = entry.found_id;
                }
            }
        }
        vbao->OnAoPass(ctx.cb_descs[0].first, normals, FastUpscalerAccumulating());
    }
    if (FastFrameCaptureActive()) {
        const auto* ps = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
        // The frame picker replays the draw with the game's depth (EQUAL, no write): a fragment
        // owns the pixel only if its depth equals what the real draw left there, so a pass with
        // the depth test off (post, HUD) cannot win and a surface hidden behind another fails.
        // The depth write is not required (a prepass may have written it and the colour pass tests
        // without writing); a draw whose visible fragments do not match the stored depth (drawn
        // before it was written) gets no ID. The ID target is 1080p and single sampled like the
        // picked pass (the replay shares its depth attachment). Display-buffer passes are kept:
        // Bloodborne renders its scene into the VideoOut buffers.
        const auto& gkey = pipeline->GetGraphicsKey();
        const bool pickable =
            state.num_color_attachments > 0 && state.num_layers == 1 &&
            state.depth_stencil_attachment.has_depth && gkey.depth_samples == 1 &&
            state.width == FrameCapture::PickTargetWidth &&
            state.height == FrameCapture::PickTargetHeight && regs.depth_control.depth_enable;
        // BB_PICK_DEBUG=1: one line per distinct draw state of each pick capture, so the frame's
        // pass layout is visible without flooding the log.
        static const bool pick_debug = bb_env_on("BB_PICK_DEBUG");
        static u64 pick_seen = 0;
        static u32 pick_states = 0;
        if (!FrameCapture::PickRecording()) {
            pick_seen = 0;
            pick_states = 0;
        } else if (pick_debug && pick_states < 64) {
            const u64 signature =
                (u64(state.width) << 32) | (u64(state.height) << 16) |
                (u64(state.num_color_attachments) << 12) | (u64(state.num_layers) << 8) |
                (u64(state.depth_stencil_attachment.has_depth) << 7) |
                (u64(gkey.depth_samples) << 5) | (u64(display_pass) << 4) |
                (u64(regs.depth_control.depth_enable) << 3) |
                (u64(regs.depth_control.depth_write_enable) << 2) | u64(pickable);
            if (signature != pick_seen) {
                pick_seen = signature;
                ++pick_states;
                std::printf("Frame picker: state display %d colours %u layers %u %ux%u depth %d "
                            "samples %u z %d zw %d pickable %d vs %016llx idx %u\n",
                            int(display_pass), state.num_color_attachments, state.num_layers,
                            state.width, state.height,
                            int(state.depth_stencil_attachment.has_depth), gkey.depth_samples,
                            int(regs.depth_control.depth_enable),
                            int(regs.depth_control.depth_write_enable), int(pickable),
                            static_cast<unsigned long long>(vs_info.pgm_hash), num_indices);
            }
        }
        const u32 pick_id =
            FrameCapture::Draw(debug_key, std::hash<GraphicsPipelineKey>{}(gkey),
                               vs_info.pgm_hash, ps ? ps->pgm_hash : 0, num_indices,
                               num_instances, first_vertex, first_instance, pickable);
        if (pick_id != 0) {
            RecordPickDraw(pipeline, state, is_indexed, num_indices, num_instances, first_vertex,
                           first_instance, pick_id);
        }
        if (const auto& bc = regs.blend_control[0]; bc.enable && regs.color_buffers[0]) {
            char note[128];
            std::snprintf(note, sizeof(note), "\n  blend ps %08x idx %u: src %u dst %u func %u z %u%u",
                          u32(ps ? ps->pgm_hash : 0), num_indices, u32(bc.color_src_factor),
                          u32(bc.color_dst_factor), u32(bc.color_func),
                          u32(regs.depth_control.depth_enable),
                          u32(regs.depth_control.depth_write_enable));
            FrameCapture::Note(note);
        }
        // Shadow maps and clears: where the draw lands in its depth target and how it clears.
        if (ctx.db_desc.first && (texture_cache.GetImage(ctx.db_desc.first).info.size.width >= 2048 ||
                              regs.depth_render_control.depth_clear_enable ||
                              regs.depth_render_control.stencil_clear_enable)) {
            const auto& vp = regs.viewports[0];
            const auto rect = ClearDrawRect(16384, 16384);
            char note[320];
            std::snprintf(note, sizeof(note),
                          "\n  depth draw idx %u: vp off %g,%g scale %g,%g z %g+%g rect %d,%d %ux%u "
                          "dclr %u sclr %u load-clear %u htile %#llx slice %u func %u "
                          "z %u%u clip-off %u",
                          num_indices, vp.xoffset, vp.yoffset, vp.xscale, vp.yscale, vp.zoffset,
                          vp.zscale, rect.offset.x, rect.offset.y, rect.extent.width,
                          rect.extent.height, u32(regs.depth_render_control.depth_clear_enable),
                          u32(regs.depth_render_control.stencil_clear_enable),
                          u32(state.depth_stencil_attachment.depth_clear),
                          (unsigned long long)regs.depth_htile_data_base.GetAddress(),
                          u32(ctx.db_desc.second.view_info.range.base.layer),
                          u32(regs.depth_control.depth_func),
                          u32(regs.depth_control.depth_enable),
                          u32(regs.depth_control.depth_write_enable),
                          u32(regs.IsClipDisabled()));
            FrameCapture::Note(note);
        }
    }

    static const bool watch = bb_env_on("BB_DRAW_WATCH");
    if (watch) {
        WatchDraw(pipeline, state, ctx);
    }

    BB_SECTION(Kick);
    ph_post.End();
    V2Ready::DrawPhases::Phase ph_kick{ready_cpu, V2Ready::PhB_Kick};
    ResetBindings(false, ctx);
    scheduler.KickRecording();
}

void Rasterizer::RefreshFrameFastFlags(u32 env_epoch) noexcept {
    const bool switch_on = RasterFrameFlagsEnabled();
    u32 packed = 0u;
    if (switch_on) {
        const RasterFrameFlagsInputs in{
            .v2_motion_wanted = object_motion != nullptr && V2MotionWanted(),
            .upscaler_enabled = upscaler != nullptr && upscaler->Enabled(),
            .upscaler_raster_scaling = upscaler != nullptr && upscaler->RasterScaling(),
            .upscaler_accumulating = upscaler != nullptr && upscaler->Accumulating(),
            .upscaler_in_ui_phase = upscaler != nullptr && upscaler->InUiPhase(),
            .upscaler_is_scaled = upscaler != nullptr && upscaler->IsScaled(),
            .inf_taa_enabled = inf_taa_fsr != nullptr && inf_taa_fsr->Enabled(),
            .inf_taa_active = inf_taa_fsr != nullptr && inf_taa_fsr->Active(),
            .inf_taa_scene_jitter = inf_taa_fsr != nullptr && inf_taa_fsr->SceneJitterEnabled(),
            .frame_capture_active = FrameCapture::Active(),
            .draw_census_enabled = DrawCensus::Enabled(),
            .camera_motion_enabled = camera_motion != nullptr && camera_motion->Enabled(),
        };
        packed = PackRasterFrameFastFlags(true, in);
    }
    __atomic_store_n(&frame_fast_flags_, packed, __ATOMIC_RELEASE);
    __atomic_store_n(&frame_fast_flags_epoch_, env_epoch, __ATOMIC_RELEASE);
}

bool Rasterizer::FastFrameCaptureActive() const noexcept {
    const u32 f = FrameFastFlags();
    return (f & kRasterFastSwitchOn) != 0u ? ((f & kRasterFastFrameCaptureActive) != 0u)
                                           : FrameCapture::Active();
}

bool Rasterizer::FastDrawCensusEnabled() const noexcept {
    const u32 f = FrameFastFlags();
    return (f & kRasterFastSwitchOn) != 0u ? ((f & kRasterFastDrawCensusEnabled) != 0u)
                                           : DrawCensus::Enabled();
}

void Rasterizer::OnFrameStart(bool after_display_pass) {
    RefreshFrameFastFlags();
    if (!SpanAdmitFrameStartEnabled() || !GameVkDirect::Enabled()) {
        return;
    }
    std::array<float, 2> frame_pixel_jitter{};
    std::array<float, 2> frame_ndc_jitter{};
    std::array<float, 2> scene_scale{1.0f, 1.0f};
    const bool live_raster_scaling = upscaler != nullptr && upscaler->RasterScaling();
    if (FastUpscalerRasterScaling() != live_raster_scaling) {
        RefreshFrameFastFlags();
    }
    if (live_raster_scaling && scene_targets != nullptr) {
        const auto sz = scene_targets->Size();
        const auto nat = scene_targets->Native();
        if (nat.width != 0 && nat.height != 0) {
            scene_scale = {float(sz.width) / float(nat.width),
                           float(sz.height) / float(nat.height)};
        }
    }
    if (v2_jitter_shader != nullptr && V2JitterShader::Enabled()) {
        if (inf_taa_fsr != nullptr && FastInfTaaSceneJitterEnabled() && InOrder() &&
            !FastUpscalerAccumulating() && !FastUpscalerRasterScaling()) {
            const u32 next_phase =
                after_display_pass ? b_scene_jitter.phase : (b_scene_jitter.phase + 1u);
            frame_pixel_jitter = inf_taa_fsr->JitterForPhase(next_phase);
        } else if (upscaler != nullptr && FastUpscalerEnabled()) {
            frame_pixel_jitter = upscaler->Jitter();
        }
        frame_ndc_jitter = V2JitterShader::ComputeNdcJitter(
            frame_pixel_jitter, b_scene_jitter.gbuffer_vp_scale[0],
            b_scene_jitter.gbuffer_vp_scale[1], scene_scale);
    }

    const auto saved_pixel_jitter = b_pass_pixel_jitter;
    const auto saved_ndc_jitter = b_pass_jitter_ndc;
    const auto saved_target_scale = target_scale;
    const auto saved_draw_jitter = draw_jitter;
    auto& ctx = W().draw_bindings;
    const u32 saved_scene_size = ctx.push_data.scene_size;
    const u32 saved_motion_param = ctx.push_data.motion_param;

    b_pass_pixel_jitter = frame_pixel_jitter;
    b_pass_jitter_ndc = frame_ndc_jitter;
    target_scale = scene_scale;
    draw_jitter = {0.0f, 0.0f};
    ctx.push_data.scene_size = 0;
    ctx.push_data.motion_param = 0;
    suppress_ui_phase_for_frame_start_ = !after_display_pass;

    PublishGameVkDrawEnv(ctx);
    if (live_raster_scaling && scene_targets != nullptr && scene_targets->Reduced()) {
        const auto sh_sz = scene_targets->ShaderSceneSize();
        const auto nat = scene_targets->Native();
        if (sh_sz.width != 0 && sh_sz.height != 0 && nat.width != 0 && nat.height != 0) {
            const u32 cfg_scene_size = (sh_sz.height << 16) | (sh_sz.width & 0xFFFFu);
            const u32 guest_scene_size = (nat.height << 16) | (nat.width & 0xFFFFu);
            GameVkDirect::PublishConfiguredScenePassEnv(cfg_scene_size, scene_scale.data(),
                                                        guest_scene_size);
        }
    }

    suppress_ui_phase_for_frame_start_ = false;
    ctx.push_data.scene_size = saved_scene_size;
    ctx.push_data.motion_param = saved_motion_param;
    draw_jitter = saved_draw_jitter;
    target_scale = saved_target_scale;
    if (!after_display_pass) {
        b_pass_pixel_jitter = saved_pixel_jitter;
        b_pass_jitter_ndc = saved_ndc_jitter;
    }
}

void Rasterizer::SeedSingleTargetClosedPassDir(const DrawWorker& worker,
                                               size_t entry_index) const noexcept {
    if (!worker.closed_pass_memo || entry_index >= worker.closed_pass_memo->size()) {
        return;
    }
    const auto& entry = (*worker.closed_pass_memo)[entry_index];
    if (!entry.valid || entry.key.mrt_mask != 1u || !entry.cb_ids[0]) {
        return;
    }
    auto& tc = const_cast<VideoCore::TextureCache&>(texture_cache);
    const VideoCore::Image* const cb_img =
        tc.TryGetImage(entry.cb_ids[0], entry.cb_uids[0]);
    if (cb_img == nullptr || cb_img->backing != entry.cb_backings[0]) {
        return;
    }
    const bool has_db = bool(entry.db_id);
    const VideoCore::Image* db_img = nullptr;
    if (has_db) {
        db_img = tc.TryGetImage(entry.db_id, entry.db_uid);
        if (db_img == nullptr || db_img->backing != entry.db_backing) {
            return;
        }
    }
    const u64 stamp = entry.key.generation ^ (entry.cb_uids[0] * 0x9E3779B97F4A7C15ull) ^
                      (entry.db_uid * 0xBF58476D1CE4E5B9ull);
    const auto& cb_desc = entry.cb_descs[0];
    const auto& db_desc = entry.db_desc;
    (void)ValidateSingleTargetDirGenerations(
        Wave5::GlobalTargetViewDirectory(), stamp, cb_desc.info.guest_address,
        cb_desc.view_info.format, cb_desc.info.size.width, cb_desc.info.size.height,
        cb_img->GetImage(), cb_desc.view_info.range.base.level, cb_desc.view_info.range.base.layer,
        std::max<u32>(1u, cb_desc.view_info.range.extent.layers), has_db,
        has_db ? db_desc.info.guest_address : 0ull,
        has_db ? db_desc.view_info.format : vk::Format::eUndefined,
        has_db ? db_desc.info.size.width : 0u, has_db ? db_desc.info.size.height : 0u,
        has_db ? db_img->GetImage() : vk::Image{},
        has_db ? db_desc.view_info.range.base.level : 0u,
        has_db ? db_desc.view_info.range.base.layer : 0u,
        has_db ? std::max<u32>(1u, db_desc.view_info.range.extent.layers) : 1u,
        entry.target_dir_stamp);
}

bool Rasterizer::MatchesSingleTargetClosedPass(
    const DrawWorker& worker, size_t entry_index, const Gcn::Regs& regs, u32 mrt_mask,
    u8 num_samples, const std::array<u8, Gcn::NUM_COLOR_BUFFERS>& color_samples,
    u32 motion_vectors, const std::array<Gcn::CbDbExtent, Gcn::NUM_COLOR_BUFFERS>& cb_extent,
    Gcn::CbDbExtent db_extent, bool scene_started_now, bool upscaler_on, bool raster_scale,
    u64 up_state, u64 taa_state, u8 cam_mode, u64 inval_epoch,
    bool keep_tmask_zero) const noexcept {
    if (mrt_mask != 1u || !worker.closed_pass_memo ||
        entry_index >= worker.closed_pass_memo->size()) {
        return false;
    }
    const auto& entry = (*worker.closed_pass_memo)[entry_index];
    const auto& k = entry.key;
    if (!entry.cb_ids[0] || k.mrt_mask != 1u || k.num_samples != num_samples ||
        k.motion_vectors != motion_vectors || k.color_samples != color_samples ||
        k.cb_extent[0].raw != cb_extent[0].raw || k.db_extent.raw != db_extent.raw ||
        std::memcmp(&k.color_buffers[0], &regs.color_buffers[0], sizeof(Gcn::ColorBuffer)) != 0 ||
        std::memcmp(&k.color_control, &regs.color_control, sizeof(k.color_control)) != 0 ||
        (!keep_tmask_zero && k.color_target_mask.raw != regs.color_target_mask.raw) ||
        std::memcmp(&k.depth_render_control, &regs.depth_render_control,
                    sizeof(k.depth_render_control)) != 0 ||
        std::memcmp(&k.depth_control, &regs.depth_control, sizeof(k.depth_control)) != 0 ||
        std::memcmp(&k.depth_buffer, &regs.depth_buffer, sizeof(k.depth_buffer)) != 0 ||
        std::memcmp(&k.depth_view, &regs.depth_view, sizeof(k.depth_view)) != 0 ||
        k.depth_htile != regs.depth_htile_data_base.GetAddress() ||
        std::memcmp(&k.viewport_control, &regs.viewport_control, sizeof(k.viewport_control)) != 0 ||
        std::memcmp(&k.clipper_control, &regs.clipper_control, sizeof(k.clipper_control)) != 0 ||
        k.scene_started != scene_started_now || k.upscaler_enabled != upscaler_on ||
        k.raster_scaling != raster_scale || k.camera_mode != cam_mode ||
        k.upscaler_state != up_state || k.inf_taa_state != taa_state ||
        k.memo_epoch != inval_epoch) {
        return false;
    }
    auto& tc = const_cast<VideoCore::TextureCache&>(texture_cache);
    const VideoCore::Image* const cb_img =
        tc.TryGetImage(entry.cb_ids[0], entry.cb_uids[0]);
    if (cb_img == nullptr || cb_img->backing != entry.cb_backings[0]) {
        return false;
    }
    const bool has_db = bool(entry.db_id);
    const VideoCore::Image* db_img = nullptr;
    if (has_db) {
        db_img = tc.TryGetImage(entry.db_id, entry.db_uid);
        if (db_img == nullptr || db_img->backing != entry.db_backing) {
            return false;
        }
    }
    const u64 stamp = k.generation ^ (entry.cb_uids[0] * 0x9E3779B97F4A7C15ull) ^
                      (entry.db_uid * 0xBF58476D1CE4E5B9ull);
    const auto& cb_desc = entry.cb_descs[0];
    const auto& db_desc = entry.db_desc;
    return ValidateSingleTargetDirGenerations(
        Wave5::GlobalTargetViewDirectory(), stamp, cb_desc.info.guest_address,
        cb_desc.view_info.format, cb_desc.info.size.width, cb_desc.info.size.height,
        cb_img->GetImage(), cb_desc.view_info.range.base.level, cb_desc.view_info.range.base.layer,
        std::max<u32>(1u, cb_desc.view_info.range.extent.layers), has_db,
        has_db ? db_desc.info.guest_address : 0ull,
        has_db ? db_desc.view_info.format : vk::Format::eUndefined,
        has_db ? db_desc.info.size.width : 0u, has_db ? db_desc.info.size.height : 0u,
        has_db ? db_img->GetImage() : vk::Image{},
        has_db ? db_desc.view_info.range.base.level : 0u,
        has_db ? db_desc.view_info.range.base.layer : 0u,
        has_db ? std::max<u32>(1u, db_desc.view_info.range.extent.layers) : 1u,
        entry.target_dir_stamp);
}

void Rasterizer::NoteUpscalerDraw(const GraphicsPipeline* pipeline,
                                 const DrawBindingContext& ctx) {
    // Single-target passes: the upscaler looks for the scene's and the UI's (UiComposition).
    if (FastUpscalerEnabled() && InOrder() &&
        std::popcount(pipeline->GetGraphicsKey().mrt_mask) == 1) {
        const bool was_ui = upscaler->InUiPhase();
        const auto& regs = Regs();
        const auto& viewport = regs.viewports[0];
        // Only an explicit 1920x1080 viewport may trigger UI-phase entry via native_viewport;
        // once in UI phase, ApplyTargetRedirect still scales CLIP_DISABLE window-space UI draws.
        const bool native_viewport =
            UiComposition::NativeViewport(viewport.xscale * 2, viewport.yscale * 2);
        upscaler->OnDraw(pipeline->GetStage(Shader::SwStage::Vertex).pgm_hash,
                         ctx.cb_descs[0].first, ctx.db_desc.first, native_viewport);
        if (upscaler->InUiPhase() != was_ui) {
            RefreshFrameFastFlags();
        }
    }
}

void Rasterizer::ComputeScenePassJitter(const DrawBindingContext& ctx,
                                        std::array<float, 2>& out_pixel_jitter,
                                        std::array<float, 2>& out_ndc_jitter) {
    out_pixel_jitter = {};
    out_ndc_jitter = {};
    if (!v2_jitter_shader || !V2JitterShader::Enabled()) {
        return;
    }
    bool is_scene_pass = false;
    if (inf_taa_fsr && FastInfTaaSceneJitterEnabled() && InOrder() &&
        b_scene_jitter.scene_pass) {
        out_pixel_jitter = inf_taa_fsr->JitterForPhase(b_scene_jitter.phase);
        is_scene_pass = true;
    } else if (FastUpscalerEnabled() && ctx.db_desc.first &&
               ctx.db_desc.first == camera_motion->Depth()) {
        out_pixel_jitter = upscaler->Jitter();
        is_scene_pass = true;
    }
    const auto& jregs = Regs();
    const auto& jctl = jregs.viewport_control;
    const auto& jvp = jregs.viewports[0];
    float jxscale = b_scene_jitter.gbuffer_vp_scale[0];
    float jyscale = b_scene_jitter.gbuffer_vp_scale[1];
    if (!jregs.IsClipDisabled() && jctl.xscale_enable && jctl.yscale_enable &&
        jvp.xscale != 0.0f && jvp.yscale != 0.0f) {
        jxscale = jvp.xscale;
        jyscale = jvp.yscale;
        if (is_scene_pass && InOrder()) {
            b_scene_jitter.gbuffer_vp_scale = {jxscale, jyscale};
        }
    }
    out_ndc_jitter =
        V2JitterShader::ComputeNdcJitter(out_pixel_jitter, jxscale, jyscale, target_scale);
}

void Rasterizer::PublishGameVkDrawEnv(const DrawBindingContext& ctx) const noexcept {
    const bool jitter_scene =
        b_pass_pixel_jitter[0] != 0.0f || b_pass_pixel_jitter[1] != 0.0f;
    const std::array<float, 2> published_jitter =
        jitter_scene ? b_pass_jitter_ndc : std::array<float, 2>{};
    const bool ui_phase_active =
        (FastUpscalerEnabled() && FastUpscalerInUiPhase()) ||
        (FastInfTaaEnabled() && FastInfTaaActive() && !suppress_ui_phase_for_frame_start_);
    const u64 ui_trigger_vs = upscaler != nullptr ? upscaler->UiTriggerVs() : 0u;
    // Match TemporalUpscaler::OnDraw (`scaled_session && native_viewport`), which is active only
    // when BB_RENDER_RES patches guest scene targets while keeping guest UI at 1920x1080.
    static const bool render_res_session = [] {
        const char* res = bb_env("BB_RENDER_RES");
        return res != nullptr && res[0] != '\0';
    }();
    const bool ui_scaled_session = FastUpscalerEnabled() && render_res_session;
    const u8 active_clip_space = static_cast<u8>(Regs().clipper_control.clip_space);
    static const bool fix_ui_motion = !bb_env_off("BB_GAME_VK_PUBLISH_UI_MOTION_FIX");
    const u32 ui_motion_param =
        (fix_ui_motion && (W().motion_draw || !ui_phase_active)) ? 0u : ctx.push_data.motion_param;
    GameVkDirect::PublishDrawEnv(
        instance, scheduler, pipeline_cache.GetProfile().sparse_page_shift,
        ctx.push_data.scene_size, ui_motion_param, target_scale.data(),
        draw_jitter[0] == 0.0f && draw_jitter[1] == 0.0f, jitter_scene, published_jitter.data(),
        ui_redirect_env.color_addr, ui_redirect_env.depth_addr, ui_redirect_env.guest_width,
        ui_redirect_env.guest_height, ui_redirect_env.output_width,
        ui_redirect_env.output_height, ui_redirect_env.native_ui, ui_phase_active,
        active_clip_space, ui_trigger_vs, ui_scaled_session);
    static const bool taa_resize_fix = !bb_env_off("BB_TAA_RESIZE_FIX");
    u32 guest_scene_size = 0;
    if (taa_resize_fix && scene_targets != nullptr) {
        const auto native = scene_targets->Native();
        if (native.width != 0 && native.height != 0) {
            guest_scene_size = (native.height << 16) | (native.width & 0xFFFFu);
        }
    }
    GameVkDirect::PublishScenePassEnv(ctx.push_data.scene_size, target_scale.data(), Regs(),
                                      guest_scene_size);
}

bool Rasterizer::CanExecuteDmaBeforePendingBatch(VAddr dst, VAddr src, u32 num_bytes,
                                                 bool dst_gds, bool src_gds,
                                                 bool cpu_only_dma) noexcept {
    static const bool defer_prepass_dma = bb_env_on("BB_GAME_VK_DIRECT_DEFER_PREPASS_DMA");
    if (!pending_game_vk.active) {
        return true;
    }
    const bool allow_open = cpu_only_dma && GameVkDirect::ExecOptEnabled();
    if (!defer_prepass_dma || dst_gds || src_gds || num_bytes == 0 ||
        pending_game_vk.has_indirect_barrier ||
        (!allow_open && (pending_game_vk.in_open_pass || scheduler.IsRendering()))) {
        return false;
    }
    boost::container::small_vector<GameVkDirect::DmaAddressRange, 10> target_ranges;
    for (const VideoCore::ImageId img_id : pending_game_vk.target_images) {
        if (!img_id) {
            continue;
        }
        const auto& info = texture_cache.GetImage(img_id).info;
        if (info.guest_address != 0 && info.guest_size != 0) {
            const u64 begin = info.guest_address;
            const u64 end =
                (info.guest_size > ~u64{0} - begin) ? ~u64{0} : (begin + info.guest_size);
            target_ranges.push_back({begin, end});
        }
    }
    boost::container::small_vector<GameVkDirect::DmaAddressRange, 32> read_ranges;
    bool ready_overlaps = false;
    for (const PendingGameVkSpan& span : pending_game_vk.spans) {
        for (const GameVkDirect::SpanByteRange& r : span.exact_read_ranges) {
            read_ranges.push_back({r.begin, r.end});
        }
        if (!ready_overlaps && span.span_dedup_reads.active &&
            V2ReadyReads::SpanDedupOverlapsRange(span.span_dedup_reads, dst, num_bytes)) {
            ready_overlaps = true;
        }
        if (!ready_overlaps) {
            for (const GameVkDirect::ReadyDrawReads& rr : span.ready_reads) {
                if (rr.pipeline != nullptr &&
                    V2ReadyReads::EntryOverlapsRange(*rr.pipeline, rr.vs_ud, rr.ps_ud, true,
                                                     rr.ce_redirected_mask, dst, num_bytes)) {
                    ready_overlaps = true;
                    break;
                }
            }
        }
    }
    return GameVkDirect::CanDeferDmaBeforeBatch(
        defer_prepass_dma, pending_game_vk.active,
        allow_open ? false : pending_game_vk.in_open_pass,
        allow_open ? false : scheduler.IsRendering(), dst, src, num_bytes, dst_gds, src_gds,
        std::span<const GameVkDirect::DmaAddressRange>{target_ranges.data(), target_ranges.size()},
        std::span<const GameVkDirect::DmaAddressRange>{read_ranges.data(), read_ranges.size()},
        ready_overlaps);
}

void Rasterizer::NoteUpscalerSpan(const GameVkDirect::RecordedSpan& span,
                                  const DrawBindingContext& ctx) {
    // The span's draws replaced the inline walk that would have reported each of them: without
    // this the upscaler never runs its scene upscale at the first Ready UI draw, ui_phase stays
    // false, and ApplyTargetRedirect rolls the UI pass back to the guest buffer (HUD lost).
    if (!FastUpscalerEnabled() || !InOrder()) {
        return;
    }
    const u32 span_mrt_count =
        (span.published != nullptr && span.published->pipeline != nullptr)
            ? u32(std::popcount(span.published->pipeline->GetGraphicsKey().mrt_mask))
            : 0u;
    if (span_mrt_count > 1u) {
        return;
    }
    const VideoCore::ImageId span_color =
        span_mrt_count == 1u ? ctx.cb_descs[0].first : VideoCore::ImageId{};
    const bool was_ui = upscaler->InUiPhase();
    for (const GameVkDirect::SpanUpscalerDraw& note : span.upscaler_draws) {
        if (note.pipeline == nullptr) {
            continue;
        }
        upscaler->OnDraw(note.pipeline->GetStage(Shader::SwStage::Vertex).pgm_hash,
                         span_color, ctx.db_desc.first, note.native_viewport);
    }
    if (upscaler->InUiPhase() != was_ui) {
        RefreshFrameFastFlags();
    }
}

void Rasterizer::ScaleToTarget(const GraphicsPipeline* pipeline, DrawBindingContext& ctx) {
    UiEdgeStretch(pipeline, ctx);
    // Screen-space (clip disabled) draws into the upscaler's output-size images.
    ctx.push_data.xscale *= target_scale[0];
    ctx.push_data.xoffset *= target_scale[0];
    ctx.push_data.yscale *= target_scale[1];
    ctx.push_data.yoffset *= target_scale[1];
}

void Rasterizer::CutPendingPassBefore(const RenderState& state) {
    if (!scheduler.PendingPassCut() || !scheduler.WillBeginRendering(state)) {
        return;
    }
    scheduler.EndRendering();
    scheduler.CutPendingSegmentBeforePass();
}



[[gnu::noinline]] u64 Rasterizer::Flush() {
    FlushPendingGameVkSpans();
    FlushPost(); // BB_POST_THREAD: after the draws queued for packing
    BB_SECTION(Flush);
    {
        static const bool caller_stats = bb_env_on("BB_SUBMIT_CALLER_STATS") != 0;
        if (caller_stats) {
            struct Entry {
                const void* ra = nullptr;
                u64 count = 0;
            };
            static std::mutex mutex;
            static std::array<Entry, 64> entries{};
            static u64 total = 0;
            const void* ra = __builtin_return_address(0);
            std::scoped_lock lk{mutex};
            for (auto& e : entries) {
                if (e.ra == ra) {
                    ++e.count;
                    break;
                }
                if (e.ra == nullptr) {
                    e.ra = ra;
                    e.count = 1;
                    break;
                }
            }
            if (++total % 300 == 0) {
                std::printf("Rasterizer::Flush callers (last 300):\n");
                for (auto& e : entries) {
                    if (e.count == 0) {
                        continue;
                    }
                    Dl_info info{};
                    dladdr(e.ra, &info);
                    std::printf("  [Rast::Flush] %llu <- %s+%#tx (%p)\n",
                                static_cast<unsigned long long>(e.count),
                                info.dli_sname ? info.dli_sname : "?",
                                info.dli_saddr
                                    ? (reinterpret_cast<const char*>(e.ra) -
                                       reinterpret_cast<const char*>(info.dli_saddr))
                                    : std::ptrdiff_t{0},
                                e.ra);
                    e.count = 0;
                }
                std::fflush(stdout);
            }
        }
    }
    BbTimeline::Note(BbTimeline::FlushCaller, 0,
                     u64(__builtin_return_address(0)) - FlushAnchorOffset());
    DrainDrawPipe();
    PublishSignals(); // the recording thread's (it is idle here, or this is it)
    const u64 pre_tick = scheduler.CurrentTick();
    const u32 cur_units = (game_vk_idle_units_tick == pre_tick) ? game_vk_idle_units : 0u;
    const bool was_eop_latency =
        next_flush_is_eop_latency.exchange(false, std::memory_order_relaxed);
    const u64 now_ns =
        static_cast<u64>(std::chrono::steady_clock::now().time_since_epoch().count());
    last_flush_ns.store(now_ns, std::memory_order_relaxed);
    SubmitInfo info{};
    static const bool labels_lockfree = !bb_env_off("BB_SUBMIT_LABELS_LOCKFREE");
    static const bool frame_stats_on = bb_env_on("BB_FRAME_STATS") != 0;
    const u64 current_tick = scheduler.Flush(info);
    (void)BbCp::ConsumeCpuObservedBoundary();
    if (submit_coalescer.Enabled() || labels_lockfree ||
        BB_ENV_CACHED_BOOL("BB_EOP_LATENCY_FLUSH", 0)) {
        submit_coalescer.OnFlushed(scheduler.CurrentTick(), now_ns);
        if (frame_stats_on) {
            submit_coalescer.NoteFlushTelemetry(cur_units, was_eop_latency);
        }
    }
    if (was_eop_latency) {
        BbTimeline::Note(BbTimeline::VulkanSubmit, current_tick, 3);
    }
    stream_dirty.store(false, std::memory_order_relaxed); // everything recorded so far is queued
    BbTimeline::Note(BbTimeline::VulkanSubmit, current_tick, DrawPipe::OnStageB() ? 1 : 0);
    return current_tick;
}

void Rasterizer::FlushToTick(u64 target_tick) {
    if (target_tick == 0 || scheduler.IsSubmitted(target_tick) || scheduler.IsFree(target_tick)) {
        return;
    }
    PublishSignals();
    if (target_tick >= scheduler.CurrentTick()) {
        if (!scheduler.InSecondary() && !DrawPipe::InPassWorker()) {
            FlushPendingGameVkSpans(true);
            next_flush_is_eop_latency.store(true, std::memory_order_relaxed);
            (void)Flush();
        }
        return;
    }
    scheduler.WakeDirectSubmit();
}

void Rasterizer::Finish() {
    FlushPendingGameVkSpans();
    DrainDrawPipe();
    PublishSignals();
    scheduler.Finish();
}

void Rasterizer::ProcessDeadImagesInOrder() {
    FlushPendingGameVkSpans();
    // BB_DEAD_IMAGES_LATE=1: at the frame's end only, as before (to compare).
    static const bool late = bb_env("BB_DEAD_IMAGES_LATE") != nullptr;
    if (late || !buffer_cache.DeadImagesPending()) {
        return;
    }
    const u64 started = BbStats::started_submit_stamp.load(std::memory_order_acquire);
    RunInOrder(
        [](Rasterizer& self, const u8* data) {
            u64 started_stamp;
            std::memcpy(&started_stamp, data, sizeof(started_stamp));
            self.buffer_cache.ProcessDeadImages(started_stamp);
        },
        &started, sizeof(started), BbToggle::PipelinedTasks, false);
}

void Rasterizer::ClearHotCopiesTask(Rasterizer& self, const u8*) {
    self.buffer_cache.ClearHotCopies();
}

void Rasterizer::NewGuestWorkInOrder() {
    FlushPendingGameVkSpans();
    FlushPost(); // BB_POST_THREAD: after the draws queued for packing
    // The copies of the guest submission before it serve no draw of this one (the game may have
    // written the data again in between).
    // (Live toggles: always, so copies made before a switch-off never serve after a switch-on.)
    static const bool may_copy = bb_env_on("BB_HOT_VERTEX_COPY") ||
                                 bb_env_on("BB_VERTEX_READ_COPY") || bb_env("BB_TOGGLE_FILE");
    if (!may_copy) {
        return;
    }
    // No copy exists before either kind was first switched on (a toggle file alone made this a
    // task per guest submission, ~85 a frame in inFAMOUS, each one waited for by the pass pool).
    // Once on, always: copies made before a switch-off are cleared too.
    static bool ever_on = false;
    ever_on = ever_on || VideoCore::BufferCache::HotVertexCopyOn() ||
              VideoCore::BufferCache::VertexReadCopyOn();
    if (!ever_on) {
        return;
    }
    RunInOrder(&ClearHotCopiesTask, nullptr, 0, BbToggle::PipelinedTasks, false);
}

void Rasterizer::OnSubmit(u64 started_stamp) {
    FlushPendingGameVkSpans();
    FlushPost(); // BB_POST_THREAD: after the draws queued for packing
    BB_SECTION(SubmitOn);
    DrainDrawPipe();
    if (fault_process_pending) {
        fault_process_pending = false;
        buffer_cache.ProcessFaultBuffer();
    }
    texture_cache.ProcessDownloadImages();
    texture_cache.PumpPartialUploads();
    {
        BB_SECTION(DeadImages);
        buffer_cache.ProcessDeadImages(started_stamp);
    }
    texture_cache.RunGarbageCollector();
    runtime.TickFrame();
    static const bool frame_stats_on = bb_env_on("BB_FRAME_STATS") != 0;
    if (frame_stats_on && BB_ENV_CACHED_BOOL("BB_EOP_LATENCY_FLUSH", 0)) {
        using Clock = std::chrono::steady_clock;
        static Clock::time_point win_start = Clock::now();
        static u32 win_frames = 0;
        ++win_frames;
        const auto now = Clock::now();
        const double elapsed_s = std::chrono::duration<double>(now - win_start).count();
        if (elapsed_s >= 5.0) {
            u64 eop_flushes = 0;
            u64 small_submits = 0;
            submit_coalescer.ExchangeTelemetry(eop_flushes, small_submits);
            const double denom = static_cast<double>(std::max<u32>(win_frames, 1u));
            std::printf("EOP latency flush: %.1f flushes/frame (%llu total), %.1f small submits/frame (<%u units, %llu total)\n",
                        static_cast<double>(eop_flushes) / denom,
                        static_cast<unsigned long long>(eop_flushes),
                        static_cast<double>(small_submits) / denom,
                        submit_coalescer.Config().small_submit_units,
                        static_cast<unsigned long long>(small_submits));
            win_start = now;
            win_frames = 0;
        }
    }
}

namespace {
struct alignas(64) RastEds3Slot {
    std::atomic<const DynamicState*> owner{nullptr};
    u64 cb_epoch{0};
    vk::PolygonMode poly{vk::PolygonMode::eFill};
    vk::ProvokingVertexModeEXT prov{vk::ProvokingVertexModeEXT::eFirstVertex};
    bool clip{true}, neg_one{false}, clamp{false}, valid{false};
};
std::array<RastEds3Slot, 64> g_rast_eds3_slots{};

RastEds3Slot* AcquireRastEds3Slot(const DynamicState* ds) noexcept {
    const std::size_t b = (reinterpret_cast<std::uintptr_t>(ds) >> 6) & 63u;
    for (std::size_t i = 0; i < 64u; ++i) {
        auto& s = g_rast_eds3_slots[(b + i) & 63u];
        const DynamicState* cur = s.owner.load(std::memory_order_acquire);
        if (cur == ds) return &s;
        if (cur == nullptr &&
            (s.owner.compare_exchange_strong(cur, ds, std::memory_order_acq_rel,
                                             std::memory_order_acquire) || cur == ds)) {
            return &s;
        }
    }
    return nullptr;
}
} // namespace

void Rasterizer::UpdateDynamicStateForDraw(const GraphicsPipeline* bine_pipeline,
                                           const bool bine_isIndexed,
                                           DrawBindingContext& bine_ctx) {
    const bool eds3 = Toggles::GplEds3Enabled() && instance.IsGplEds3Supported();
    const bool dirty_before = eds3 && scheduler.GetDynamicState().AnyDirty();
    const u64 upd_before =
        eds3 ? BbStats::fast_draw_state_updates.load(std::memory_order_relaxed) : 0ull;

    UpdateDynamicStateForDraw(bine_pipeline, bine_isIndexed,
                              static_cast<const DrawBindingContext&>(bine_ctx));
    if (!eds3) return;

    const auto& regs = Regs();
    const vk::PolygonMode poly = GcnToVk::PolygonMode(regs.polygon_control.PolyMode());
    const vk::ProvokingVertexModeEXT prov =
        regs.polygon_control.provoking_vtx_last == Gcn::ProvokingVtxLast::Last
            ? vk::ProvokingVertexModeEXT::eLastVertex
            : vk::ProvokingVertexModeEXT::eFirstVertex;
    const bool clip = regs.clipper_control.ZclipEnable();
    const bool neg_one = (regs.clipper_control.clip_space == Gcn::ClipSpace::MinusWToW);
    const bool clamp = !regs.depth_render_override.disable_viewport_clamp &&
                       (!clip || instance.IsDepthClipEnableSupported());

    RastEds3Slot* const s = AcquireRastEds3Slot(&scheduler.GetDynamicState());
    const u64 ep = scheduler.CommandBufferEpoch();
    const bool full = (s == nullptr) || !s->valid || (s->cb_epoch != ep) || dirty_before;
    const bool core_depth =
        GameVkDirect::StaticsExtEnabled() && !dirty_before &&
        (Toggles::FastDrawStateModeNow() == Toggles::FastDrawStateMode::Off ||
         BbStats::fast_draw_state_updates.load(std::memory_order_relaxed) != upd_before);

    if (full || poly != s->poly) {
        scheduler.Record([poly](vk::CommandBuffer c) { c.setPolygonModeEXT(poly); });
    }
    if (full || prov != s->prov) {
        scheduler.Record([prov](vk::CommandBuffer c) { c.setProvokingVertexModeEXT(prov); });
    }
    if (!core_depth) {
        if (full || clip != s->clip) {
            scheduler.Record([clip](vk::CommandBuffer c) { c.setDepthClipEnableEXT(clip); });
        }
        if (full || neg_one != s->neg_one) {
            scheduler.Record([neg_one](vk::CommandBuffer c) { c.setDepthClipNegativeOneToOneEXT(neg_one); });
        }
        if (full || clamp != s->clamp) {
            scheduler.Record([clamp](vk::CommandBuffer c) { c.setDepthClampEnableEXT(clamp); });
        }
    }
    if (s != nullptr) {
        s->cb_epoch = ep;
        s->poly = poly;
        s->prov = prov;
        s->clip = clip;
        s->neg_one = neg_one;
        s->clamp = clamp;
        s->valid = true;
    }
}

} // namespace Vulkan

namespace Vulkan {
// Per-call context of a draw or dispatch: the pass workers record at once (rasterizer.h).
thread_local Rasterizer::UiTraceDraw Rasterizer::ui_trace_draw{};
thread_local Rasterizer::ReadDraw Rasterizer::read_draw{};
thread_local Rasterizer::CopyControlOverride Rasterizer::copy_control{};
} // namespace Vulkan
