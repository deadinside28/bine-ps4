// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: Rasterizer, resource binding: push data, buffers, vertex and index buffers, and the texture
// binding helper thread.

#include "bbport_button_prompts.h"
#include "shim/bb_env.h"
#include "render/bindless.h"
#include "render/inf_cam_log.h"
#include "render/multi_draw.h"
#include "render/raster_internal.h"
#include "render/subm_consts_shadow.h"
#include "render/shader_replace.h"
#include "render/shader_v2.h"
#include "render/v2_table.h"
#include "render/v2_ready.h"
#include "render/v2_ready_census.h"
#include "render/v2_bind_tables.h"
#include "render/v2_cost.h"
#include "render/v2_set_skip.h"
#include "render/v2_vsharp_bind.h"
#include "render/v2_vsharp_inplace.h"
#include "shader/v2/plan/plan.h"
#include "shader/v2/inject.h"
#include "upscale/motion_history.h"
#include "gnm_lib/bbport_gnm_consts.h"
#include "gnm_lib/bbport_gnm_objects.h"
#include "gnm_lib/bbport_gnm_ready.h"
#include "layer/bblayer_gpu_memory.h"
#include "memory/chunk_epoch.h"
#include "render/pass_mt.h"

#include <algorithm>
#include <bit>
#include <map>
#include <memory>
#include <tuple>

namespace Vulkan {

namespace {
/// The push data's viewport transform: the first viewport's (as the vertex shader applies it
/// with clipping off; one viewport, see ViewportIndex).
Shader::PushData MakeUserData(const Gcn::Regs& bine_regs) {
    const auto& bine_ctl = bine_regs.viewport_control;
    const auto& bine_vp = bine_regs.viewports[0];
    Shader::PushData bine_pushData{};
    bine_pushData.xoffset = bine_ctl.xoffset_enable ? bine_vp.xoffset : 0.f;
    bine_pushData.xscale = bine_ctl.xscale_enable ? bine_vp.xscale : 1.f;
    bine_pushData.yoffset = bine_ctl.yoffset_enable ? bine_vp.yoffset : 0.f;
    bine_pushData.yscale = bine_ctl.yscale_enable ? bine_vp.yscale : 1.f;
    return bine_pushData;
}
} // namespace


const PreparedStage* Rasterizer::FindPreparedStage(const Shader::Info& bine_stage,
                                                   const DrawBindingContext& bine_ctx) const {
    // Sharps a draw-preparation worker read from the same flattened user data.
    if (!bine_ctx.bind_prepared || BbToggle::Disabled(BbToggle::PreparedResources)) {
        return nullptr;
    }
    for (u32 bine_i = 0; bine_i < bine_ctx.bind_prepared->num_stages; ++bine_i) {
        const auto& bine_candidate = bine_ctx.bind_prepared->stages[bine_i];
        if (&bine_candidate.program->info == &bine_stage &&
            bine_candidate.num_images == bine_stage.images.size() &&
            bine_candidate.num_samplers == bine_stage.samplers.size() &&
            bine_candidate.num_buffers == bine_stage.buffers.size()) {
            return &bine_candidate;
        }
    }
    return nullptr;
}

bool Rasterizer::BindHelperWanted() {
    // The helper has no pass-local content context. Keep all image decisions on the pass
    // worker until forwarding that context (and its ownership) is supported.
    if (VideoCore::ImageContent::Enabled()) {
        return false;
    }
    // A spinning helper pays off only with cores to spare (the recording thread spins too).
    static std::atomic<u64> cached{0};
    const u32 ep = bb_env_cache_epoch();
    const u64 tag = u64(ep) ^ 0x80000000ull;
    const u64 cur = cached.load(std::memory_order_acquire);
    if ((cur >> 32) == tag) {
        return (cur & 1u) != 0u;
    }
    const char* bine_env = bb_env("BB_TEXTURE_HELPER");
    const bool wanted = (bine_env != nullptr && bine_env[0] == '1');
    cached.store((tag << 32) | (wanted ? 1ull : 0ull), std::memory_order_release);
    // Measured neutral on 16 threads (docs/parallel_gpu.md): opt-in.
    return wanted;
}

bool Rasterizer::HelperEligible(const Pipeline* bine_pipeline) const {
    if (bine_pipeline->IsCompute() || !bind_helper.Available() || FrameCapture::Active() ||
        BbToggle::Disabled(BbToggle::TextureBindHelper) ||
        BbToggle::Disabled(BbToggle::TextureBindingMemo) ||
        BbToggle::Disabled(BbToggle::UpdateImageFastPath)) {
        return false;
    }
    for (const auto* bine_stage : bine_pipeline->GetStages()) {
        if (!bine_stage) {
            continue;
        }
        // Mip arrays make the descriptor layout depend on the T#s.
        for (const auto& bine_image : bine_stage->images) {
            if (bine_image.mip_fallback_mode != Shader::MipStorageFallbackMode::None) {
                return false;
            }
        }
        // Storage writes invalidate cached images from the buffer side.
        for (const auto& bine_buffer : bine_stage->buffers) {
            if (!bine_buffer.IsSpecial() && bine_buffer.is_written) {
                return false;
            }
        }
    }
    return true;
}

bool Rasterizer::TexturesBindableOnHelper(const Shader::Info& bine_stage,
                                          const PreparedStage* bine_prepared) {
    for (u32 bine_imageIndex = 0; bine_imageIndex < bine_stage.images.size(); ++bine_imageIndex) {
        const auto& bine_imageDesc = bine_stage.images[bine_imageIndex];
        if (bine_imageDesc.is_written) {
            return false;
        }
        const auto bine_tsharp =
            bine_prepared ? bine_prepared->image_sharps[bine_imageIndex] : bine_imageDesc.GetSharp(bine_stage);
        const auto bine_dataFmt = bine_tsharp.GetDataFmt();
        const auto bine_numFmt = bine_tsharp.GetNumberFmt();
        if (bine_tsharp.Address() == 0 || bine_dataFmt == Gcn::DataFormat::FormatInvalid ||
            !memory->IsValidGpuMapping(bine_tsharp.Address(), 0) ||
            !IsKnownFormat(bine_dataFmt, bine_numFmt) ||
            (bine_imageDesc.is_depth &&
             !GcnToVk::IsFormatDepthCompatible(GcnToVk::SurfaceFormat(bine_dataFmt, bine_numFmt)))) {
            continue; // null descriptor
        }
        const auto& bine_entry =
            bine_prepared ? CachedImageDescEntry(bine_tsharp, bine_imageDesc, bine_prepared->image_hashes[bine_imageIndex])
                     : CachedImageDescEntry(bine_tsharp, bine_imageDesc);
        if (!texture_cache.HoldsRangeGeneration(bine_entry.found_generation,
                                                bine_entry.desc.info.guest_address,
                                                bine_entry.desc.info.guest_size)) {
            return false;
        }
        VideoCore::ImageId bine_imageId = bine_entry.found_id;
        auto* bine_image = &texture_cache.GetImage(bine_imageId);
        if (const auto bine_depthImageId = texture_cache.GetAssociatedDepth(*bine_image)) {
            bine_imageId = bine_depthImageId;
            bine_image = &texture_cache.GetImage(bine_imageId);
        }
        // A key guide icon the GPU copied in (never uploaded, so never recognised there).
        if (bine_image->MaybePromptIcon() && prompts->Active()) {
            bine_image->Content().prompt_icon =
                u8(BbPrompts::IconOf(reinterpret_cast<const void*>(bine_image->info.guest_address), 1024));
        }
        if (bine_image->BindingState().needs_rebind || !texture_cache.IsUpToDate(bine_imageId) ||
            scene_targets->Tracks(bine_image->image_uid) || ((bine_image->Content().prompt_icon || bine_image->Content().prompt_atlas) && prompts->Active()) ||
            (upscaler->Enabled() && upscaler->RedirectsSampled(bine_imageId))) {
            return false;
        }
    }
    return true;
}

void Rasterizer::RunTextureTask(void* bine_context) {
    auto& bine_job = *static_cast<TextureTaskJob*>(bine_context);
    auto& bine_self = *bine_job.self;
    auto& bine_ctx = *bine_job.ctx;
    auto& bine_task = bine_ctx.texture_task;
    for (u32 bine_i = 0; bine_i < bine_task.count; ++bine_i) {
        auto& bine_stage = bine_task.stages[bine_i];
        if (!bine_self.TexturesBindableOnHelper(*bine_stage.info, bine_stage.prepared)) {
            return;
        }
        auto bine_binding = bine_stage.binding;
        u32 bine_writeIndex = bine_stage.write_index;
        bine_self.BindTextures(*bine_stage.info, bine_stage.prepared, bine_binding, bine_writeIndex, bine_task.barrier, bine_ctx, true);
        bine_task.completed = bine_i + 1;
    }
}

void Rasterizer::JoinBindHelper(void* bine_context) {
    if (!BindHelper::OnHelper()) {
        static_cast<Rasterizer*>(bine_context)->bind_helper.Join();
    }
}

namespace {
// bbport: BB_RES_STATS=1 (diagnostics) — what the bound shaders read their resource descriptors
// from: user data registers (state the API call set) or tables in memory (SRT walker), by kind,
// per draw and dispatch; printed every 5 s. Measures the step "descriptors read by the GPU"
// (docs/EMULATION_REMOVAL_PLAN.ru.md).
struct ResStats {
    u64 calls = 0, stages = 0, walker_stages = 0, readconst_stages = 0, dma_stages = 0;
    u64 flat_dwords = 0;
    // [kind][source]: kind 0 guest buffers, 1 images, 2 samplers; source 0 registers or
    // immediates, 1 memory (SRT), 2 mixed.
    u64 sharps[3][3]{};
    u64 buffers_written = 0, buffers_formatted = 0, images_written = 0, special_buffers = 0;
    std::unordered_set<u64> shaders, walker_shaders;
};
template <typename Fetch>
int SharpSource(const Fetch& bine_fetch) {
    bool bine_reg = false, bine_mem = false;
    u8 bine_mask = bine_fetch.load_mask;
    for (u32 bine_i = 0; bine_i < bine_fetch.offsets.size(); ++bine_i, bine_mask >>= 1) {
        if (!(bine_mask & 1)) {
            continue;
        }
        (bine_fetch.offsets[bine_i] < Shader::NUM_USER_DATA_REGS ? bine_reg : bine_mem) = true;
    }
    return bine_mem ? (bine_reg ? 2 : 1) : 0;
}
void NoteResStats(const Pipeline* bine_pipeline) {
    static const bool bine_enabled = bb_env_on("BB_RES_STATS");
    if (!bine_enabled) {
        return;
    }
    static std::mutex bine_mutex;
    static ResStats bine_s;
    static auto bine_window = std::chrono::steady_clock::now();
    std::scoped_lock bine_lk{bine_mutex};
    ++bine_s.calls;
    for (const auto* bine_stage : bine_pipeline->GetStages()) {
        if (!bine_stage) {
            continue;
        }
        ++bine_s.stages;
        bine_s.shaders.insert(bine_stage->pgm_hash);
        if (bine_stage->srt_info.walker_func) {
            ++bine_s.walker_stages;
            bine_s.walker_shaders.insert(bine_stage->pgm_hash);
        }
        bine_s.readconst_stages += bine_stage->has_readconst ? 1 : 0;
        bine_s.dma_stages += bine_stage->uses_dma ? 1 : 0;
        bine_s.flat_dwords += bine_stage->srt_info.flattened_bufsize_dw;
        for (const auto& bine_b : bine_stage->buffers) {
            if (bine_b.IsSpecial()) {
                ++bine_s.special_buffers;
                continue;
            }
            ++bine_s.sharps[0][SharpSource(bine_b.sharp_fetch)];
            bine_s.buffers_written += bine_b.is_written;
            bine_s.buffers_formatted += bine_b.is_formatted;
        }
        for (const auto& bine_i : bine_stage->images) {
            ++bine_s.sharps[1][SharpSource(bine_i.sharp_fetch)];
            bine_s.images_written += bine_i.is_written;
        }
        for (const auto& bine_smp : bine_stage->samplers) {
            ++bine_s.sharps[2][SharpSource(bine_smp.sharp_fetch)];
        }
    }
    const auto bine_now = std::chrono::steady_clock::now();
    const double bine_seconds = std::chrono::duration<double>(bine_now - bine_window).count();
    if (bine_seconds < 5.0) {
        return;
    }
    bine_window = bine_now;
    const double bine_c = std::max<double>(1, bine_s.calls);
    std::printf("Resource stats: %.0f binds/s, %.2f stages/bind, %.2f with SRT walker (%zu of %zu "
                "shaders), readconst %.2f, dma %.2f, flat %.1f dw/bind; per bind: buffers "
                "reg %.2f mem %.2f mixed %.2f (written %.2f, formatted %.2f, special %.2f), "
                "images reg %.2f mem %.2f mixed %.2f (written %.2f), samplers reg %.2f mem %.2f "
                "mixed %.2f\n",
                bine_s.calls / bine_seconds, bine_s.stages / bine_c, bine_s.walker_stages / bine_c, bine_s.walker_shaders.size(),
                bine_s.shaders.size(), bine_s.readconst_stages / bine_c, bine_s.dma_stages / bine_c, bine_s.flat_dwords / bine_c,
                bine_s.sharps[0][0] / bine_c, bine_s.sharps[0][1] / bine_c, bine_s.sharps[0][2] / bine_c, bine_s.buffers_written / bine_c,
                bine_s.buffers_formatted / bine_c, bine_s.special_buffers / bine_c, bine_s.sharps[1][0] / bine_c,
                bine_s.sharps[1][1] / bine_c, bine_s.sharps[1][2] / bine_c, bine_s.images_written / bine_c, bine_s.sharps[2][0] / bine_c,
                bine_s.sharps[2][1] / bine_c, bine_s.sharps[2][2] / bine_c);
    bine_s = {};
}
} // namespace


bool Rasterizer::BindResources(const Pipeline* bine_pipeline, DrawBindingContext& bine_ctx) {
    BB_SECTION(BindResources);
    BB_V2_COST_SCOPE(Prepare);
    if (bine_pipeline->UsesReady()) {
        bine_ctx.push_data = MakeUserData(Regs());
        PrepareReadyResources(*bine_pipeline, bine_ctx);
        return true;
    }
    // BB_V2_BINDLESS: the slot acquisitions below retire at the tick of the submission that will
    // carry this draw. Set-skip replays a stage's descriptor writes, which never name the set-1
    // arrays: a bindless stage takes the full binder instead.
    bine_ctx.bindless_push = {};
    bine_ctx.bindless_descriptor_written = false;
    // A table draw's row has to be written from this draw's V# entries; a replayed stage would
    // name the previous draw's row half.
    const bool bine_setSkip =
        V2SetSkip::SkipEnabled() && !bine_pipeline->HasBindless() && !bine_pipeline->UsesTable();
    if (bine_pipeline->HasBindless()) {
        Bindless::NotifyTick(scheduler.CurrentTick());
    }
    if (bine_setSkip) {
        V2SetSkip::BeginDraw(&bine_ctx, *bine_pipeline);
    }
    if (V2SetSkip::SkipEnabled() && bine_pipeline->IsCompute()) {
        // A dispatch may write guest memory or an image a later draw's descriptor names: memos
        // captured before it must not be replayed. (Placed here so every dispatch path, v2 or
        // old, invalidates.)
        V2SetSkip::Invalidate();
    }
    // The preparation phase fills the context; no command is recorded here (barriers the
    // transitions queue are flushed by the record phase at the point they were flushed before).
    // Slice 2 ownership: preparation still mutates shared state - BufferCache (ObtainBuffer,
    // LayerPagedRecord, DMA sync, fault flags), TextureCache (Image::binding, lookup memos),
    // the Rasterizer image_desc_cache/texture_sets/target memo, queued barriers in Runtime, and
    // (uploads or BB_UI_TEXTURE_LOG) the command stream via the scheduler. They need per-thread
    // or locked access before preparation runs on another thread.
    auto& bine_setWriteIndex = bine_ctx.set_write_index;
    auto& bine_setWrites = bine_ctx.set_writes;
    auto& bine_bufferInfos = bine_ctx.buffer_infos;
    auto& bine_imageInfos = bine_ctx.image_infos;
    auto& bine_pushData = bine_ctx.push_data;
    auto& bine_modPush = bine_ctx.mod_push;
    auto& bine_needsBarrier = bine_ctx.needs_barrier;
    auto& bine_drawInputs = bine_ctx.draw_inputs;
    auto& bine_samplerLodBias = bine_ctx.sampler_lod_bias;
    auto& bine_pipelineIsCompute = bine_ctx.pipeline_is_compute;
    auto& bine_task = bine_ctx.texture_task;
    NoteResStats(bine_pipeline);
    // BB_EXP_BARRIER_ALL=1 (experiment): a full memory barrier before every draw and dispatch.
    static const bool bine_barrierAll = bb_env("BB_EXP_BARRIER_ALL") != nullptr;
    if (bine_barrierAll) {
        runtime.AccessGlobal(vk::PipelineStageFlagBits2::eAllCommands, vk::AccessFlagBits2::eShaderWrite);
        bine_needsBarrier = true;
    }
    {
        // bbport BB_HLE_STATS=1 (diagnostics): how often the compute shader substitutions fire.
        static const bool bine_hleStats = bb_env("BB_HLE_STATS") != nullptr;
        const bool bine_hleChecked = std::exchange(bine_ctx.compute_hle_checked, false);
        if (!bine_hleChecked || bine_hleStats) {
            // BB_HLE_OFF=mask (experiment): 1 image copy, 2 metadata clear, 4 image clear run as the
            // game's shaders.
            static const u32 bine_hleOff = [] {
                const char* bine_env = bb_env("BB_HLE_OFF");
                return bine_env ? u32(std::strtoul(bine_env, nullptr, 0)) : 0u;
            }();
            static const bool bine_copyLog = bb_env("BB_IMAGE_COPY_LOG") != nullptr;
            if ((bine_hleOff & 1) && bine_copyLog) {
                IsComputeImageCopy(bine_pipeline, true);
            }
            const int bine_which = !(bine_hleOff & 1) && IsComputeImageCopy(bine_pipeline)   ? 1
                              : !(bine_hleOff & 2) && IsComputeMetaClear(bine_pipeline) ? 2
                              : !(bine_hleOff & 4) && IsComputeImageClear(bine_pipeline) ? 3
                                                                                 : 0;
            if (bine_hleStats) {
                static std::array<u64, 4> bine_counts{};
                static u64 bine_flatCopy = 0, bine_flatClear = 0, bine_flatBytes = 0, bine_flatBlocked = 0;
                static auto bine_last = std::chrono::steady_clock::now();
                ++bine_counts[bine_which];
                if (std::chrono::steady_clock::now() - bine_last > std::chrono::seconds(5)) {
                    bine_last = std::chrono::steady_clock::now();
                    const u64 bine_copy = BbStats::hle_flatbuf_copy.load(std::memory_order_relaxed);
                    const u64 bine_clear = BbStats::hle_flatbuf_clear.load(std::memory_order_relaxed);
                    const u64 bine_bytes = BbStats::hle_flatbuf_bytes.load(std::memory_order_relaxed);
                    const u64 bine_blocked = BbStats::hle_flatbuf_blocked.load(std::memory_order_relaxed);
                    std::printf("HLE stats (5 s): image copy %llu, meta clear %llu, image clear %llu, "
                                "other binds %llu; flatbuf copy %llu, clear %llu, %llu bytes, "
                                "blocked %llu\n",
                                (unsigned long long)bine_counts[1], (unsigned long long)bine_counts[2],
                                (unsigned long long)bine_counts[3], (unsigned long long)bine_counts[0],
                                (unsigned long long)(bine_copy - bine_flatCopy),
                                (unsigned long long)(bine_clear - bine_flatClear),
                                (unsigned long long)(bine_bytes - bine_flatBytes),
                                (unsigned long long)(bine_blocked - bine_flatBlocked));
                    bine_counts = {};
                    bine_flatCopy = bine_copy;
                    bine_flatClear = bine_clear;
                    bine_flatBytes = bine_bytes;
                    bine_flatBlocked = bine_blocked;
                }
            }
            if (bine_which) {
                return false;
            }
        }
    }

    // bbport: G-buffer passes sample material textures with the temporal upscaler's negative
    // bias, so it restores the detail of the output's mip level (FSR guides: log2(render /
    // output) - 1; TemporalUpscaler::SceneMipBias). Shadows, post-processing and UI keep the
    // guest's bias.
    bine_samplerLodBias = 0.0f;
    bine_pipelineIsCompute = bine_pipeline->IsCompute();
    if (!bine_pipeline->IsCompute() && !BbToggle::Disabled(BbToggle::SceneMipBias) &&
        std::popcount(static_cast<const GraphicsPipeline*>(bine_pipeline)->GetGraphicsKey().mrt_mask &
                      0xff) >= 5) {
        bine_samplerLodBias = upscaler->SceneMipBias();
        static float bine_reported = 0.0f;
        if (bine_samplerLodBias != bine_reported) {
            bine_reported = bine_samplerLodBias;
            std::printf("Upscaler: scene texture LOD bias %.2f\n", bine_samplerLodBias);
        }
    }
    V2Ready::SetSceneMipBias(
        (!BbToggle::Disabled(BbToggle::SceneMipBias) && upscaler) ? upscaler->SceneMipBias() : 0.0f);
    bine_ctx.ClearDescriptorWrites();
    if (bine_pipeline->UsesTable()) {
        // Entries a stage's plan does not use (or a V# that failed below) must not name the
        // previous draw's buffer.
        bine_ctx.table_address.fill(0);
        bine_ctx.table_size.fill(0);
        bine_ctx.table_complete = true;
    }

    bool bine_usesDma = false;

    static const bool bine_stats = bb_env("BB_FRAME_STATS") != nullptr;
    if (bine_stats && ((helper_full + helper_partial + helper_serial) & 1023) == 0) {
        static auto bine_window = std::chrono::steady_clock::now();
        const auto bine_now = std::chrono::steady_clock::now();
        if (bine_now - bine_window >= std::chrono::seconds(5)) {
            bine_window = bine_now;
            const double bine_forks = std::max<double>(1, helper_full + helper_partial);
            std::printf("Texture helper: %llu binds in parallel, %llu partly, %llu serial; "
                        "per fork %.0f cycles helper task, %.0f cycles GPU thread wait\n",
                        static_cast<unsigned long long>(helper_full),
                        static_cast<unsigned long long>(helper_partial),
                        static_cast<unsigned long long>(helper_serial),
                        bind_helper.task_cycles.exchange(0) / bine_forks,
                        bind_helper.wait_cycles / bine_forks);
            bind_helper.wait_cycles = 0;
            helper_full = helper_partial = helper_serial = 0;
        }
    }

    // Bind resource buffers and textures.
    Shader::Backend::Bindings bine_binding{};
    bine_pushData = MakeUserData(Regs());
    if (bine_pipeline->HasModPush()) {
        bine_modPush = bine_pipeline->ModPush();
        GcnV2::Inject::ApplyLiveParams(bine_modPush.params);
        bine_modPush.clock[0] = GcnV2::Inject::Seconds();
    }
    // A replacement's verify variant counts into a buffer whose device address travels in two
    // push words the captured program never reads (the shader's SortGuard).
    if (bine_pipelineIsCompute &&
        ShaderReplace::VerifyFor(bine_pipeline->GetStage(Shader::SwStage::Compute).pgm_hash)) {
        const vk::DeviceAddress bine_guard = ShaderReplace::GuardAddress(instance);
        bine_pushData.motion_param = static_cast<u32>(bine_guard);
        bine_pushData.scene_size = static_cast<u32>(bine_guard >> 32);
    }
    if (bine_pipeline->V2Stages() != 0 || !HelperEligible(bine_pipeline)) {
        ++helper_serial;
        BB_V2_COST_SCOPE(Binder);
        for (const auto* bine_stage : bine_pipeline->GetStages()) {
            if (!bine_stage) {
                continue;
            }
            const u32 bine_stageIndex = u32(bine_stage->sw_stage);
            if ((bine_pipeline->V2Stages() & (1u << bine_stageIndex)) != 0) {
                if (bine_stage->sw_stage == Shader::SwStage::TessellationControl) {
                    VsharpBind::NoteDrawBind(*bine_pipeline);
                }
                // One call into the v2 binder: the Plan descriptors (sampled images, samplers,
                // constant tables), the stage's packed user-data slots and its flattened record.
                // The user-data slots start where the old backend's do: a vertex stage from the
                // top of the push block down, so one translation serves every pixel shader.
                const bool bine_vertex = bine_stage->sw_stage == Shader::SwStage::Vertex;
                const auto bine_before = bine_binding;
                bine_binding = Shader::Backend::StageStart(bine_vertex, bine_binding);
                // The worker-read sharps of this stage (docs/parallel_gpu.md): the v2 binder
                // resolves each V# itself, but when the prepared stage validated, its sharps
                // are the same words and save the guest read per buffer.
                const PreparedStage* bine_prepared = FindPreparedStage(*bine_stage, bine_ctx);
                if (bine_setSkip && !bine_pipelineIsCompute &&
                    V2StageReusable(bine_ctx, *bine_pipeline, *bine_stage, bine_stageIndex)) {
                    if (bine_stage->V2PacksUserData()) {
                        bine_stage->PushUd(bine_binding, bine_pushData);
                    }
                    {
                        BB_SECTION(V2Bind);
                        V2ReplayStage(bine_ctx, *bine_stage, bine_stageIndex, bine_setWriteIndex, bine_usesDma,
                                      (bine_pipeline->V2FlatStages() & (1u << bine_stageIndex)) != 0);
                    }
                } else {
                    BB_SECTION(V2Bind);
                    BindV2Descriptors(*bine_pipeline, *bine_stage, bine_stageIndex,
                                      bine_pipeline->V2Descriptors(bine_stageIndex), bine_binding, bine_pushData,
                                      bine_usesDma, bine_setWriteIndex, bine_prepared, bine_ctx);
                }
                if (bine_vertex) {
                    bine_binding = bine_before;
                }
                continue;
            }
            bine_setWrites.resize(bine_setWrites.size() + bine_stage->buffers.size() + bine_stage->images.size() +
                              bine_stage->samplers.size());
            const bool bine_vertex = bine_stage->sw_stage == Shader::SwStage::Vertex;
            const auto bine_before = bine_binding;
            bine_binding = Shader::Backend::StageStart(bine_vertex, bine_binding);
            bine_stage->PushUd(bine_binding, bine_pushData);
            const PreparedStage* bine_prepared = FindPreparedStage(*bine_stage, bine_ctx);
            BindBuffers(*bine_stage, bine_prepared, bine_binding, bine_pushData, bine_setWriteIndex, bine_ctx);
            BindTextures(*bine_stage, bine_prepared, bine_binding, bine_setWriteIndex, bine_needsBarrier, bine_ctx);
            bine_usesDma |= bine_stage->uses_dma;
            if (bine_vertex) {
                bine_binding = bine_before;
            }
        }
    } else {
        // bbport: textures on the helper, buffers here. Without mip arrays every stage's
        // descriptors are [buffers][images][samplers], one each, so both sides know their
        // binding numbers and descriptor write slots up front.
        struct BufferStage {
            const Shader::Info* info;
            const PreparedStage* prepared;
            Shader::Backend::Bindings binding;
            u32 write_index;
        };
        std::array<BufferStage, Shader::MaxStageTypes> bine_bufferStages;
        bine_task.count = 0;
        bine_task.completed = 0;
        bine_task.barrier = false;
        for (const auto* bine_stage : bine_pipeline->GetStages()) {
            if (!bine_stage) {
                continue;
            }
            const u32 bine_numBuffers = static_cast<u32>(bine_stage->buffers.size());
            const u32 bine_numDescriptors =
                bine_numBuffers + static_cast<u32>(bine_stage->images.size() + bine_stage->samplers.size());
            bine_setWrites.resize(bine_setWrites.size() + bine_numDescriptors);
            const bool bine_vertex = bine_stage->sw_stage == Shader::SwStage::Vertex;
            const auto bine_before = bine_binding;
            bine_binding = Shader::Backend::StageStart(bine_vertex, bine_binding);
            bine_stage->PushUd(bine_binding, bine_pushData);
            const PreparedStage* bine_prepared = FindPreparedStage(*bine_stage, bine_ctx);
            bine_bufferStages[bine_task.count] = {bine_stage, bine_prepared, bine_binding, bine_setWriteIndex};
            auto bine_textureBinding = bine_binding;
            Shader::Backend::SkipSlots(bine_textureBinding.buffer, bine_numBuffers);
            bine_textureBinding.unified += bine_numBuffers;
            bine_task.stages[bine_task.count] = {bine_stage, bine_prepared, bine_textureBinding,
                                       bine_setWriteIndex + bine_numBuffers};
            ++bine_task.count;
            Shader::Backend::SkipSlots(bine_binding.buffer, bine_numBuffers);
            bine_binding.unified += bine_numDescriptors;
            if (bine_vertex) {
                bine_binding = bine_before;
            }
            bine_setWriteIndex += bine_numDescriptors;
            bine_usesDma |= bine_stage->uses_dma;
        }
        // The helper fills the same context this call prepared (a worker's slot in slice 2b).
        TextureTaskJob bine_job{this, &bine_ctx};
        bind_helper.Fork(&RunTextureTask, &bine_job);
        for (u32 bine_i = 0; bine_i < bine_task.count; ++bine_i) {
            auto& bine_stage = bine_bufferStages[bine_i];
            BindBuffers(*bine_stage.info, bine_stage.prepared, bine_stage.binding, bine_pushData, bine_stage.write_index, bine_ctx);
        }
        if (bine_drawInputs.pending && !BbToggle::Disabled(BbToggle::EarlyDrawInputs)) {
            ResolveVertexBuffers(bine_drawInputs.pipeline, bine_drawInputs.prepared, bine_ctx);
            if (bine_drawInputs.is_indexed) {
                ResolveIndexBuffer(bine_drawInputs.index_offset, bine_ctx);
            }
            bine_drawInputs.resolved = true;
        }
        bind_helper.Join();
        bine_needsBarrier |= bine_task.barrier;
        ++(bine_task.completed == bine_task.count ? helper_full
                                        : bine_task.completed ? helper_partial : helper_serial);
        // Stages the helper left (an image needing work that records commands).
        for (u32 bine_i = bine_task.completed; bine_i < bine_task.count; ++bine_i) {
            auto& bine_stage = bine_task.stages[bine_i];
            u32 bine_writeIndex = bine_stage.write_index;
            BindTextures(*bine_stage.info, bine_stage.prepared, bine_stage.binding, bine_writeIndex, bine_needsBarrier, bine_ctx);
        }
    }

    if (bine_usesDma) {
        buffer_cache.SynchronizeDmaBuffers();
        fault_process_pending = true;
    }

    if (bine_setSkip && bine_pipeline->V2Stages() != 0) {
        V2SetSkip::FinishDraw(*bine_pipeline, bine_pipeline->IsCompute(), bine_pushData);
    }

    return true;
}

u64 Rasterizer::DrawBindingContext::Digest() const {
    // A canonical digest of everything the record phase consumes. Pointers are resolved to the
    // descriptor contents they point into, so a copy of the context digests equal.
    u64 bine_h = 0x9E3779B97F4A7C15ull;
    const auto bine_mix = [&bine_h](const void* bine_data, size_t bine_size) {
        if (bine_size) {
            bine_h = XXH3_64bits_withSeed(bine_data, bine_size, bine_h);
        }
    };
    bine_mix(&push_data, sizeof(push_data));
    bine_mix(&mod_push, sizeof(mod_push));
    bine_mix(&bindless_push, sizeof(bindless_push));
    const std::array<u64, 6> bine_state{u64(needs_barrier), u64(attachment_feedback_loop),
                                   u64(pipeline_is_compute),
                                   u64(std::bit_cast<u32>(sampler_lod_bias)),
                                   u64(set_writes.size()), u64(set_write_index)};
    bine_mix(bine_state.data(), sizeof(bine_state));
    for (const auto& bine_write : set_writes) {
        // dstSet is assigned by the record phase when push descriptors are unavailable.
        const std::array<u64, 4> bine_fields{u64(bine_write.dstBinding), u64(bine_write.dstArrayElement),
                                       u64(bine_write.descriptorCount),
                                       static_cast<u64>(bine_write.descriptorType)};
        bine_mix(bine_fields.data(), sizeof(bine_fields));
        if (bine_write.pImageInfo && bine_write.descriptorCount) {
            bine_mix(bine_write.pImageInfo, bine_write.descriptorCount * sizeof(vk::DescriptorImageInfo));
        }
        if (bine_write.pBufferInfo && bine_write.descriptorCount) {
            bine_mix(bine_write.pBufferInfo, bine_write.descriptorCount * sizeof(vk::DescriptorBufferInfo));
        }
    }
    bine_mix(image_infos.data(), image_infos.size() * sizeof(vk::DescriptorImageInfo));
    bine_mix(buffer_infos.data(), buffer_infos.size() * sizeof(vk::DescriptorBufferInfo));
    bine_mix(constant_table_infos.data(),
        constant_table_infos.size() * sizeof(vk::DescriptorBufferInfo));
    for (const auto bine_id : bound_images) {
        bine_mix(&bine_id, sizeof(bine_id));
    }
    for (const auto& bine_binding : bound_buffers) {
        const std::array<u64, 5> bine_fields{
            bine_binding.buffer ? u64(VkBuffer(bine_binding.buffer->Handle())) : 0, bine_binding.offset,
            u64(bine_binding.size), u64(bine_binding.is_written), u64(bine_binding.guest)};
        bine_mix(bine_fields.data(), sizeof(bine_fields));
    }
    for (const auto& [id, desc] : cb_descs) {
        const std::array<u64, 2> bine_target{u64(id.index), u64(desc.view_info.range.base.level)};
        bine_mix(bine_target.data(), sizeof(bine_target));
    }
    bine_mix(&db_desc.first.index, sizeof(db_desc.first.index));
    bine_mix(&index_bind, sizeof(index_bind));
    bine_mix(vertex_binds.host_buffers.data(),
        vertex_binds.num_buffers * sizeof(vertex_binds.host_buffers[0]));
    bine_mix(vertex_binds.host_offsets.data(),
        vertex_binds.num_buffers * sizeof(vertex_binds.host_offsets[0]));
    bine_mix(vertex_binds.host_sizes.data(),
        vertex_binds.num_buffers * sizeof(vertex_binds.host_sizes[0]));
    bine_mix(vertex_binds.host_strides.data(),
        vertex_binds.num_buffers * sizeof(vertex_binds.host_strides[0]));
    return bine_h;
}

bool Rasterizer::DrawBindingContext::Validate() const {
    const auto bine_within = [](const auto* bine_p, u32 bine_count, const auto& bine_array) {
        return bine_p >= bine_array.data() && bine_p + bine_count <= bine_array.data() + bine_array.size();
    };
    for (const auto& bine_write : set_writes) {
        if (bine_write.pImageInfo && bine_write.descriptorCount &&
            !bine_within(bine_write.pImageInfo, bine_write.descriptorCount, image_infos)) {
            return false;
        }
        if (bine_write.pBufferInfo && bine_write.descriptorCount &&
            !bine_within(bine_write.pBufferInfo, bine_write.descriptorCount, buffer_infos) &&
            !bine_within(bine_write.pBufferInfo, bine_write.descriptorCount, constant_table_infos)) {
            return false;
        }
    }
    return set_write_index == static_cast<u32>(set_writes.size()) &&
           image_binding_entries.size() <= image_bindings.size();
}

std::atomic<u64> Rasterizer::split_prepare_records{0};

void Rasterizer::RecordDrawBindings(const Pipeline& bine_pipeline, DrawBindingContext& bine_ctx) {
    BB_SECTION(PipelineBind);
    V2Cost::Draw();
    if (V2ReadyCensus::Enabled()) {
        V2ReadyCensus::NoteNonReadyDraw(bine_pipeline, BbGnmReady::HasAdmittedDraw());
    }
    if (bine_pipeline.UsesReady()) {
        RecordReadyBindings(bine_pipeline, bine_ctx);
        return;
    }
    if (ShaderV2::ReadyWanted() && !bine_pipeline.IsCompute()) V2Ready::NoteReadyDraw(false);
    // The record phase: the prepared push constants and descriptor writes go to the command
    // stream here. (Dynamic state, the vertex/index binds and the barrier flush are recorded by
    // BeginDraw, EmitVertexBuffers/EmitIndexBuffer and the draw's flush, from the same context.)
    if (bine_pipeline.HasBindless()) {
        Bindless::NotifyTick(scheduler.CurrentTick());
        // Counted here, where the draw is actually recorded: preparation may bind a v2 pipeline.
        BbStats::v2_bindless_draws.fetch_add(1, std::memory_order_relaxed);
        if (!bine_ctx.bindless_descriptor_written) {
            BbStats::v2_bindless_stable_draws.fetch_add(1, std::memory_order_relaxed);
        }
    } else if (BbStats::enabled && bine_pipeline.V2Stages() != 0) {
        // The census of step 1: the same draws the frame stats count as v2 minus bindless, by
        // the pipeline's first refusal reason.
        const auto bine_reason = u32(bine_pipeline.BindlessRefusalReason());
        if (bine_reason < BbStats::v2_bindless_refusals.size()) {
            BbStats::v2_bindless_refusals[bine_reason].fetch_add(1, std::memory_order_relaxed);
        }
    }
    // BB_V2_BINDLESS image census: one v2 draw whose fragment stage keeps a sampled image on
    // set 0, by the first class that does. Per pipeline, so a memo hit or a set-skip replay
    // cannot hide it.
    if (const u8 bine_miss_mask = bine_pipeline.BindlessImageMissMask(); bine_miss_mask != 0) {
        const u32 bine_miss = std::countr_zero(u32(bine_miss_mask)) + 1;
        if (bine_miss < BbStats::v2_bindless_image_misses.size()) {
            BbStats::v2_bindless_image_misses[bine_miss].fetch_add(1,
                                                                   std::memory_order_relaxed);
        }
    }
    u32 bine_tableRow = ~0u;
    if (bine_pipeline.UsesTable()) {
        // The row is this draw's complete push block plus its V# {address, size} entries; the
        // push constant only names the row. Written here, where the draw is recorded, so a
        // worker's prepared bindings never point at another draw's row.
        std::array<V2Table::Entry, Shader::AbiV2::TableEntries> bine_entries{};
        for (u32 bine_i = 0; bine_i < bine_entries.size(); ++bine_i) {
            bine_entries[bine_i].address = bine_ctx.table_address[bine_i];
            bine_entries[bine_i].size = bine_ctx.table_size[bine_i];
        }
        bine_tableRow = V2Table::WriteRow(bine_ctx.push_data, bine_entries);
        bine_ctx.table_row = bine_tableRow;
        BbStats::v2_table_draws.fetch_add(1, std::memory_order_relaxed);
        if (bine_ctx.table_complete) {
            BbStats::v2_table_full_draws.fetch_add(1, std::memory_order_relaxed);
        }
    }
    {
        BB_V2_COST_SCOPE(Record);
        bine_pipeline.BindResources(bine_ctx.set_writes, bine_ctx.push_data,
                               {bine_ctx.image_infos.data(), bine_ctx.image_infos.size()},
                               {bine_ctx.buffer_infos.data(), bine_ctx.buffer_infos.size()},
                               {bine_ctx.constant_table_infos.data(), bine_ctx.constant_table_infos.size()},
                               bine_pipeline.HasModPush() ? &bine_ctx.mod_push : nullptr,
                               bine_pipeline.HasBindless() ? &bine_ctx.bindless_push : nullptr, bine_tableRow);
    }
}

bool Rasterizer::DrawSplitWanted() {
    static const bool bine_verify = [] {
        const char* bine_env = bb_env("BB_DRAW_SPLIT");
        return bine_env && std::strcmp(bine_env, "verify") == 0;
    }();
    return bine_verify;
}

[[gnu::noinline, gnu::cold]] void Rasterizer::CaptureDrawSplit(const DrawBindingContext& bine_ctx) {
    split_prepared = bine_ctx;
    // The descriptor writes point into the context's own info arrays. Rebase them into the
    // snapshot's arrays, so the bytes Digest() reads do not depend on the live context. (The
    // buffers and cache entries the snapshot names stay borrowed, as in the live context; the
    // recording thread keeps them alive until the check.)
    const auto bine_rebase = [](auto*& bine_p, const auto& bine_from, auto& bine_to) {
        if (bine_p >= bine_from.data() && bine_p < bine_from.data() + bine_from.size()) {
            bine_p = bine_to.data() + (bine_p - bine_from.data());
        }
    };
    for (auto& bine_write : split_prepared.set_writes) {
        if (bine_write.pImageInfo) {
            bine_rebase(bine_write.pImageInfo, bine_ctx.image_infos, split_prepared.image_infos);
        }
        if (bine_write.pBufferInfo) {
            bine_rebase(bine_write.pBufferInfo, bine_ctx.buffer_infos, split_prepared.buffer_infos);
        }
    }
}

[[gnu::noinline, gnu::cold]] void Rasterizer::CheckDrawSplit(const DrawBindingContext& bine_ctx) {
    static std::atomic<u64> bine_draws{0}, bine_mismatches{0};
    static std::atomic<u64> bine_prepareRecords{0};
    static std::mutex bine_mutex;
    const u64 bine_now = bine_ctx.Digest();
    const bool bine_same = bine_now == split_prepared.Digest() && bine_ctx.Validate();
    ++bine_draws;
    if (!bine_same) {
        ++bine_mismatches;
        std::scoped_lock bine_lock{bine_mutex};
        if (bine_mismatches.load() <= 20) {
            std::printf("Draw split: context changed during recording (%016llx vs %016llx, "
                        "valid %d)\n",
                        (unsigned long long)bine_now, (unsigned long long)split_prepared.Digest(),
                        int(bine_ctx.Validate()));
        }
    }
    const u64 bine_preparedRecords =
        split_prepare_records.exchange(0, std::memory_order_relaxed);
    bine_prepareRecords += bine_preparedRecords;
    static auto bine_window = std::chrono::steady_clock::now();
    const auto bine_wall = std::chrono::steady_clock::now();
    if (bine_wall - bine_window < std::chrono::seconds(5)) {
        return;
    }
    bine_window = bine_wall;
    std::printf("Draw split: %llu draws verified, %llu mismatches, %llu preparations recorded "
                "commands\n",
                (unsigned long long)bine_draws.load(), (unsigned long long)bine_mismatches.load(),
                (unsigned long long)bine_prepareRecords.load());
}



void Rasterizer::BindVertexBuffers(const GraphicsPipeline* bine_pipeline, DrawBindingContext& bine_ctx,
                                   const PreparedDraw* bine_prepared) {
    ResolveVertexBuffers(bine_pipeline, bine_prepared, bine_ctx);
    EmitVertexBuffers(bine_ctx);
}

void Rasterizer::EmitVertexBuffers(const DrawBindingContext& bine_ctx) {
    BB_SECTION(EmitVertexBuffers);
    const auto& bine_v = bine_ctx.vertex_binds;
    // bbport: only the used entries go into the recording chunk (the static vectors hold 32 of
    // each: ~3 KiB copied per draw).
    const bool bine_dynamicInput = instance.IsVertexInputDynamicState();
    const u32 bine_numBuffers = bine_v.num_buffers;
    if (MultiDrawEmitVertexBuffers(
            scheduler, bine_dynamicInput,
            {bine_v.bindings.data(), bine_v.bindings.size()},
            {bine_v.attributes.data(), bine_v.attributes.size()},
            {bine_v.host_buffers.data(), bine_numBuffers},
            {bine_v.host_offsets.data(), bine_numBuffers},
            {bine_v.host_sizes.data(), bine_numBuffers},
            {bine_v.host_strides.data(), bine_numBuffers})) {
        return;
    }
    scheduler.ReserveRecordData(
        bine_v.bindings.size() * sizeof(bine_v.bindings[0]) + bine_v.attributes.size() * sizeof(bine_v.attributes[0]) +
        bine_numBuffers * (sizeof(vk::Buffer) + 3 * sizeof(vk::DeviceSize)) + 128);
    if (bine_dynamicInput) {
        scheduler.Record([bine_bindings = scheduler.RecordData(std::span<const vk::VertexInputBindingDescription2EXT>{bine_v.bindings.data(), bine_v.bindings.size()}),
                          bine_attributes = scheduler.RecordData(std::span<const vk::VertexInputAttributeDescription2EXT>{
                              bine_v.attributes.data(), bine_v.attributes.size()})](
                             vk::CommandBuffer bine_cmdbuf) {
            bine_cmdbuf.setVertexInputEXT(bine_bindings, bine_attributes);
        });
    }
    if (bine_numBuffers == 0) {
        return;
    }
    const auto bine_buffers = scheduler.RecordData(std::span<const vk::Buffer>{bine_v.host_buffers.data(), bine_numBuffers});
    const auto bine_offsets = scheduler.RecordData(std::span<const vk::DeviceSize>{bine_v.host_offsets.data(), bine_numBuffers});
    if (bine_dynamicInput) {
        scheduler.Record([bine_numBuffers, bine_buffers, bine_offsets](vk::CommandBuffer bine_cmdbuf) {
            bine_cmdbuf.bindVertexBuffers(0, bine_numBuffers, bine_buffers.data(), bine_offsets.data());
        });
        return;
    }
    const auto bine_sizes = scheduler.RecordData(std::span<const vk::DeviceSize>{bine_v.host_sizes.data(), bine_numBuffers});
    const auto bine_strides = scheduler.RecordData(std::span<const vk::DeviceSize>{bine_v.host_strides.data(), bine_numBuffers});
    scheduler.Record([bine_numBuffers, bine_buffers, bine_offsets, bine_sizes, bine_strides](vk::CommandBuffer bine_cmdbuf) {
        bine_cmdbuf.bindVertexBuffers2(0, bine_numBuffers, bine_buffers.data(), bine_offsets.data(), bine_sizes.data(),
                                  bine_strides.data());
    });
}
} // namespace Vulkan
