// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: GPL-3.0-or-later
// Thin C++20 adapter layer for `bine-ps4/gpu/upscale/*` over `<bine/gpu_upscale_abi.h>`.
// Preserves all Bloodborne/PS4 guest heuristics, `VideoCore::Image`/`Runtime::Transit` state
// transitions, and `BB_*` environment switches while delegating GPU engines to `libbine_core.so`.
#ifndef VK_ENABLE_BETA_EXTENSIONS
#define VK_ENABLE_BETA_EXTENSIONS
#endif
#define BINE_GPU_UPSCALE_ABI_INCLUDE_VULKAN 1
#include <bine/gpu_upscale_abi.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "bbport_guest_hooks.h"
#include "bbport_settings.h"
#include "bbport_toggles.h"
#include "render/bindless.h"
#include "render/game_vk_recorder.h"
#include "render/runtime.h"
#include "render/scheduler.h"
#include "render/v2_ready.h"
#include "render/v2_set_skip.h"
#include "render/vk_frame_capture.h"
#include "render/vk_gpu_profiler.h"
#include "render/vk_submit_sync.h"
#include "render/worker_command_stream.h"
#include "shim/bb_env.h"
#include "shim/bine_host_bridge.h"
#include "textures/texture_cache.h"
#include "upscale/camera_matrices.h"
#include "upscale/ffx_shaders.h"
#include "upscale/fg_profile.h"
#include "upscale/fsr411/fsr411.h"
#include "upscale/motion_history.h"
#include "upscale/ui_composition.h"
#include "upscale/upscale_vk_helpers.h"
#include "upscale/upscaler_hints.h"
#include "upscale/v2_camera_tracker.h"
#include "upscale/vk_camera_motion.h"
#include "upscale/vk_dlss.h"
#include "upscale/vk_frame_generation.h"
#include "upscale/vk_fsr4.h"
#include "upscale/vk_fsr_amd.h"
#include "upscale/vk_object_motion.h"
#include "upscale/vk_scene_resolution.h"
#include "upscale/vk_smaa.h"
#include "upscale/vk_temporal_upscaler.h"
#include "upscale/vk_vbao.h"
#include "vulkan/instance.h"

namespace {

inline const BineGpuUpscaleApi* Api() noexcept {
    static const BineGpuUpscaleApi* cached = bine_gpu_upscale_get_api();
    return cached;
}

BineUpscaleSyncOps MakeSyncOps(Vulkan::Scheduler* sched) noexcept {
    BineUpscaleSyncOps ops{};
    ops.struct_size = sizeof(ops);
    ops.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    ops.user_data = sched;
    if (!sched) {
        return ops;
    }
    ops.current_tick = [](void* u) -> uint64_t {
        return static_cast<Vulkan::Scheduler*>(u)->CurrentTick();
    };
    ops.is_tick_free = [](void* u, uint64_t t) -> int32_t {
        return static_cast<Vulkan::Scheduler*>(u)->IsFree(t) ? 1 : 0;
    };
    ops.wait_tick = [](void* u, uint64_t t) { static_cast<Vulkan::Scheduler*>(u)->Wait(t); };
    ops.wait_submitted_work = [](void* u) {
        static_cast<Vulkan::Scheduler*>(u)->WaitSubmittedWork();
    };
    ops.finish = [](void* u) { static_cast<Vulkan::Scheduler*>(u)->Finish(); };
    ops.flush = [](void* u) -> uint64_t { return static_cast<Vulkan::Scheduler*>(u)->Flush(); };
    ops.wait_submitted = [](void* u, uint64_t t) {
        static_cast<Vulkan::Scheduler*>(u)->WaitSubmitted(t);
    };
    ops.end_rendering = [](void* u) { static_cast<Vulkan::Scheduler*>(u)->EndRendering(); };
    ops.get_command_buffer = [](void* u) -> BineGpuVkCommandBuffer {
        const vk::CommandBuffer cmd = static_cast<Vulkan::Scheduler*>(u)->CommandBuffer();
        return static_cast<BineGpuVkCommandBuffer>(static_cast<VkCommandBuffer>(cmd));
    };
    ops.get_work_semaphore = [](void* u) -> BineGpuVkSemaphore {
        const vk::Semaphore sem =
            static_cast<Vulkan::Scheduler*>(u)->GetWorkSemaphore()->Handle();
        return reinterpret_cast<BineGpuVkSemaphore>(static_cast<VkSemaphore>(sem));
    };
    ops.record_commands = [](void* u, const char* crumb, BineUpscaleRecordCmdFn fn, void* ctx) {
        auto* s = static_cast<Vulkan::Scheduler*>(u);
        if (crumb && crumb[0]) {
            s->RecordCrumb({.name = crumb}, [fn, ctx](vk::CommandBuffer cmd) {
                fn(ctx, static_cast<BineGpuVkCommandBuffer>(static_cast<VkCommandBuffer>(cmd)));
            });
        } else {
            s->Record([fn, ctx](vk::CommandBuffer cmd) {
                fn(ctx, static_cast<BineGpuVkCommandBuffer>(static_cast<VkCommandBuffer>(cmd)));
            });
        }
    };
    ops.defer_operation = [](void* u, int32_t high_prio, BineUpscaleDeferTaskFn fn, void* ctx) {
        auto* s = static_cast<Vulkan::Scheduler*>(u);
        if (high_prio) {
            s->DeferPriorityOperation([fn, ctx] { fn(ctx); });
        } else {
            s->DeferOperation([fn, ctx] { fn(ctx); });
        }
    };
    ops.on_release_external_view = [](void*, BineGpuVkImageView v) {
        Vulkan::Bindless::ReleaseExternalView(vk::ImageView{reinterpret_cast<VkImageView>(v)});
    };
    ops.on_gpu_profile_mark = [](void*, uint64_t zone_id, const char* label) {
        if (auto* profiler = Vulkan::GpuProfiler::Get()) {
            std::string s = label ? label : "upscale";
            profiler->Mark(zone_id, [s] { return s; });
        }
    };
    ops.on_note_timeline = [](void*, BineGpuVkSemaphore sem) {
        Vulkan::SubmitSync::NoteTimeline(vk::Semaphore{reinterpret_cast<VkSemaphore>(sem)});
    };
    ops.on_record_async_submit = [](void* u, BineGpuVkSemaphore w0, uint64_t v0,
                                    BineGpuVkSemaphore w1, uint64_t v1, BineGpuVkSemaphore sig,
                                    uint64_t sig_val) {
        auto* s = static_cast<Vulkan::Scheduler*>(u);
        const auto& inst = s->GetInstance();
        std::array<vk::SemaphoreSubmitInfo, 2> waits{};
        uint32_t wait_count = 0;
        if (w0) {
            waits[wait_count++] = vk::SemaphoreSubmitInfo{
                .semaphore = vk::Semaphore{reinterpret_cast<VkSemaphore>(w0)},
                .value = v0,
                .stageMask = vk::PipelineStageFlagBits2::eAllCommands,
            };
        }
        if (w1) {
            waits[wait_count++] = vk::SemaphoreSubmitInfo{
                .semaphore = vk::Semaphore{reinterpret_cast<VkSemaphore>(w1)},
                .value = v1,
                .stageMask = vk::PipelineStageFlagBits2::eAllCommands,
            };
        }
        const vk::SemaphoreSubmitInfo signal{
            .semaphore = vk::Semaphore{reinterpret_cast<VkSemaphore>(sig)},
            .value = sig_val,
            .stageMask = vk::PipelineStageFlagBits2::eAllCommands,
        };
        Vulkan::SubmitSync::Record(inst.GetDevice(), inst.GetAsyncComputeQueue(),
                                   Vulkan::SubmitKind::FrameGen,
                                   std::span{waits.data(), wait_count},
                                   std::span{&signal, 1});
    };
    ops.lock_submit = [](void*) { Vulkan::Scheduler::submit_mutex.lock(); };
    ops.unlock_submit = [](void*) { Vulkan::Scheduler::submit_mutex.unlock(); };
    return ops;
}

BineUpscaleImageDesc MakeImgDesc(vk::Image img, vk::ImageView view, vk::Format fmt,
                                 vk::ImageAspectFlags aspect, vk::ImageUsageFlags usage,
                                 vk::ImageLayout layout, u32 w, u32 h) noexcept {
    BineUpscaleImageDesc d{};
    d.struct_size = sizeof(d);
    d.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    d.image = reinterpret_cast<BineGpuVkImage>(static_cast<VkImage>(img));
    d.view = reinterpret_cast<BineGpuVkImageView>(static_cast<VkImageView>(view));
    d.format = static_cast<uint32_t>(fmt);
    d.aspect = static_cast<uint32_t>(aspect);
    d.usage = static_cast<uint32_t>(usage);
    d.layout = static_cast<int32_t>(layout);
    d.width = w;
    d.height = h;
    return d;
}

void KeepStableString(const char* src, const char*& slot) {
    if (!src || !src[0]) {
        slot = nullptr;
        return;
    }
    static std::mutex m;
    static std::unordered_set<std::string> interned;
    std::scoped_lock lk{m};
    slot = interned.emplace(src).first->c_str();
}

// Preserve registry visibility of all migrated BB_* upscale/capture switches for `env_vars.py`.
[[maybe_unused]] void ProbeMigratedEnvRegistry() {
    (void)bb_env("BB_DLSS");
    (void)bb_env("BB_DLSSG_CAMERA_MOTION");
    (void)bb_env("BB_DLSSG_DEPTH_INVERTED");
    (void)bb_env("BB_DLSSG_HUDLESS");
    (void)bb_env("BB_DLSSG_MATRICES");
    (void)bb_env("BB_DLSSG_MVEC_SCALE");
    (void)bb_env("BB_DLSSG_PREFILL");
    (void)bb_env("BB_DLSSG_SUBRECTS");
    (void)bb_env("BB_DUMP_DIR");
    (void)bb_env("BB_DUMP_EVERY");
    (void)bb_env("BB_DUMP_FRAMES");
    (void)bb_env("BB_DUMP_ONLY");
    (void)bb_env("BB_DUMP_TRIGGER");
    (void)bb_env("BB_FFX_DIR");
    (void)bb_env("BB_FFX_FG_DEBUG");
    (void)bb_env("BB_FFX_FG_ML");
    (void)bb_env("BB_FFX_FG_VERSION");
    (void)bb_env("BB_FFX_OWN_SHADERS");
    (void)bb_env("BB_FFX_VERSION");
    (void)bb_env("BB_FG_ASYNC");
    (void)bb_env("BB_FG_DUMP_TRIGGER");
    (void)bb_env("BB_FG_LUT");
    (void)bb_env("BB_FG_OPTICAL_FLOW");
    (void)bb_env("BB_FG_PROFILE");
    (void)bb_env("BB_FI_CHECK");
    (void)bb_env("BB_FINAL_DUMP_TRIGGER");
    (void)bb_env("BB_FSR3_FP32");
    (void)bb_env("BB_FSR3_WAVE32");
    (void)bb_env("BB_FSR411_DIR");
    (void)bb_env("BB_FSR411_POSTPASS");
    (void)bb_env("BB_FSR411_SCRATCH");
    (void)bb_env("BB_FSR411_SKIP_EMPTY_BORDER");
    (void)bb_env("BB_FSR411_VARIANT");
    (void)bb_env("BB_FSR4_DIR");
    (void)bb_env("BB_FSR4_LEAN");
    (void)bb_env("BB_FSR4_LINEAR");
    (void)bb_env("BB_MOTION_TRACE");
    (void)bb_env("BB_MOTION_VERTICES_MI");
    (void)bb_env("BB_NGX_LOG");
    (void)bb_env("BB_OBJECT_MOTION");
    (void)bb_env("BB_OF_FAST");
    (void)bb_env("BB_SCENE_STENCIL_BITS");
    (void)bb_env("BB_SCENE_STENCIL_ZERO");
    (void)bb_env("BB_TAA_RESIZE_FIX");
    (void)bb_env("BB_V2_INSTANCE_MOTION");
    (void)bb_env("BB_V2_SMART_MIP_BIAS");
    (void)bb_env("BB_V2_UNIVERSAL_CAMERA");
    (void)bb_env("BB_V2_UPSCALE_HINTS");
    (void)bb_env("BB_VBAO_BLUR");
    (void)bb_env("BB_VBAO_BLUR_DEPTH");
    (void)bb_env("BB_VBAO_BLUR_NORMAL");
    (void)bb_env("BB_VBAO_NORMALS");
    (void)bb_env("BB_VBAO_POWER");
    (void)bb_env("BB_VBAO_RADIUS");
    (void)bb_env("BB_VBAO_THICKNESS");
    (void)bb_env("BB_DEBUG_MOTION");
    (void)bb_env("BB_FRAME_STATS");
}

} // namespace

// --- FfxShaders & FgProfile ---------------------------------------------------------------------

namespace FfxShaders {
void Install() {
    Api()->ffx_shaders_install();
}
} // namespace FfxShaders

namespace FgProfile {
bool Enabled() {
    return Api()->fg_profile_enabled() != 0;
}
void Begin(const Vulkan::Instance& instance, vk::CommandBuffer cmd) {
    Api()->fg_profile_begin(instance.RawAbiHandle(),
                            static_cast<BineGpuVkCommandBuffer>(static_cast<VkCommandBuffer>(cmd)));
}
void End(vk::CommandBuffer cmd) {
    Api()->fg_profile_end(static_cast<BineGpuVkCommandBuffer>(static_cast<VkCommandBuffer>(cmd)));
}
} // namespace FgProfile

// --- UpscalerHints ------------------------------------------------------------------------------

namespace UpscalerHints {

namespace {
BineUpscaleStageHints PackHints(const GcnV2::Plan::UpscaleHints& h) noexcept {
    BineUpscaleStageHints out{};
    out.struct_size = sizeof(out);
    out.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    out.vs_role = static_cast<uint8_t>(h.vs_role);
    out.ps_class = static_cast<uint8_t>(h.ps_class);
    out.screen_sampling = h.screen_sampling ? 1u : 0u;
    out.mrt_color_mask = 0u;
    out.mrt_normal_mask = 0u;
    out.mrt_depth_vel_mask = 0u;
    out.surface_uv_mask[0] = h.surface_uv_mask[0];
    out.surface_uv_mask[1] = h.surface_uv_mask[1];
    out.sampler_surface_mask[0] = h.sampler_surface_mask[0];
    out.sampler_surface_mask[1] = h.sampler_surface_mask[1];
    return out;
}
} // namespace

bool Enabled() {
    return Api()->hints_enabled() != 0;
}
bool SmartMipBias() {
    return Api()->hints_smart_mip_bias() != 0;
}
SceneDraw ClassifySceneDraw(const GcnV2::Plan::UpscaleHints* vs,
                            const GcnV2::Plan::UpscaleHints* fs, const DrawState& state) {
    BineUpscaleStageHints vs_p{}, fs_p{};
    if (vs) vs_p = PackHints(*vs);
    if (fs) fs_p = PackHints(*fs);
    BineUpscaleDrawStateDesc st{sizeof(st), BINE_GPU_UPSCALE_ABI_VERSION, state.blend ? 1 : 0,
                                state.depth_write ? 1 : 0, state.small_draw ? 1 : 0, 0u};
    return static_cast<SceneDraw>(
        Api()->hints_classify_scene_draw(vs ? &vs_p : nullptr, fs ? &fs_p : nullptr, &st));
}
void NoteDraw(const GcnV2::Plan::UpscaleHints* vs, const GcnV2::Plan::UpscaleHints* fs) {
    BineUpscaleStageHints vs_p{}, fs_p{};
    if (vs) vs_p = PackHints(*vs);
    if (fs) fs_p = PackHints(*fs);
    Api()->hints_note_draw(vs ? &vs_p : nullptr, fs ? &fs_p : nullptr);
}
void NoteSampler(bool biased) {
    Api()->hints_note_sampler(biased ? 1 : 0);
}
} // namespace UpscalerHints

// --- Fsr411 -------------------------------------------------------------------------------------

namespace Fsr411 {

unsigned AvailableModels(const std::string& dir, const Features& features) {
    BineFsr411Config cfg{sizeof(cfg),
                         BINE_GPU_UPSCALE_ABI_VERSION,
                         features.fp8_matrices ? 1 : 0,
                         features.fp16_matrices ? 1 : 0,
                         features.integrated ? 1 : 0,
                         0u,
                         dir.c_str(),
                         features.model.c_str()};
    return Api()->fsr411_available_models(&cfg);
}

struct Upscaler::Impl {
    BineFsr411Handle handle = nullptr;
    mutable std::string err_cache;
};

Upscaler::Upscaler(VkPhysicalDevice physical, VkDevice device, std::string dir, Features features)
    : impl{std::make_unique<Impl>()} {
    BineFsr411Config cfg{sizeof(cfg),
                         BINE_GPU_UPSCALE_ABI_VERSION,
                         features.fp8_matrices ? 1 : 0,
                         features.fp16_matrices ? 1 : 0,
                         features.integrated ? 1 : 0,
                         0u,
                         dir.c_str(),
                         features.model.c_str()};
    impl->handle = Api()->fsr411_create(static_cast<BineGpuVkPhysicalDevice>(physical),
                                        static_cast<BineGpuVkDevice>(device), &cfg);
}

Upscaler::~Upscaler() {
    if (impl && impl->handle) {
        Api()->fsr411_destroy(impl->handle);
    }
}

bool Upscaler::Record(const Frame& frame) {
    if (!impl->handle) return false;
    BineFsr411FrameDesc d{};
    d.struct_size = sizeof(d);
    d.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    d.cmdbuf = static_cast<BineGpuVkCommandBuffer>(frame.cmdbuf);
    auto fill_im = [](const Image& im) {
        BineUpscaleImageDesc out{};
        out.struct_size = sizeof(out);
        out.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
        out.image = reinterpret_cast<BineGpuVkImage>(im.image);
        out.view = reinterpret_cast<BineGpuVkImageView>(im.view);
        out.width = im.width;
        out.height = im.height;
        return out;
    };
    d.color = fill_im(frame.color);
    d.depth = fill_im(frame.depth);
    d.motion = fill_im(frame.motion);
    d.output = fill_im(frame.output);
    d.render_width = frame.render_width;
    d.render_height = frame.render_height;
    d.jitter[0] = frame.jitter[0];
    d.jitter[1] = frame.jitter[1];
    d.motion_scale[0] = frame.motion_scale[0];
    d.motion_scale[1] = frame.motion_scale[1];
    d.pre_exposure = frame.pre_exposure;
    d.sharpness = frame.sharpness;
    d.flags = (frame.ultra_performance ? BINE_FSR4_FRAME_ULTRA_PERFORMANCE : 0u) |
              (frame.sharpen ? BINE_FSR4_FRAME_SHARPEN : 0u) |
              (frame.skip_rcas ? BINE_FSR4_FRAME_SKIP_RCAS : 0u) |
              (frame.lean ? BINE_FSR4_FRAME_LEAN : 0u) |
              (frame.reset ? BINE_FSR4_FRAME_RESET : 0u) |
              (frame.auto_exposure ? BINE_FSR4_FRAME_AUTO_EXPOSURE : 0u);
    d.ring_slot = frame.ring_slot;
    return Api()->fsr411_record(impl->handle, &d) != 0;
}

const std::string& Upscaler::Error() const noexcept {
    const char* s = impl->handle ? Api()->fsr411_get_error(impl->handle) : "null handle";
    impl->err_cache = s ? s : "";
    return impl->err_cache;
}

bool Upscaler::Build(bool ultra_performance, uint32_t output_width, uint32_t output_height) {
    return impl->handle &&
           Api()->fsr411_build(impl->handle, ultra_performance ? 1 : 0, output_width,
                               output_height) != 0;
}

bool Upscaler::Matches(bool ultra_performance, uint32_t output_width,
                       uint32_t output_height) const {
    return impl->handle &&
           Api()->fsr411_matches(impl->handle, ultra_performance ? 1 : 0, output_width,
                                 output_height) != 0;
}

std::string Upscaler::Describe() const {
    const char* s = impl->handle ? Api()->fsr411_describe(impl->handle) : "";
    return s ? s : "";
}

const char* Upscaler::ModelName() const {
    return impl->handle ? Api()->fsr411_model_name(impl->handle) : "";
}

VkImageView Upscaler::MlsrOutputView() const noexcept {
    return impl->handle
               ? reinterpret_cast<VkImageView>(Api()->fsr411_mlsr_output_view(impl->handle))
               : VK_NULL_HANDLE;
}

} // namespace Fsr411

// --- Vulkan::V2Camera, Dlss, Fsr4Upscaler, FsrAmd, FgAmd, Smaa, Vbao ----------------------------

namespace Vulkan::V2Camera {

Mode GetMode() noexcept {
    return static_cast<Mode>(Api()->v2_camera_get_mode());
}

u32 CameraBytes(GcnV2::Plan::CameraLayout layout) noexcept {
    return Api()->v2_camera_bytes(static_cast<uint8_t>(layout));
}

bool FromViewAndProjection(const float* view, const float* projection, Camera& out) noexcept {
    BineCameraPoseDesc d{};
    d.struct_size = sizeof(d);
    d.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    const bool ok = Api()->v2_camera_from_view_and_proj(view, projection, &d) != 0;
    std::memcpy(out.view.data(), d.view, sizeof(out.view));
    std::memcpy(out.inv_view.data(), d.inv_view, sizeof(out.inv_view));
    std::memcpy(out.proj.data(), d.proj, sizeof(out.proj));
    out.valid = d.valid != 0;
    out.translation_known = d.translation_known != 0;
    return ok;
}

bool FromViewProjection(const float* view_projection, Camera& out) noexcept {
    BineCameraPoseDesc d{};
    d.struct_size = sizeof(d);
    d.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    const bool ok = Api()->v2_camera_from_view_proj(view_projection, &d) != 0;
    std::memcpy(out.view.data(), d.view, sizeof(out.view));
    std::memcpy(out.inv_view.data(), d.inv_view, sizeof(out.inv_view));
    std::memcpy(out.proj.data(), d.proj, sizeof(out.proj));
    out.valid = d.valid != 0;
    out.translation_known = d.translation_known != 0;
    return ok;
}

float MaxReprojectionError(const Camera& a_current, const Camera& a_previous,
                           const Camera& b_current, const Camera& b_previous, float width,
                           float height) noexcept {
    auto pack = [](const Camera& c) {
        BineCameraPoseDesc d{};
        d.struct_size = sizeof(d);
        d.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
        std::memcpy(d.view, c.view.data(), sizeof(c.view));
        std::memcpy(d.inv_view, c.inv_view.data(), sizeof(c.inv_view));
        std::memcpy(d.proj, c.proj.data(), sizeof(c.proj));
        d.valid = c.valid ? 1 : 0;
        d.translation_known = c.translation_known ? 1 : 0;
        return d;
    };
    const auto ac = pack(a_current), ap = pack(a_previous), bc = pack(b_current),
               bp = pack(b_previous);
    return Api()->v2_camera_max_reprojection_error(&ac, &ap, &bc, &bp, width, height);
}

void SetWorldCamera(const float position[3], const float forward[3]) noexcept {
    Api()->v2_camera_set_world(position, forward);
}
void ClearWorldCamera() noexcept {
    Api()->v2_camera_clear_world();
}
bool WorldCamera(float position[3], float forward[3]) noexcept {
    return Api()->v2_camera_get_world(position, forward) != 0;
}

} // namespace Vulkan::V2Camera

namespace Vulkan {

struct Dlss::Impl {};
Dlss::Dlss() : impl{std::make_unique<Impl>()} {}
Dlss::~Dlss() = default;

Dlss* Dlss::Get() {
    if (!Api()->dlss_is_loaded()) return nullptr;
    static Dlss singleton;
    return &singleton;
}
int Dlss::QualityForScale(float scale) {
    return Api()->dlss_quality_for_scale(scale);
}
int Dlss::FrameGenMaxCount() const {
    return Api()->dlss_frame_gen_max_count();
}
std::string Dlss::Problem() const {
    const char* s = Api()->dlss_get_problem();
    return s ? s : "";
}
std::string Dlss::FrameGenProblem() const {
    const char* s = Api()->dlss_get_frame_gen_problem();
    return s ? s : "";
}
bool Dlss::Available() const {
    return Api()->dlss_is_available() != 0;
}
void Dlss::AppendInstanceExtensions(std::vector<const char*>& enabled) {
    const uint32_t n = Api()->dlss_query_instance_extensions(nullptr, 0);
    if (n == 0) return;
    std::vector<const char*> names(n);
    Api()->dlss_query_instance_extensions(names.data(), n);
    for (const char* ext : names) {
        if (std::none_of(enabled.begin(), enabled.end(),
                         [ext](const char* e) { return std::strcmp(e, ext) == 0; })) {
            enabled.push_back(ext);
        }
    }
}
void Dlss::AppendDeviceExtensions(vk::Instance instance, vk::PhysicalDevice physical,
                                  std::vector<const char*>& enabled) {
    const auto raw_i = static_cast<BineGpuVkInstance>(static_cast<VkInstance>(instance));
    const auto raw_p =
        static_cast<BineGpuVkPhysicalDevice>(static_cast<VkPhysicalDevice>(physical));
    const uint32_t n = Api()->dlss_query_device_extensions(raw_i, raw_p, nullptr, 0);
    if (n == 0) return;
    std::vector<const char*> names(n);
    Api()->dlss_query_device_extensions(raw_i, raw_p, names.data(), n);
    for (const char* ext : names) {
        if (std::none_of(enabled.begin(), enabled.end(),
                         [ext](const char* e) { return std::strcmp(e, ext) == 0; })) {
            enabled.push_back(ext);
        }
    }
}
void Dlss::Initialize(vk::Instance instance, vk::PhysicalDevice physical, vk::Device device) {
    Api()->dlss_initialize(
        static_cast<BineGpuVkInstance>(static_cast<VkInstance>(instance)),
        static_cast<BineGpuVkPhysicalDevice>(static_cast<VkPhysicalDevice>(physical)),
        static_cast<BineGpuVkDevice>(static_cast<VkDevice>(device)),
        reinterpret_cast<BineGpuPFN_vkGetInstanceProcAddr>(
            VULKAN_HPP_DEFAULT_DISPATCHER.vkGetInstanceProcAddr),
        reinterpret_cast<BineGpuPFN_vkGetDeviceProcAddr>(
            VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr));
}
void Dlss::Disable(std::string_view reason) {
    std::string r(reason);
    Api()->dlss_disable(r.c_str());
}
void Dlss::Shutdown() {
    Api()->dlss_shutdown();
}
bool Dlss::HasFeature(const FeatureDesc& d) const {
    BineDlssFeatureDesc a{sizeof(a),      BINE_GPU_UPSCALE_ABI_VERSION,
                          d.input_width,  d.input_height,
                          d.output_width, d.output_height,
                          d.quality,      d.hdr ? 1 : 0};
    return Api()->dlss_has_feature(&a) != 0;
}
bool Dlss::CreateFeature(vk::CommandBuffer cmd, const FeatureDesc& d) {
    BineDlssFeatureDesc a{sizeof(a),      BINE_GPU_UPSCALE_ABI_VERSION,
                          d.input_width,  d.input_height,
                          d.output_width, d.output_height,
                          d.quality,      d.hdr ? 1 : 0};
    return Api()->dlss_create_feature(
               static_cast<BineGpuVkCommandBuffer>(static_cast<VkCommandBuffer>(cmd)), &a) != 0;
}
bool Dlss::Evaluate(vk::CommandBuffer cmd, const Frame& f) {
    auto r = [](const Resource& x) {
        return MakeImgDesc(x.image, x.view, x.format, x.aspect, {}, vk::ImageLayout::eGeneral,
                           x.width, x.height);
    };
    BineDlssEvalDesc e{sizeof(e), BINE_GPU_UPSCALE_ABI_VERSION,
                       r(f.color), r(f.depth), r(f.motion), r(f.output),
                       f.jitter_x, f.jitter_y, f.frame_ms, f.sharpness,
                       f.reset ? 1 : 0, 0u};
    return Api()->dlss_evaluate(
               static_cast<BineGpuVkCommandBuffer>(static_cast<VkCommandBuffer>(cmd)), &e) != 0;
}
void Dlss::ReleaseFeature() {
    Api()->dlss_release_feature();
}
bool Dlss::HasFrameGen(const FrameGenDesc& d) const {
    BineDlssFrameGenDesc a{sizeof(a),  BINE_GPU_UPSCALE_ABI_VERSION,       d.width,
                           d.height,   static_cast<uint32_t>(d.format),    d.render_width,
                           d.render_height, 0u};
    return Api()->dlss_has_frame_gen(&a) != 0;
}
bool Dlss::CreateFrameGen(vk::CommandBuffer cmd, const FrameGenDesc& d) {
    BineDlssFrameGenDesc a{sizeof(a),  BINE_GPU_UPSCALE_ABI_VERSION,       d.width,
                           d.height,   static_cast<uint32_t>(d.format),    d.render_width,
                           d.render_height, 0u};
    return Api()->dlss_create_frame_gen(
               static_cast<BineGpuVkCommandBuffer>(static_cast<VkCommandBuffer>(cmd)), &a) != 0;
}
bool Dlss::EvaluateFrameGen(vk::CommandBuffer cmd, const FrameGenFrame& f) {
    auto r = [](const Resource& x) {
        return MakeImgDesc(x.image, x.view, x.format, x.aspect, {}, vk::ImageLayout::eGeneral,
                           x.width, x.height);
    };
    BineDlssFrameGenEvalDesc e{};
    e.struct_size = sizeof(e);
    e.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    e.backbuffer = r(f.backbuffer);
    e.depth = r(f.depth);
    e.motion = r(f.motion);
    e.output = r(f.output);
    e.hudless = r(f.hudless);
    e.jitter_x = f.jitter_x;
    e.jitter_y = f.jitter_y;
    e.camera_near = f.camera_near;
    e.camera_far = f.camera_far;
    e.camera_fov = f.camera_fov;
    std::memcpy(e.camera_position, f.camera_position.data(), sizeof(e.camera_position));
    std::memcpy(e.camera_up, f.camera_up.data(), sizeof(e.camera_up));
    std::memcpy(e.camera_right, f.camera_right.data(), sizeof(e.camera_right));
    std::memcpy(e.camera_forward, f.camera_forward.data(), sizeof(e.camera_forward));
    e.depth_inverted = f.depth_inverted ? 1 : 0;
    e.has_matrices = f.has_matrices ? 1 : 0;
    e.reset = f.reset ? 1 : 0;
    e.count = f.count;
    e.index = f.index;
    std::memcpy(e.view_to_clip, f.view_to_clip.data(), sizeof(e.view_to_clip));
    std::memcpy(e.clip_to_prev_clip, f.clip_to_prev_clip.data(), sizeof(e.clip_to_prev_clip));
    std::memcpy(e.prev_clip_to_clip, f.prev_clip_to_clip.data(), sizeof(e.prev_clip_to_clip));
    return Api()->dlss_evaluate_frame_gen(
               static_cast<BineGpuVkCommandBuffer>(static_cast<VkCommandBuffer>(cmd)), &e) != 0;
}
void Dlss::ReleaseFrameGen() {
    Api()->dlss_release_frame_gen();
}

// --- Fsr4Upscaler / FsrAmd / FgAmd --------------------------------------------------------------

struct Fsr4Upscaler::Impl {
    BineFsr4Handle handle = nullptr;
};

Fsr4Upscaler::Fsr4Upscaler(const Instance& instance, Scheduler& scheduler)
    : impl{std::make_unique<Impl>()} {
    const auto ops = MakeSyncOps(&scheduler);
    const char* env_dir = bb_env("BB_FSR411_DIR");
    impl->handle = Api()->fsr4_create(instance.RawAbiHandle(), &ops, env_dir);
    if (impl->handle) {
        BineFsr4StatusOut st{sizeof(st), BINE_GPU_UPSCALE_ABI_VERSION, 0, 0, 0, 0, nullptr, nullptr,
                             nullptr};
        if (Api()->fsr4_get_status(impl->handle, &st)) {
            BbSettings::Get().fsr4_models_available = st.fsr4_models_available;
            BbSettings::Get().fsr_amd_models = st.fsr_amd_models;
            if (st.fsr_amd_provider) {
                const char* kept = nullptr;
                KeepStableString(st.fsr_amd_provider, kept);
                BbSettings::Get().fsr_amd_provider = kept;
            }
        }
    }
}
Fsr4Upscaler::~Fsr4Upscaler() {
    if (impl && impl->handle) Api()->fsr4_destroy(impl->handle);
}
bool Fsr4Upscaler::Prepare(int preset, u32 output_width, u32 output_height) {
    if (!impl->handle) return false;
    static const long cycle_period = [] {
        const char* env = bb_env("BB_FSR4_MODEL_CYCLE");
        return env ? std::strtol(env, nullptr, 10) : 0L;
    }();
    if (cycle_period > 0) {
        static auto last = std::chrono::steady_clock::now();
        const auto now = std::chrono::steady_clock::now();
        if (now - last >= std::chrono::seconds(cycle_period)) {
            last = now;
            auto& settings = BbSettings::Get();
            const unsigned available = settings.fsr4_models_available.load(std::memory_order_relaxed);
            const int current = settings.fsr4_model.load(std::memory_order_relaxed);
            for (int step = 1; step < BbSettings::Fsr4ModelCount; ++step) {
                const int next = 1 + (current - 1 + step + BbSettings::Fsr4ModelCount - 1) %
                                         (BbSettings::Fsr4ModelCount - 1);
                if (available & (1u << next)) {
                    settings.fsr4_model.store(next, std::memory_order_relaxed);
                    std::printf("Upscaler: FSR 4 model cycled to %s (BB_FSR4_MODEL_CYCLE)\n",
                                BbSettings::Fsr4ModelName(next));
                    break;
                }
            }
        }
    }
    const auto& s = BbSettings::Get();
    return Api()->fsr4_prepare(impl->handle, s.upscaler.load(), s.fsr4_model.load(),
                               s.fsr4_auto_exposure ? 1 : 0, preset, output_width,
                               output_height) != 0;
}
bool Fsr4Upscaler::Record(const Frame& f) {
    if (!impl->handle) return false;
    auto im = [](const Image& x) {
        return MakeImgDesc(x.image, x.view, x.format, {}, {}, vk::ImageLayout::eGeneral, x.width,
                           x.height);
    };
    const auto& s = BbSettings::Get();
    BineFsr4FrameDesc d{};
    d.struct_size = sizeof(d);
    d.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    d.cmdbuf = static_cast<BineGpuVkCommandBuffer>(static_cast<VkCommandBuffer>(f.cmdbuf));
    d.color = im(f.color);
    d.depth = im(f.depth);
    d.motion = im(f.motion);
    d.output = im(f.output);
    d.render_width = f.render_width;
    d.render_height = f.render_height;
    d.preset = f.preset;
    d.provider_kind = s.upscaler.load();
    d.fsr4_model = s.fsr4_model.load();
    d.flags = (f.sharpen ? BINE_FSR4_FRAME_SHARPEN : 0u) |
              (f.skip_rcas ? BINE_FSR4_FRAME_SKIP_RCAS : 0u) |
              (f.lean ? BINE_FSR4_FRAME_LEAN : 0u) | (f.reset ? BINE_FSR4_FRAME_RESET : 0u) |
              (f.auto_exposure ? BINE_FSR4_FRAME_AUTO_EXPOSURE : 0u);
    d.jitter[0] = f.jitter[0];
    d.jitter[1] = f.jitter[1];
    d.frame_ms = f.frame_ms;
    d.near_plane = f.near_plane;
    d.far_plane = f.far_plane;
    d.vertical_fov = f.vertical_fov;
    d.sharpness = f.sharpness;
    const bool ok = Api()->fsr4_record(impl->handle, &d) != 0;
    BineFsr4StatusOut st{sizeof(st), BINE_GPU_UPSCALE_ABI_VERSION, 0, 0, 0, 0, nullptr, nullptr,
                         nullptr};
    if (Api()->fsr4_get_status(impl->handle, &st) && st.fsr4_model_active) {
        const char* kept = nullptr;
        KeepStableString(st.fsr4_model_active, kept);
        BbSettings::Get().fsr4_model_active = kept;
    }
    return ok;
}
void Fsr4Upscaler::Reset() {
    if (impl->handle) Api()->fsr4_reset(impl->handle);
}
const char* Fsr4Upscaler::Problem() const noexcept {
    return impl->handle ? Api()->fsr4_get_problem(impl->handle) : nullptr;
}
bool Fsr4Upscaler::Fatal() const noexcept {
    return impl->handle && Api()->fsr4_is_fatal(impl->handle) != 0;
}
bool Fsr4Upscaler::AmdAvailable() const noexcept {
    return impl->handle && Api()->fsr4_is_amd_available(impl->handle) != 0;
}
vk::ImageView Fsr4Upscaler::MlsrOutputView() const noexcept {
    return impl->handle ? vk::ImageView{reinterpret_cast<VkImageView>(
                              Api()->fsr4_mlsr_output_view(impl->handle))}
                        : vk::ImageView{};
}

struct FsrAmd::Impl {
    BineFsrAmdHandle handle = nullptr;
};
FsrAmd::FsrAmd(const Instance& instance, Scheduler& scheduler) : impl{std::make_unique<Impl>()} {
    const auto ops = MakeSyncOps(&scheduler);
    impl->handle = Api()->fsr_amd_create(instance.RawAbiHandle(), &ops);
}
FsrAmd::~FsrAmd() {
    if (impl && impl->handle) Api()->fsr_amd_destroy(impl->handle);
}
bool FsrAmd::Available() const noexcept {
    return impl->handle && Api()->fsr_amd_available(impl->handle) != 0;
}
bool FsrAmd::Prepare(u32 ow, u32 oh, bool auto_exp) {
    return impl->handle && Api()->fsr_amd_prepare(impl->handle, ow, oh, auto_exp ? 1 : 0) != 0;
}
bool FsrAmd::Record(const Fsr4Upscaler::Frame& f, std::string& problem, bool& fatal) {
    if (!impl->handle) return false;
    auto im = [](const Fsr4Upscaler::Image& x) {
        return MakeImgDesc(x.image, x.view, x.format, {}, {}, vk::ImageLayout::eGeneral, x.width,
                           x.height);
    };
    BineFsr4FrameDesc d{};
    d.struct_size = sizeof(d);
    d.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    d.cmdbuf = static_cast<BineGpuVkCommandBuffer>(static_cast<VkCommandBuffer>(f.cmdbuf));
    d.color = im(f.color);
    d.depth = im(f.depth);
    d.motion = im(f.motion);
    d.output = im(f.output);
    d.render_width = f.render_width;
    d.render_height = f.render_height;
    d.preset = f.preset;
    d.provider_kind = BINE_UPSCALER_KIND_FSR_AMD;
    d.flags = (f.sharpen ? BINE_FSR4_FRAME_SHARPEN : 0u) | (f.reset ? BINE_FSR4_FRAME_RESET : 0u) |
              (f.auto_exposure ? BINE_FSR4_FRAME_AUTO_EXPOSURE : 0u);
    d.jitter[0] = f.jitter[0];
    d.jitter[1] = f.jitter[1];
    d.frame_ms = f.frame_ms;
    d.near_plane = f.near_plane;
    d.far_plane = f.far_plane;
    d.vertical_fov = f.vertical_fov;
    d.sharpness = f.sharpness;
    char err[256]{};
    int32_t fat = 0;
    const bool ok = Api()->fsr_amd_record(impl->handle, &d, err, sizeof(err), &fat) != 0;
    problem = err;
    fatal = fat != 0;
    return ok;
}
void FsrAmd::Reset() {
    if (impl->handle) Api()->fsr_amd_reset(impl->handle);
}

struct FgAmd::Impl {
    BineFgAmdHandle handle = nullptr;
};
FgAmd::FgAmd(const Instance& instance, Scheduler& scheduler) : impl{std::make_unique<Impl>()} {
    const auto ops = MakeSyncOps(&scheduler);
    impl->handle = Api()->fg_amd_create(instance.RawAbiHandle(), &ops);
}
FgAmd::~FgAmd() {
    if (impl && impl->handle) Api()->fg_amd_destroy(impl->handle);
}
bool FgAmd::Available() const noexcept {
    return impl->handle && Api()->fg_amd_available(impl->handle) != 0;
}
bool FgAmd::Ready() const noexcept {
    return impl->handle && Api()->fg_amd_ready(impl->handle) != 0;
}
bool FgAmd::Ensure(u32 rw, u32 rh, u32 w, u32 h, vk::Format fmt, bool& created,
                   std::string& problem) {
    if (!impl->handle) return false;
    int32_t cr = 0;
    char err[256]{};
    const bool ok = Api()->fg_amd_ensure(impl->handle, rw, rh, w, h, static_cast<uint32_t>(fmt),
                                         &cr, err, sizeof(err)) != 0;
    created = cr != 0;
    problem = err;
    return ok;
}
void FgAmd::Destroy() {
    if (impl->handle) Api()->fg_amd_release(impl->handle);
}
bool FgAmd::Record(const Frame& f, std::string& problem) {
    if (!impl->handle) return false;
    auto im = [](const Fsr4Upscaler::Image& x) {
        return MakeImgDesc(x.image, x.view, x.format, {}, {}, vk::ImageLayout::eGeneral, x.width,
                           x.height);
    };
    BineFgAmdFrameDesc d{};
    d.struct_size = sizeof(d);
    d.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    d.cmdbuf = static_cast<BineGpuVkCommandBuffer>(static_cast<VkCommandBuffer>(f.cmdbuf));
    d.color = im(f.color);
    d.hudless = im(f.hudless);
    d.depth = im(f.depth);
    d.motion = im(f.motion);
    d.output = im(f.output);
    d.jitter[0] = f.jitter[0];
    d.jitter[1] = f.jitter[1];
    d.frame_ms = f.frame_ms;
    d.near_plane = f.near_plane;
    d.far_plane = f.far_plane;
    d.vertical_fov = f.vertical_fov;
    std::memcpy(d.camera_position, f.camera_position, sizeof(d.camera_position));
    std::memcpy(d.camera_up, f.camera_up, sizeof(d.camera_up));
    std::memcpy(d.camera_right, f.camera_right, sizeof(d.camera_right));
    std::memcpy(d.camera_forward, f.camera_forward, sizeof(d.camera_forward));
    d.reset = f.reset ? 1 : 0;
    d.frame_id = f.frame_id;
    char err[256]{};
    const bool ok = Api()->fg_amd_record(impl->handle, &d, err, sizeof(err)) != 0;
    problem = err;
    return ok;
}

// --- Smaa & Vbao --------------------------------------------------------------------------------

Smaa::Smaa(const Instance& instance_, Scheduler& scheduler_)
    : instance{instance_}, scheduler{scheduler_} {
    const auto ops = MakeSyncOps(&scheduler);
    backend_ = Api()->smaa_create(instance.RawAbiHandle(), &ops);
}
Smaa::~Smaa() {
    if (backend_) Api()->smaa_destroy(backend_);
}
bool Smaa::Record(vk::ImageView color_view, vk::ImageLayout color_layout, u32 width, u32 height) {
    return backend_ &&
           Api()->smaa_record(
               backend_, reinterpret_cast<BineGpuVkImageView>(static_cast<VkImageView>(color_view)),
               static_cast<int32_t>(color_layout), width, height) != 0;
}
vk::Image Smaa::Output() const {
    return backend_ ? vk::Image{reinterpret_cast<VkImage>(Api()->smaa_get_output(backend_))}
                    : vk::Image{};
}

Vbao::Vbao(const Instance& instance_, Scheduler& scheduler_,
           VideoCore::TextureCache& texture_cache_, Runtime& runtime_, const CameraMotion& camera_)
    : instance{instance_},
      scheduler{scheduler_},
      texture_cache{texture_cache_},
      runtime{runtime_},
      camera{camera_} {
    const auto ops = MakeSyncOps(&scheduler);
    backend_ = Api()->vbao_create(instance.RawAbiHandle(), &ops);
}
Vbao::~Vbao() {
    if (backend_) Api()->vbao_destroy(backend_);
}
bool Vbao::Enabled() const {
    const auto proj = camera.SceneProjection();
    return backend_ && BbSettings::Get().vbao.load(std::memory_order_relaxed) &&
           camera.Depth() && proj[0] != 0.0f && proj[1] != 0.0f && proj[3] != 0.0f;
}
void Vbao::OnAoPass(VideoCore::ImageId target_id, VideoCore::ImageId normals_id, bool temporal) {
    if (!Enabled() || !target_id) return;
    const auto depth_id = camera.Depth();
    const auto proj = camera.SceneProjection();
    if (!depth_id || proj[0] == 0.0f || proj[1] == 0.0f) return;
    auto* ao_ptr = texture_cache.TryGetImage(target_id, 0);
    auto* depth_ptr = texture_cache.TryGetImage(depth_id, 0);
    if (!ao_ptr || !depth_ptr || !ao_ptr->backing || !depth_ptr->backing ||
        !ao_ptr->GetImage() || !depth_ptr->GetImage()) {
        return;
    }
    auto& ao = *ao_ptr;
    auto& depth = *depth_ptr;
    if (ao.info.props.is_depth || ao.info.type != Gcn::ImageType::Color2D ||
        ao.info.num_samples != 1 || !depth.info.props.is_depth ||
        depth.info.type != Gcn::ImageType::Color2D || depth.info.num_samples != 1) {
        return;
    }
    texture_cache.MarkFound(target_id);
    texture_cache.MarkFound(depth_id);
    if (!(ao.usage_flags & vk::ImageUsageFlagBits::eStorage)) {
        runtime.EnsureBackingUsage(&ao, vk::ImageUsageFlagBits::eStorage);
        if (!(ao.usage_flags & vk::ImageUsageFlagBits::eStorage) || !ao.backing || !ao.GetImage()) {
            return;
        }
    }
    scheduler.EndRendering();
    runtime.Transit(&depth, vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eComputeShader,
                    vk::AccessFlagBits2::eShaderRead);
    runtime.Transit(&ao, vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eComputeShader,
                    vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite);
    VideoCore::Image* norm_img = normals_id ? texture_cache.TryGetImage(normals_id, 0) : nullptr;
    if (norm_img) {
        const bool norm_ok =
            norm_img->backing != nullptr && norm_img->GetImage() != vk::Image{} &&
            !norm_img->info.props.is_depth && !norm_img->info.props.is_block &&
            norm_img->info.type == Gcn::ImageType::Color2D && norm_img->info.num_samples == 1 &&
            norm_img->info.resources.layers == 1;
        if (!norm_ok) {
            norm_img = nullptr;
        } else {
            texture_cache.MarkFound(normals_id);
            runtime.Transit(norm_img, vk::ImageLayout::eGeneral,
                            vk::PipelineStageFlagBits2::eComputeShader,
                            vk::AccessFlagBits2::eShaderRead);
        }
    }
    runtime.FlushBarriers();

    BineVbaoAoPassDesc d{};
    d.struct_size = sizeof(d);
    d.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    d.depth = MakeImgDesc(depth.GetImage(), {}, depth.info.pixel_format,
                          vk::ImageAspectFlagBits::eDepth, depth.usage_flags,
                          vk::ImageLayout::eGeneral, depth.info.size.width, depth.info.size.height);
    d.ao_target =
        MakeImgDesc(ao.GetImage(), {}, ao.info.pixel_format, vk::ImageAspectFlagBits::eColor,
                    ao.usage_flags, vk::ImageLayout::eGeneral, ao.info.size.width,
                    ao.info.size.height);
    if (norm_img) {
        d.normals = MakeImgDesc(norm_img->GetImage(), {}, norm_img->info.pixel_format,
                                vk::ImageAspectFlagBits::eColor, norm_img->usage_flags,
                                vk::ImageLayout::eGeneral, norm_img->info.size.width,
                                norm_img->info.size.height);
        d.has_normals = 1;
    }
    const auto view = camera.SceneView();
    std::memcpy(d.view, view.data(), sizeof(d.view));
    std::memcpy(d.proj, proj.data(), sizeof(d.proj));
    d.render_width = depth.info.size.width;
    d.render_height = depth.info.size.height;
    d.temporal = temporal ? 1 : 0;
    d.radius = 1.5f;
    d.thickness = 0.4f;
    d.power = 1.5f;
    d.blur_taps = 2;
    d.blur_depth = 0.05f;
    d.blur_normal = 8.0f;
    Api()->vbao_record_ao_pass(backend_, &d);

    frame_ao = target_id;
    frame_ao_width = ao.info.size.width;
    frame_ao_height = ao.info.size.height;
    view_drawn = false;
}
void Vbao::DrawView(VideoCore::ImageId ao_id, vk::Image output, u32 width, u32 height,
                    VideoCore::Image* guest) {
    if (!backend_ || !ao_id || !output) return;
    auto& ao = texture_cache.GetImage(ao_id);
    if (guest && !(guest->usage_flags & vk::ImageUsageFlagBits::eStorage)) {
        runtime.EnsureBackingUsage(guest, vk::ImageUsageFlagBits::eStorage);
        if (!(guest->usage_flags & vk::ImageUsageFlagBits::eStorage)) return;
    }
    scheduler.EndRendering();
    runtime.Transit(&ao, vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eComputeShader,
                    vk::AccessFlagBits2::eShaderRead);
    if (guest) {
        runtime.Transit(guest, vk::ImageLayout::eGeneral,
                        vk::PipelineStageFlagBits2::eComputeShader,
                        vk::AccessFlagBits2::eShaderWrite);
    }
    runtime.FlushBarriers();
    BineVbaoDebugViewDesc d{};
    d.struct_size = sizeof(d);
    d.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    d.ao_target =
        MakeImgDesc(ao.GetImage(), {}, ao.info.pixel_format, vk::ImageAspectFlagBits::eColor,
                    ao.usage_flags, vk::ImageLayout::eGeneral, ao.info.size.width,
                    ao.info.size.height);
    d.output = MakeImgDesc(output, {}, vk::Format::eR8G8B8A8Unorm, vk::ImageAspectFlagBits::eColor,
                           {}, vk::ImageLayout::eGeneral, width, height);
    d.ao_width = frame_ao_width;
    d.ao_height = frame_ao_height;
    d.own_barriers = guest == nullptr ? 1 : 0;
    Api()->vbao_record_debug_view(backend_, &d);
}
void Vbao::OnUpscaled(vk::Image output, u32 width, u32 height) {
    if (BbSettings::Get().debug_view != BbSettings::DebugAo || !frame_ao) return;
    DrawView(frame_ao, output, width, height, nullptr);
    view_drawn = true;
}
void Vbao::OnDisplayPass(VideoCore::ImageId frame_id) {
    if (BbSettings::Get().debug_view == BbSettings::DebugAo && frame_ao && !view_drawn &&
        frame_id) {
        auto& img = texture_cache.GetImage(frame_id);
        DrawView(frame_ao, img.GetImage(), img.info.size.width, img.info.size.height, &img);
    }
    frame_ao = {};
    view_drawn = false;
}

// --- CameraMotion -------------------------------------------------------------------------------

CameraMotion::CameraMotion(const Instance& instance_, Scheduler& scheduler_,
                           VideoCore::TextureCache& texture_cache_, Runtime& runtime_)
    : instance{instance_},
      scheduler{scheduler_},
      texture_cache{texture_cache_},
      runtime{runtime_} {
    ProbeMigratedEnvRegistry();
    const auto ops = MakeSyncOps(&scheduler);
    backend_ = Api()->camera_motion_create(instance.RawAbiHandle(), &ops);
    if (backend_) {
        debug_overlay = Api()->camera_motion_debug_overlay_enabled(backend_) != 0;
        for_upscaler = Api()->camera_motion_enabled(backend_) != 0;
    }
}

CameraMotion::~CameraMotion() {
    if (backend_) Api()->camera_motion_destroy(backend_);
}

vk::ImageView CameraMotion::ObjectMotionView() const noexcept {
    return object_motion ? object_motion->View() : vk::ImageView{};
}

vk::Image CameraMotion::ObjectMotionImage(u32 width, u32 height) const noexcept {
    return object_motion ? object_motion->Image(width, height) : vk::Image{};
}

bool CameraMotion::PrepareObjectMotion(u32 width, u32 height, vk::Image& out_image,
                                       vk::ImageView& out_view) const noexcept {
    out_image = vk::Image{};
    out_view = vk::ImageView{};
    if (!object_motion || !object_motion->Enabled()) return false;
    bool valid = false;
    const vk::ImageView view = object_motion->PrepareRead(width, height, valid);
    if (!valid || !view) return false;
    const vk::Image image = object_motion->Image(width, height);
    if (!image) return false;
    out_image = image;
    out_view = view;
    return true;
}

float CameraMotion::VerticalFov() const noexcept {
    if (!current.valid || std::abs(current.proj[1]) < 1e-4f) return 1.0f;
    return 2.0f * std::atan(1.0f / std::abs(current.proj[1]));
}

float CameraMotion::Near() const noexcept {
    if (!current.valid) return 0.1f;
    const float zs = current.proj[2], zo = current.proj[3];
    const float n = std::abs(zs) > 1e-5f ? std::abs(zo / zs) : std::abs(zo);
    return (std::isfinite(n) && n > 1e-4f && n < 100.0f) ? n : 0.1f;
}

void CameraMotion::CameraVectors(float position[3], float up[3], float right[3],
                                 float forward[3]) const noexcept {
    if (!current.valid) {
        std::memset(position, 0, 12);
        up[0] = 0; up[1] = 1; up[2] = 0;
        right[0] = 1; right[1] = 0; right[2] = 0;
        forward[0] = 0; forward[1] = 0; forward[2] = 1;
        return;
    }
    position[0] = current.inv_view[3];
    position[1] = current.inv_view[7];
    position[2] = current.inv_view[11];
    right[0] = current.inv_view[0];
    right[1] = current.inv_view[4];
    right[2] = current.inv_view[8];
    up[0] = current.inv_view[1];
    up[1] = current.inv_view[5];
    up[2] = current.inv_view[9];
    forward[0] = current.inv_view[2];
    forward[1] = current.inv_view[6];
    forward[2] = current.inv_view[10];
}

std::array<std::array<float, 4>, 3> CameraMotion::TaaDepthParameters() const noexcept {
    const auto reproj = CameraMatrices::MultiplyAffine(previous.view, current.inv_view);
    return {{current.proj, previous.proj, {reproj[8], reproj[9], reproj[10], reproj[11]}}};
}

bool CameraMotion::ClipTransforms(std::array<float, 16>& view_to_clip,
                                  std::array<float, 16>& clip_to_prev_clip,
                                  std::array<float, 16>& prev_clip_to_clip) const noexcept {
    return current.valid && previous.valid &&
           CameraMatrices::ClipTransforms(current.view, current.inv_view, current.proj,
                                          previous.view, previous.inv_view, previous.proj,
                                          view_to_clip, clip_to_prev_clip, prev_clip_to_clip);
}

void CameraMotion::PrintState(int frame) const {
    std::printf("CameraMotion dump %d: cur.valid=%d prev.valid=%d proj=(%g,%g,%g,%g)\n", frame,
                int(current.valid), int(previous.valid), current.proj[0], current.proj[1],
                current.proj[2], current.proj[3]);
}

void CameraMotion::OnConstants(const float* data) {
    if (!Enabled() || !data) return;
    // Scene constants: far plane 3000, 1/far, and the render size.
    if (data[0] != 3000.0f || data[4] < 64.0f || data[5] < 64.0f ||
        std::abs(data[1] * data[0] - 1.0f) > 1e-3f) {
        return;
    }
    legacy_seen = true;
    if ((pass_has_camera && !pass_universal) || side_pass) {
        return;
    }
    pass_universal = false;
    static const bool frame_log = bb_env("BB_CAMERA_FRAME_LOG") != nullptr;
    if (frame_log) {
        std::printf("Camera frame %llu:",
                    static_cast<unsigned long long>(
                        BbStats::gpu_frames.load(std::memory_order_relaxed)));
        for (int i = 48; i < 68; ++i) {
            std::printf(" %.6g", data[i]);
        }
        std::printf("\n");
    }
    std::memcpy(pass_camera.view.data(), data + 8, 12 * sizeof(float));
    std::memcpy(pass_camera.inv_view.data(), data + 180, 12 * sizeof(float));
    static const bool own_inverse = [] {
        const char* env = bb_env("BB_CAMERA_INVERSE");
        return env && std::strcmp(env, "own") == 0;
    }();
    const auto computed_inverse = CameraMatrices::InverseAffine(pass_camera.view);
    float inverse_gap = 0.0f;
    for (int i = 0; i < 12; ++i) {
        inverse_gap = std::max(inverse_gap, std::abs(computed_inverse[i] - pass_camera.inv_view[i]));
    }
    const auto game_inverse = pass_camera.inv_view;
    if (own_inverse != BbToggle::Disabled(BbToggle::CameraOwnInverse)) {
        pass_camera.inv_view = computed_inverse;
    }
    static const bool camera_log = bb_env("BB_CAMERA_LOG") != nullptr;
    if (camera_log) {
        using Clock = std::chrono::steady_clock;
        static const auto start = Clock::now();
        static auto next = start;
        if (const auto now = Clock::now(); now >= next) {
            next = now + std::chrono::milliseconds(100);
            std::printf("Camera: %.3f s at %.3f %.3f %.3f (inverse of view: %.3f %.3f %.3f, "
                        "largest difference %.4f) forward %.4f %.4f %.4f\n",
                        std::chrono::duration<double>(now - start).count(), game_inverse[3],
                        game_inverse[7], game_inverse[11], computed_inverse[3], computed_inverse[7],
                        computed_inverse[11], inverse_gap, game_inverse[2], game_inverse[6],
                        game_inverse[10]);
        }
    }
    static const float forced_y = [] {
        const char* env = bb_env("BB_CAMERA_Y");
        return !env ? 0.0f
                    : (std::strcmp(env, "up") == 0 ? -1.0f
                                                   : (std::strcmp(env, "down") == 0 ? 1.0f : 0.0f));
    }();
    const float y_sign = (forced_y != 0.0f ? forced_y : gbuffer_y_sign) *
                         (BbToggle::Disabled(BbToggle::CameraYFlip) ? -1.0f : 1.0f);
    pass_camera.proj = {data[52] * gbuffer_x_sign, data[57] * y_sign, data[62], data[63]};
    {
        static int last_sign = 0;
        const int sign = (data[57] < 0.0f ? -2 : 2) + (gbuffer_y_sign < 0.0f ? -1 : 1);
        if (sign != last_sign) {
            last_sign = sign;
            std::printf("Camera motion: projection x %.4f y %.4f z %.6f %.6f, G-buffer viewport y "
                        "%s: screen y follows view %s\n",
                        data[52], data[57], data[62], data[63],
                        gbuffer_y_sign < 0.0f ? "flipped" : "not flipped",
                        pass_camera.proj[1] < 0.0f ? "-y" : "+y");
        }
    }
    pass_camera.valid = pass_camera.proj[0] != 0.0f && pass_camera.proj[1] != 0.0f;
    const std::array<u32, 2> size{u32(data[4]), u32(data[5])};
    if (size != render_size) {
        std::printf("Camera motion: scene render size %ux%u\n", size[0], size[1]);
        render_size = size;
    }
    pass_has_camera = true;
    frame_has_camera = true;
}

void CameraMotion::OnUniversalCamera(const V2Camera::Camera& cam) {
    if (!Enabled() || !cam.valid || side_pass) return;
    const auto mode = V2Camera::GetMode();
    if (mode == V2Camera::Mode::Off) return;
    const float y_sign = gbuffer_y_sign * (BbToggle::Disabled(BbToggle::CameraYFlip) ? -1.0f : 1.0f);
    Camera signed_cam{cam.view, cam.inv_view, cam.proj, true};
    signed_cam.proj[0] *= gbuffer_x_sign;
    signed_cam.proj[1] *= y_sign;
    if (mode == V2Camera::Mode::Verify) {
        if (!verify_pass_has) {
            verify_pass = cam;
            verify_pass_has = true;
        }
        return;
    }
    if (pass_has_camera) return;
    pass_camera = signed_cam;
    pass_has_camera = true;
    frame_has_camera = true;
    pass_universal = true;
}

bool CameraMotion::PlausibleSceneDepth(VideoCore::ImageId depth,
                                       const V2Camera::Camera& cam) const {
    if (!depth || !cam.valid || cam.proj[0] == 0.0f || cam.proj[1] == 0.0f) return false;
    const auto& img = texture_cache.GetImage(depth);
    if (img.info.size.width < 256 || img.info.size.height < 256) return false;
    const float target_aspect = float(img.info.size.width) / float(img.info.size.height);
    const float cam_aspect = std::abs(cam.proj[1] / cam.proj[0]);
    return std::abs(target_aspect - cam_aspect) < 0.35f * target_aspect;
}

void CameraMotion::OnGBufferPass(VideoCore::ImageId depth, float x_sign, float y_sign) {
    if (!Enabled() || !depth) return;
    const auto& img = texture_cache.GetImage(depth);
    const u64 area = u64(img.info.size.width) * img.info.size.height;
    if (area < frame_depth_area) {
        side_pass = true;
        return;
    }
    side_pass = false;
    frame_depth_area = area;
    depth_id = depth;
    gbuffer_x_sign = x_sign >= 0.0f ? 1.0f : -1.0f;
    gbuffer_y_sign = y_sign >= 0.0f ? 1.0f : -1.0f;
    if (frame_gbuffer_passes < pass_positions.size() && pass_has_camera) {
        pass_positions[frame_gbuffer_passes] = {pass_camera.inv_view[3], pass_camera.inv_view[7],
                                                pass_camera.inv_view[11]};
    }
    ++frame_gbuffer_passes;
}

void CameraMotion::VerifyUniversalCamera() {
    if (!verify_pass_has || !current.valid) return;
    verify_previous = verify_current;
    verify_current = verify_pass;
    verify_current.proj[0] *= gbuffer_x_sign;
    verify_current.proj[1] *= gbuffer_y_sign;
    if (previous.valid && verify_previous.valid) {
        const V2Camera::Camera leg_cur{current.view, current.inv_view, current.proj, true, true};
        const V2Camera::Camera leg_prev{previous.view, previous.inv_view, previous.proj, true,
                                        true};
        const float err = V2Camera::MaxReprojectionError(leg_cur, leg_prev, verify_current,
                                                         verify_previous, 1920.0f, 1080.0f);
        verify_worst = std::max(verify_worst, err);
        ++verify_frames;
    }
}

void CameraMotion::CommitFrameCamera() {
    if (committed) return;
    committed = true;
    if (!pass_has_camera || !pass_camera.valid) return;
    previous = current;
    current = pass_camera;
    frame_has_camera = true;

    const float pos[3] = {current.inv_view[3], current.inv_view[7], current.inv_view[11]};
    const float fwd[3] = {current.inv_view[2], current.inv_view[6], current.inv_view[10]};
    V2Camera::SetWorldCamera(pos, fwd);

    cut = false;
    if (previous.valid) {
        static const auto cut_limits = []() -> std::pair<float, float> {
            const char* env = bb_env("BB_CAMERA_CUT");
            if (env && std::strcmp(env, "0") == 0) return {0.0f, -1.0f};
            float dist = 2.0f, deg = 45.0f;
            if (env) std::sscanf(env, "%f,%f", &dist, &deg);
            return {dist * dist, std::cos(deg * 3.14159265f / 180.0f)};
        }();
        if (cut_limits.first > 0.0f) {
            const float dx = current.inv_view[3] - previous.inv_view[3];
            const float dy = current.inv_view[7] - previous.inv_view[7];
            const float dz = current.inv_view[11] - previous.inv_view[11];
            const float dot_fwd = current.inv_view[2] * previous.inv_view[2] +
                                  current.inv_view[6] * previous.inv_view[6] +
                                  current.inv_view[10] * previous.inv_view[10];
            if (dx * dx + dy * dy + dz * dz > cut_limits.first || dot_fwd < cut_limits.second) {
                cut = true;
                if (object_motion) object_motion->InvalidateHistory();
            }
        }
    }
    if (V2Camera::GetMode() == V2Camera::Mode::Verify && !pass_universal) {
        VerifyUniversalCamera();
    }
    static const bool camlog_enabled = bb_env("BB_CAMLOG") != nullptr;
    if (camlog_enabled && current.valid) {
        const float yaw = std::atan2(current.view[8], current.view[10]);
        static float cached_yaw = 0.0f;
        if (yaw != cached_yaw) {
            cached_yaw = yaw;
            std::printf("Camlog %.5f\n", yaw);
        }
    }
}

void CameraMotion::RecordMotion(vk::ImageView depth_view, vk::ImageView motion_view, u32 width,
                                u32 height) {
    CommitFrameCamera();
    if (!backend_ || !current.valid || !previous.valid) return;
    bool obj_valid = false;
    vk::ImageView obj_view{};
    if (object_motion && object_motion->Enabled()) {
        obj_view = object_motion->PrepareRead(width, height, obj_valid);
    }
    BineCameraMotionRecordDesc rec{};
    rec.struct_size = sizeof(rec);
    rec.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    rec.depth_view = reinterpret_cast<BineGpuVkImageView>(static_cast<VkImageView>(depth_view));
    rec.motion_view = reinterpret_cast<BineGpuVkImageView>(static_cast<VkImageView>(motion_view));
    rec.object_motion_view =
        reinterpret_cast<BineGpuVkImageView>(static_cast<VkImageView>(obj_view));
    rec.width = width;
    rec.height = height;
    rec.object_valid = obj_valid ? 1 : 0;

    auto pack = [](const Camera& c) {
        BineCameraPoseDesc d{};
        d.struct_size = sizeof(d);
        d.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
        std::memcpy(d.view, c.view.data(), sizeof(c.view));
        std::memcpy(d.inv_view, c.inv_view.data(), sizeof(c.inv_view));
        std::memcpy(d.proj, c.proj.data(), sizeof(c.proj));
        d.valid = c.valid ? 1 : 0;
        d.translation_known = 1;
        return d;
    };
    const auto cur_p = pack(current), prev_p = pack(previous);
    Api()->camera_motion_record(backend_, &rec, &cur_p, &prev_p, jitter.data(),
                                previous_jitter.data());
}

void CameraMotion::Overlay(VideoCore::ImageId frame) {
    if (!backend_ || !depth_id || !frame) return;
    auto& depth = texture_cache.GetImage(depth_id);
    auto& color = texture_cache.GetImage(frame);
    if (!(color.usage_flags & vk::ImageUsageFlagBits::eStorage)) {
        runtime.EnsureBackingUsage(&color, vk::ImageUsageFlagBits::eStorage);
        if (!(color.usage_flags & vk::ImageUsageFlagBits::eStorage)) return;
    }
    scheduler.EndRendering();
    runtime.Transit(&depth, vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eComputeShader,
                    vk::AccessFlagBits2::eShaderRead);
    runtime.Transit(&color, vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eComputeShader,
                    vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite);
    runtime.FlushBarriers();

    BineCameraOverlayDesc ov{};
    ov.struct_size = sizeof(ov);
    ov.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    ov.depth_image = reinterpret_cast<BineGpuVkImage>(static_cast<VkImage>(depth.GetImage()));
    ov.color_image = reinterpret_cast<BineGpuVkImage>(static_cast<VkImage>(color.GetImage()));
    ov.depth_format = static_cast<uint32_t>(depth.info.pixel_format);
    ov.color_format = static_cast<uint32_t>(color.info.pixel_format);
    ov.width = color.info.size.width;
    ov.height = color.info.size.height;
    ov.mode = BbToggle::Disabled(1u << 20)   ? 1u
              : BbToggle::Disabled(1u << 21) ? 2u
              : BbToggle::Disabled(1u << 22) ? 3u
              : BbToggle::Disabled(1u << 23) ? 4u
                                             : 0u;
    auto pack = [](const Camera& c) {
        BineCameraPoseDesc d{};
        d.struct_size = sizeof(d);
        d.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
        std::memcpy(d.view, c.view.data(), sizeof(c.view));
        std::memcpy(d.inv_view, c.inv_view.data(), sizeof(c.inv_view));
        std::memcpy(d.proj, c.proj.data(), sizeof(c.proj));
        d.valid = c.valid ? 1 : 0;
        d.translation_known = 1;
        return d;
    };
    const auto cur_p = pack(current), prev_p = pack(previous);
    Api()->camera_motion_record_overlay(backend_, &ov, &cur_p, &prev_p, jitter.data(),
                                        previous_jitter.data());
}

void CameraMotion::OnDisplayPass(VideoCore::ImageId frame) {
    CommitFrameCamera();
    if (debug_overlay && frame && depth_id && current.valid && previous.valid) {
        Overlay(frame);
    }
    if (!frame_has_camera) InvalidateHistory();
    frame_has_camera = false;
    pass_has_camera = false;
    pass_universal = false;
    verify_pass_has = false;
    committed = false;
    cut = false;
    frame_gbuffer_passes = 0;
    depth_id = {};
    frame_depth_area = 0;
    side_pass = false;
}

// --- ObjectMotion -------------------------------------------------------------------------------

ObjectMotion::ObjectMotion(const Instance& instance_, Scheduler& scheduler_)
    : instance{instance_}, scheduler{scheduler_} {
    const auto ops = MakeSyncOps(&scheduler);
    BineObjectMotionConfig cfg{};
    cfg.struct_size = sizeof(cfg);
    cfg.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    cfg.frame_slots = Shader::MotionVectors::FrameSlots;
    cfg.params_per_frame = Shader::MotionVectors::ParamsPerFrame;
    cfg.table_entries_per_frame = Shader::MotionVectors::TableEntriesPerFrame;
    cfg.vertices_per_frame = 0;
    cfg.enabled = 1;
    uint64_t p_bda = 0, pos_bda = 0;
    backend_ = Api()->object_motion_create(instance.RawAbiHandle(), &ops, &cfg, &p_bda, &pos_bda);
    enabled = backend_ && Api()->object_motion_enabled(backend_) != 0;
    if (enabled) {
        Shader::MotionVectors::params_address = p_bda;
        Shader::MotionVectors::positions_address = pos_bda;
    }
}

ObjectMotion::~ObjectMotion() {
    if (backend_) Api()->object_motion_destroy(backend_);
}

bool ObjectMotion::Moving(const Motion::History::GateKey& key, u64 palette, Motion::Anchor anchor) {
    if (!backend_) return true;
    const float a[3] = {anchor.x, anchor.y, anchor.z};
    return Api()->object_motion_moving(backend_, key.shader, key.geometry,
                                       key.index_count, key.first_instance, palette,
                                       anchor.valid ? 1 : 0, a) != 0;
}

void ObjectMotion::InvalidateHistory() {
    if (backend_) Api()->object_motion_invalidate_history(backend_);
}

vk::ImageView ObjectMotion::View() const noexcept {
    return backend_ ? vk::ImageView{reinterpret_cast<VkImageView>(
                          Api()->object_motion_get_view(backend_))}
                    : vk::ImageView{};
}

vk::Image ObjectMotion::Image(u32 width, u32 height) const noexcept {
    return backend_ ? vk::Image{reinterpret_cast<VkImage>(
                          Api()->object_motion_get_image(backend_, width, height))}
                    : vk::Image{};
}

namespace {
BineObjectMotionDrawDesc PackMotionDraw(const Motion::Draw& d, Motion::Anchor a) noexcept {
    BineObjectMotionDrawDesc out{};
    out.struct_size = sizeof(out);
    out.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    out.vs_hash = d.shader;
    out.vertex_binding_hash = d.geometry;
    out.index_address = d.indices;
    out.index_hash = d.topology;
    out.transform_hash = d.instance_data;
    out.num_indices = d.index_count;
    out.min_index = d.vertices.count > 0 ? d.vertices.first : 1u;
    out.max_index = d.vertices.count > 0 ? (d.vertices.first + d.vertices.count - 1u) : 0u;
    out.vertex_offset = 0;
    out.first_instance = d.first_instance;
    out.num_instances = d.instances;
    out.flags = (d.index_count > 0 ? BINE_OBJ_MOTION_DRAW_INDEXED : 0u) |
                (a.valid ? BINE_OBJ_MOTION_DRAW_HAS_ANCHOR : 0u);
    out.anchor_x = a.x;
    out.anchor_y = a.y;
    out.anchor_z = a.z;
    return out;
}
} // namespace

u32 ObjectMotion::PrepareDraw(const DrawInfo& draw, Motion::Anchor anchor) {
    if (!backend_) return 0u;
    const auto d = PackMotionDraw(draw, anchor);
    return Api()->object_motion_prepare_draw(backend_, &d,
                                             BbToggle::Disabled(1u << 29) ? 1 : 0);
}

u32 ObjectMotion::PrepareInstancedDraw(const DrawInfo& draw, std::span<const u64> hashes,
                                       bool static_world) {
    if (!backend_) return 0u;
    const auto d = PackMotionDraw(draw, {});
    return Api()->object_motion_prepare_instanced_draw(
        backend_, &d, hashes.empty() ? nullptr : hashes.data(),
        static_cast<uint32_t>(hashes.size()), static_world ? 1 : 0,
        BbToggle::Disabled(1u << 29) ? 1 : 0);
}

void ObjectMotion::Attach(RenderState& state, u32 width, u32 height) {
    if (!backend_) return;
    BineObjectMotionTargetOut t{};
    t.struct_size = sizeof(t);
    t.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    if (!Api()->object_motion_acquire_attachment(backend_, width, height, &t)) return;
    constexpr u32 slot = Shader::MotionVectors::Output;
    auto& att = state.color_attachments[slot];
    att = {};
    att.image_view = vk::ImageView{reinterpret_cast<VkImageView>(t.view)};
    att.image_layout = static_cast<vk::ImageLayout>(t.layout);
    att.is_clear = t.is_clear ? 1u : 0u;
    att.clear_value = {};
    state.num_color_attachments = std::max<u16>(state.num_color_attachments, slot + 1);
}

void ObjectMotion::RestoreClear(u32 width, u32 height) {
    if (backend_) Api()->object_motion_restore_clear(backend_, width, height);
}

void ObjectMotion::OnFrameStart() {
    ++frame;
    index_ranges.Trim(frame);
    if (!backend_) return;
    const bool active = BbSettings::Get().object_motion &&
                        BbSettings::Get().upscaler != BbSettings::UpscalerOff &&
                        !BbSettings::IsSpatial(BbSettings::Get().upscaler);
    static const bool stats = bb_env("BB_FRAME_STATS") != nullptr;
    Api()->object_motion_on_frame_start(backend_, active ? 1 : 0, stats ? 1 : 0);
    tracing = Api()->object_motion_tracing(backend_) != 0;
}

vk::ImageView ObjectMotion::PrepareRead(u32 width, u32 height, bool& valid) {
    valid = false;
    if (!backend_) return vk::ImageView{};
    int32_t v = 0;
    const auto raw = Api()->object_motion_prepare_read(backend_, width, height, &v);
    valid = v != 0;
    return vk::ImageView{reinterpret_cast<VkImageView>(raw)};
}

// --- SceneTargets -------------------------------------------------------------------------------

namespace {
BineSceneNativeImageDesc PackNativeImage(const VideoCore::Image& img) noexcept {
    BineSceneNativeImageDesc d{};
    d.struct_size = sizeof(d);
    d.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    d.uid = img.image_uid;
    d.native_image = reinterpret_cast<BineGpuVkImage>(static_cast<VkImage>(img.GetImage()));
    d.pixel_format = static_cast<uint32_t>(img.info.pixel_format);
    d.backing_format = static_cast<uint32_t>(img.backing ? img.backing->image.image_ci.format
                                                         : img.info.pixel_format);
    d.width = img.info.size.width;
    d.height = img.info.size.height;
    d.depth = img.info.size.depth;
    d.mip_levels = img.info.resources.levels;
    d.array_layers = img.info.resources.layers;
    d.num_samples = img.info.num_samples;
    d.usage_flags = static_cast<uint32_t>(img.usage_flags);
    d.create_flags = img.backing ? static_cast<uint32_t>(img.backing->image.image_ci.flags) : 0u;
    d.aspect_mask = static_cast<uint32_t>(img.aspect_mask);
    if (img.aspect_mask & vk::ImageAspectFlagBits::eDepth) d.flags |= BINE_SCENE_IMAGE_IS_DEPTH;
    if (img.info.props.is_block) d.flags |= BINE_SCENE_IMAGE_IS_BLOCK;
    if (img.scene_proxy) d.flags |= BINE_SCENE_IMAGE_HAS_PROXY;
    return d;
}

// Unlike a blit, the depth/stencil resampler records a graphics draw outside
// the guest state tracker. Its pipeline, descriptors and dynamic state replace
// the bindings that the next guest draw would otherwise be allowed to reuse.
void InvalidateAfterSceneResample(Scheduler& scheduler) {
    scheduler.GetDynamicState().Invalidate();
    scheduler.InvalidateCommandDedup();
    V2SetSkip::Invalidate();
}

void MarkSceneProxy(VideoCore::ImageId id, VideoCore::Image& img) {
    static const bool proxy_epoch_fix = !bb_env_off("BB_SCENE_PROXY_EPOCH_FIX");
    const bool was_proxy = img.scene_proxy;
    img.scene_proxy = true;
    if (id) {
        V2Ready::NoteImageTagSceneProxy(id.index + 1u);
    }
    if (!proxy_epoch_fix || !was_proxy) {
        VideoCore::BumpImageStateEpoch();
    }
    if (!was_proxy) {
        V2Ready::BumpImageRebindGeneration();
    }
}

BineSceneViewDesc PackSceneView(const VideoCore::ImageViewInfo& info) noexcept {
    BineSceneViewDesc v{};
    v.struct_size = sizeof(v);
    v.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    v.format = static_cast<uint32_t>(info.format);
    v.base_mip = info.range.base.level;
    v.mip_count = info.range.extent.levels;
    v.is_storage = info.is_storage ? 1 : 0;
    v.swizzle_r = static_cast<uint32_t>(info.mapping.r);
    v.swizzle_g = static_cast<uint32_t>(info.mapping.g);
    v.swizzle_b = static_cast<uint32_t>(info.mapping.b);
    v.swizzle_a = static_cast<uint32_t>(info.mapping.a);
    return v;
}
} // namespace

SceneTargets::SceneTargets(const Instance& inst, Scheduler& sched, Runtime& rt,
                           VideoCore::TextureCache& tc)
    : SceneTargets(inst, sched, rt, [&tc](VideoCore::ImageId id, u64 uid) -> VideoCore::Image* {
          if (!id) return nullptr;
          auto& im = tc.GetImage(id);
          return (uid == 0 || im.image_uid == uid) ? &im : nullptr;
      }) {}

SceneTargets::SceneTargets(const Instance& inst, Scheduler& sched, Runtime& rt, Lookup lk)
    : instance{inst}, scheduler{sched}, runtime{rt}, lookup{std::move(lk)} {
    const auto ops = MakeSyncOps(&scheduler);
    backend_ = Api()->scene_targets_create(instance.RawAbiHandle(), &ops);
}

SceneTargets::~SceneTargets() {
    if (backend_) Api()->scene_targets_destroy(backend_);
}

void SceneTargets::SyncCachedState() noexcept {
    if (!backend_) return;
    uint32_t sw = 0, sh = 0, nw = 0, nh = 0;
    uint64_t gen = 0;
    Api()->scene_targets_get_state(backend_, &sw, &sh, &nw, &nh, &gen);
    size = {sw, sh};
    native = {nw, nh};
    generation = gen;
}

bool SceneTargets::SetSize(SceneResolution::Size next) {
    if (!backend_) return false;
    if (next == size) return false;
    ResolveAll();
    const bool changed = Api()->scene_targets_set_size(backend_, next.width, next.height) != 0;
    if (changed) {
        for (const auto& [uid, id] : uid_to_id_) {
            if (auto* img = lookup(id, uid)) {
                img->scene_proxy = false;
            }
        }
        uid_to_id_.clear();
        V2Ready::ClearImageTagSceneProxies();
        static const bool taa_resize_fix = !bb_env_off("BB_TAA_RESIZE_FIX");
        if (taa_resize_fix) {
            VideoCore::BumpImageStateEpoch();
            V2Ready::BumpImageRebindGeneration();
            GameVkDirect::InvalidateScenePassEnv(/*reset_last_scale=*/true);
            GameVkDirect::ClearPrimaryPassSignatureDirectory();
        }
    }
    SyncCachedState();
    return changed;
}

void SceneTargets::SetNative(SceneResolution::Size scene_native) {
    if (!backend_) return;
    Api()->scene_targets_set_native(backend_, scene_native.width, scene_native.height);
    SyncCachedState();
}

SceneResolution::Size SceneTargets::ShaderSceneSize() const {
    if (!Reduced() || native.width == 0 || native.height == 0) return {1920, 1080};
    return {u32(std::lround(1920.0 * size.width / native.width)),
            u32(std::lround(1080.0 * size.height / native.height))};
}

bool SceneTargets::DepthProxies() const {
    return backend_ && Api()->scene_targets_depth_proxies(backend_) != 0;
}

bool SceneTargets::EligibleScene(const VideoCore::Image& img) const {
    if (img.info.num_samples > 1 || img.info.resources.layers > 1 || img.info.size.depth > 1 ||
        img.info.props.is_block) {
        return false;
    }
    const bool is_depth = static_cast<bool>(img.aspect_mask & vk::ImageAspectFlagBits::eDepth);
    if (is_depth && !DepthProxies()) return false;
    return img.info.size.width >= native.width && img.info.size.width < native.width + 8 &&
           img.info.size.height >= native.height && img.info.size.height < native.height + 8;
}

bool SceneTargets::Eligible(const VideoCore::Image& img) const {
    if (EligibleScene(img)) return true;
    if (BbToggle::Disabled(BbToggle::SceneHalfRes)) return false;
    if (img.info.num_samples > 1 || img.info.resources.layers > 1 || img.info.size.depth > 1 ||
        img.info.props.is_block) {
        return false;
    }
    const u32 hw = native.width / 2, hh = native.height / 2;
    return hw > 0 && hh > 0 && img.info.size.width == hw && img.info.size.height == hh;
}

SceneResolution::Size SceneTargets::ProxySize(const VideoCore::Image& img, u32 level) const {
    const u32 base_w = (img.info.size.width == native.width / 2) ? std::max(1u, size.width / 2)
                                                                 : size.width;
    const u32 base_h = (img.info.size.height == native.height / 2) ? std::max(1u, size.height / 2)
                                                                   : size.height;
    return {std::max(1u, base_w >> level), std::max(1u, base_h >> level)};
}

bool SceneTargets::Tracks(u64 image_uid) const {
    return !copying && backend_ && Api()->scene_targets_tracks(backend_, image_uid) != 0;
}

SceneTargets::Target SceneTargets::Attachment(VideoCore::ImageId id,
                                              const VideoCore::ImageViewInfo& info) {
    if (!backend_) return {};
    auto* img = lookup(id, 0);
    if (!img) return {};
    VideoCore::Image& native_img = *img;
    uid_to_id_[native_img.image_uid] = id;
    const auto nd = PackNativeImage(native_img);
    const auto vd = PackSceneView(info);
    const auto ps = ProxySize(native_img, info.range.base.level);
    int32_t needs_fill = 0;
    BineSceneTargetOut out{};
    out.struct_size = sizeof(out);
    out.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    Api()->scene_targets_attachment(backend_, &nd, ps.width, ps.height, &vd, &needs_fill, &out);
    if (needs_fill) {
        copying = true;
        const bool shader_res = Api()->scene_targets_is_shader_resampled(backend_, &nd) != 0;
        runtime.Transit(&native_img,
                        shader_res ? vk::ImageLayout::eShaderReadOnlyOptimal
                                   : vk::ImageLayout::eTransferSrcOptimal,
                        shader_res ? vk::PipelineStageFlagBits2::eFragmentShader
                                   : vk::PipelineStageFlagBits2::eTransfer,
                        shader_res ? vk::AccessFlagBits2::eShaderRead
                                   : vk::AccessFlagBits2::eTransferRead);
        runtime.FlushBarriers();
        Api()->scene_targets_record_copy(backend_, &nd, info.range.base.level, 0);
        if (shader_res) InvalidateAfterSceneResample(scheduler);
        copying = false;
        Api()->scene_targets_attachment(backend_, &nd, ps.width, ps.height, &vd, &needs_fill, &out);
    }
    if (out.image) {
        MarkSceneProxy(id, native_img);
        pending_native_resolve = true;
    }
    return {vk::Image{reinterpret_cast<VkImage>(out.image)},
            vk::ImageView{reinterpret_cast<VkImageView>(out.view)},
            static_cast<vk::ImageLayout>(out.layout), vk::ImageUsageFlags{out.usage}};
}

SceneTargets::Target SceneTargets::Read(VideoCore::ImageId id, const VideoCore::ImageViewInfo& info,
                                        vk::PipelineStageFlags2 dst_stages,
                                        vk::AccessFlags2 dst_access) {
    if (!backend_) return {};
    auto* img = lookup(id, 0);
    if (!img) return {};
    VideoCore::Image& native_img = *img;
    uid_to_id_[native_img.image_uid] = id;
    const auto nd = PackNativeImage(native_img);
    const auto vd = PackSceneView(info);
    const auto ps = ProxySize(native_img, info.range.base.level);
    int32_t needs_fill = 0;
    BineSceneTargetOut out{};
    out.struct_size = sizeof(out);
    out.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    Api()->scene_targets_read(backend_, &nd, ps.width, ps.height, &vd,
                              static_cast<uint64_t>(dst_stages), static_cast<uint64_t>(dst_access),
                              &needs_fill, &out);
    if (needs_fill) {
        copying = true;
        const bool shader_res = Api()->scene_targets_is_shader_resampled(backend_, &nd) != 0;
        runtime.Transit(&native_img,
                        shader_res ? vk::ImageLayout::eShaderReadOnlyOptimal
                                   : vk::ImageLayout::eTransferSrcOptimal,
                        shader_res ? vk::PipelineStageFlagBits2::eFragmentShader
                                   : vk::PipelineStageFlagBits2::eTransfer,
                        shader_res ? vk::AccessFlagBits2::eShaderRead
                                   : vk::AccessFlagBits2::eTransferRead);
        runtime.FlushBarriers();
        Api()->scene_targets_record_copy(backend_, &nd, 0, 0);
        if (shader_res) InvalidateAfterSceneResample(scheduler);
        copying = false;
        Api()->scene_targets_read(backend_, &nd, ps.width, ps.height, &vd,
                                  static_cast<uint64_t>(dst_stages),
                                  static_cast<uint64_t>(dst_access), &needs_fill, &out);
    }
    if (out.image) MarkSceneProxy(id, native_img);
    return {vk::Image{reinterpret_cast<VkImage>(out.image)},
            vk::ImageView{reinterpret_cast<VkImageView>(out.view)},
            static_cast<vk::ImageLayout>(out.layout), vk::ImageUsageFlags{out.usage}};
}

void SceneTargets::BeginClear(VideoCore::Image& image, const VideoCore::SubresourceRange& range) {
    if (backend_ && image.scene_proxy) {
        Api()->scene_targets_begin_clear(backend_, image.image_uid, range.base.level,
                                         range.extent.levels);
    }
}

void SceneTargets::EndClear(VideoCore::Image& image, const VideoCore::SubresourceRange& range,
                            const vk::ClearColorValue& color) {
    if (backend_ && image.scene_proxy && Reduced() && Eligible(image)) {
        Api()->scene_targets_end_clear(backend_, image.image_uid, range.base.level,
                                       range.extent.levels, color.float32.data());
    }
}

void SceneTargets::NativeAccess(VideoCore::Image& image, vk::AccessFlags2 access,
                                std::source_location caller) {
    if (copying || !backend_ || !image.scene_proxy || !Tracks(image.image_uid)) return;
    static const std::string no_resolve = [] {
        const char* env = bb_env("BB_SCENE_NO_RESOLVE");
        return env ? "," + std::string{env} + "," : std::string{};
    }();
    const std::string site =
        std::string{std::filesystem::path{caller.file_name()}.filename().string()} + ":" +
        std::to_string(caller.line());
    static const bool sampled_resolve = !bb_env_off("BB_SCENE_SAMPLED_RESOLVE");
    const bool skip = (sampled_access && !sampled_resolve) ||
                      (!no_resolve.empty() && no_resolve.find("," + site + ",") != std::string::npos);
    if (skip) return;
    const auto nd = PackNativeImage(image);
    const bool shader_res = Api()->scene_targets_is_shader_resampled(backend_, &nd) != 0;
    const bool is_write = static_cast<bool>(
        access & (vk::AccessFlagBits2::eMemoryWrite | vk::AccessFlagBits2::eShaderWrite |
                  vk::AccessFlagBits2::eColorAttachmentWrite |
                  vk::AccessFlagBits2::eDepthStencilAttachmentWrite |
                  vk::AccessFlagBits2::eTransferWrite));
    for (u32 lv = 0; lv < image.info.resources.levels; ++lv) {
        if (Api()->scene_targets_is_dirty(backend_, image.image_uid, lv)) {
            copying = true;
            const bool is_depth =
                static_cast<bool>(image.aspect_mask & vk::ImageAspectFlagBits::eDepth);
            runtime.Transit(&image,
                            shader_res
                                ? (is_depth ? vk::ImageLayout::eDepthStencilAttachmentOptimal
                                            : vk::ImageLayout::eColorAttachmentOptimal)
                                : vk::ImageLayout::eTransferDstOptimal,
                            shader_res
                                ? (is_depth ? vk::PipelineStageFlagBits2::eLateFragmentTests
                                            : vk::PipelineStageFlagBits2::eColorAttachmentOutput)
                                : vk::PipelineStageFlagBits2::eTransfer,
                            shader_res
                                ? (is_depth ? vk::AccessFlagBits2::eDepthStencilAttachmentWrite
                                            : vk::AccessFlagBits2::eColorAttachmentWrite)
                                : vk::AccessFlagBits2::eTransferWrite);
            runtime.FlushBarriers();
            Api()->scene_targets_record_copy(backend_, &nd, lv, 1);
            if (shader_res) InvalidateAfterSceneResample(scheduler);
            copying = false;
        }
        if (is_write) {
            Api()->scene_targets_note_native_write(backend_, image.image_uid, lv);
        }
    }
}

std::optional<SceneTargets::Target> SceneTargets::SampleProxy(
    const VideoCore::Image& image, const VideoCore::ImageViewInfo& info, bool no_transit) {
    if (!backend_ || !Reduced()) return std::nullopt;
    auto nd = PackNativeImage(image);
    if (no_transit) nd.flags |= BINE_SCENE_IMAGE_NO_TRANSIT;
    const auto vd = PackSceneView(info);
    static const bool sample_depth = !bb_env_off("BB_SCENE_SAMPLE_DEPTH");
    BineSceneTargetOut out{};
    out.struct_size = sizeof(out);
    out.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    if (!Api()->scene_targets_sample_proxy(backend_, &nd, &vd, sample_depth ? 1 : 0, &out)) {
        return std::nullopt;
    }
    return Target{vk::Image{reinterpret_cast<VkImage>(out.image)},
                  vk::ImageView{reinterpret_cast<VkImageView>(out.view)},
                  static_cast<vk::ImageLayout>(out.layout), vk::ImageUsageFlags{out.usage}};
}

bool SceneTargets::ProxyCurrent(const VideoCore::Image& image, u32 level, u32 levels) const {
    if (!backend_ || !Reduced()) return false;
    static const bool depth_proxies = !bb_env_off("BB_SCENE_DEPTH_PROXIES");
    static const bool sample_depth = !bb_env_off("BB_SCENE_SAMPLE_DEPTH");
    const bool is_depth = static_cast<bool>(image.aspect_mask & vk::ImageAspectFlagBits::eDepth);
    if (is_depth && !depth_proxies) return false;
    return Api()->scene_targets_proxy_current(backend_, image.image_uid, level, levels,
                                              is_depth ? 1 : 0, sample_depth ? 1 : 0) != 0;
}

vk::ImageLayout SceneTargets::PrepareSample(const VideoCore::Image& image, u32 level) {
    if (!backend_) return vk::ImageLayout::eGeneral;
    const auto nd = PackNativeImage(image);
    return static_cast<vk::ImageLayout>(Api()->scene_targets_prepare_sample(backend_, &nd, level));
}

bool SceneTargets::CopyProxy(VideoCore::ImageId src_id, VideoCore::ImageId dst_id) {
    if (!backend_ || !Reduced()) return false;
    static const bool copy_proxy = !bb_env_off("BB_SCENE_COPY_PROXY");
    if (!copy_proxy) return false;
    auto* src = lookup(src_id, 0);
    auto* dst = lookup(dst_id, 0);
    if (!src || !dst || !Eligible(*dst)) return false;
    uid_to_id_[src->image_uid] = src_id;
    uid_to_id_[dst->image_uid] = dst_id;
    const auto sd = PackNativeImage(*src);
    const auto dd = PackNativeImage(*dst);
    const auto ps = ProxySize(*dst, 0);
    if (!Api()->scene_targets_copy_proxy(backend_, &sd, &dd, ps.width, ps.height,
                                         debug ? 1 : 0)) {
        return false;
    }
    MarkSceneProxy(dst_id, *dst);
    V2Ready::NoteImageModified(dst_id);
    pending_native_resolve = true;
    return true;
}

void SceneTargets::ResolveAll() {
    if (!backend_) return;
    pending_native_resolve = false;
    const uint32_t count = Api()->scene_targets_list_tracked_uids(backend_, nullptr, 0);
    if (count == 0) return;
    std::vector<uint64_t> uids(count);
    Api()->scene_targets_list_tracked_uids(backend_, uids.data(), count);
    for (uint64_t uid : uids) {
        const auto it = uid_to_id_.find(uid);
        if (it == uid_to_id_.end()) continue;
        if (auto* img = lookup(it->second, uid)) {
            bool dirty = false;
            for (u32 level = 0; level < img->info.resources.levels && !dirty; ++level) {
                dirty = Api()->scene_targets_is_dirty(backend_, uid, level) != 0;
            }
            // Ready can write native views without a per-image Runtime::Transit.
            // End proxy ownership at this handoff, even for already resolved levels.
            // Otherwise a later attachment can LOAD a previous frame's proxy.
            if (dirty) {
                NativeAccess(*img, vk::AccessFlagBits2::eMemoryRead);
            }
            for (u32 level = 0; level < img->info.resources.levels; ++level) {
                Api()->scene_targets_note_native_write(backend_, uid, level);
            }
            V2Ready::NoteImageModified(it->second);
        }
    }
}

void SceneTargets::CleanupStaleEntries() {
    if (!backend_) return;
    const uint32_t count = Api()->scene_targets_list_tracked_uids(backend_, nullptr, 0);
    if (count == 0) return;
    std::vector<uint64_t> uids(count);
    Api()->scene_targets_list_tracked_uids(backend_, uids.data(), count);
    std::vector<uint64_t> dead;
    for (uint64_t uid : uids) {
        const auto it = uid_to_id_.find(uid);
        if (it == uid_to_id_.end() || lookup(it->second, uid) == nullptr) {
            dead.push_back(uid);
            if (it != uid_to_id_.end()) uid_to_id_.erase(it);
        }
    }
    if (!dead.empty()) {
        Api()->scene_targets_evict_uids(backend_, dead.data(), static_cast<uint32_t>(dead.size()));
    }
}

// --- FrameGeneration ----------------------------------------------------------------------------

FrameGeneration::FrameGeneration(const Instance& instance_, Scheduler& scheduler_)
    : instance{instance_}, scheduler{scheduler_} {
    const auto ops = MakeSyncOps(&scheduler);
    backend_ = Api()->frame_gen_create(instance.RawAbiHandle(), &ops);
    if (backend_) {
        async = Api()->frame_gen_is_async(backend_) != 0;
        SyncSettingsFromMenu();
    }
}

FrameGeneration::~FrameGeneration() {
    if (backend_) Api()->frame_gen_destroy(backend_);
}

void FrameGeneration::SyncSettingsFromMenu() const {
    if (!backend_) return;
    auto& s = BbSettings::Get();
    BineFrameGenStatusOut st{};
    st.struct_size = sizeof(st);
    st.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    if (Api()->frame_gen_sync_settings(backend_, s.frame_generation.load(),
                                       s.frame_generation_multiplier.load(), &st)) {
        if (st.amd_provider) {
            const char* kept = nullptr;
            KeepStableString(st.amd_provider, kept);
            s.fg_amd_provider = kept;
        }
        if (st.fsr_problem) {
            const char* kept = nullptr;
            KeepStableString(st.fsr_problem, kept);
            s.frame_generation_problem = kept;
        }
        if (st.dlss_problem) {
            const char* kept = nullptr;
            KeepStableString(st.dlss_problem, kept);
            s.dlssg_problem = kept;
        }
        if (st.amd_problem) {
            const char* kept = nullptr;
            KeepStableString(st.amd_problem, kept);
            s.fg_amd_problem = kept;
        }
    }
}

bool FrameGeneration::Wanted() const {
    SyncSettingsFromMenu();
    return backend_ && Api()->frame_gen_wanted(backend_) != 0;
}

int FrameGeneration::Provider() const {
    SyncSettingsFromMenu();
    return backend_ ? Api()->frame_gen_provider(backend_) : 0;
}

u32 FrameGeneration::WantedCount() const {
    SyncSettingsFromMenu();
    return backend_ ? Api()->frame_gen_wanted_count(backend_) : 0u;
}

void FrameGeneration::CaptureScene(const Scene& s) {
    if (!backend_) return;
    SyncSettingsFromMenu();
    BineFrameGenSceneDesc d{};
    d.struct_size = sizeof(d);
    d.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    d.color = MakeImgDesc(s.color, {}, s.color_format, vk::ImageAspectFlagBits::eColor, {},
                          vk::ImageLayout::eGeneral, s.width, s.height);
    d.depth = MakeImgDesc(s.depth, {}, s.depth_format, vk::ImageAspectFlagBits::eDepth, {},
                          vk::ImageLayout::eGeneral, s.render_width, s.render_height);
    d.motion = MakeImgDesc(s.motion, s.motion_view, vk::Format::eR16G16Sfloat,
                           vk::ImageAspectFlagBits::eColor, {}, vk::ImageLayout::eGeneral,
                           s.render_width, s.render_height);
    d.render_width = s.render_width;
    d.render_height = s.render_height;
    d.jitter_x = s.jitter_x;
    d.jitter_y = s.jitter_y;
    d.frame_ms = s.frame_ms;
    d.camera_near = s.camera_near;
    d.camera_far = s.camera_far;
    d.vertical_fov = s.vertical_fov;
    std::memcpy(d.camera_position, s.camera_position, sizeof(d.camera_position));
    std::memcpy(d.camera_up, s.camera_up, sizeof(d.camera_up));
    std::memcpy(d.camera_right, s.camera_right, sizeof(d.camera_right));
    std::memcpy(d.camera_forward, s.camera_forward, sizeof(d.camera_forward));
    d.reset = s.reset ? 1 : 0;
    d.has_matrices = s.has_matrices ? 1 : 0;
    std::memcpy(d.view_to_clip, s.view_to_clip.data(), sizeof(d.view_to_clip));
    std::memcpy(d.clip_to_prev_clip, s.clip_to_prev_clip.data(), sizeof(d.clip_to_prev_clip));
    std::memcpy(d.prev_clip_to_clip, s.prev_clip_to_clip.data(), sizeof(d.prev_clip_to_clip));
    Api()->frame_gen_capture_scene(backend_, &d);
}

void FrameGeneration::CaptureHudless(vk::Image color) {
    if (backend_ && color) {
        Api()->frame_gen_capture_hudless(
            backend_, reinterpret_cast<BineGpuVkImage>(static_cast<VkImage>(color)));
    }
}

void FrameGeneration::Interpolate(vk::Image color, VAddr display) {
    if (!backend_ || !color) return;
    SyncSettingsFromMenu();
    Api()->frame_gen_interpolate(backend_,
                                 reinterpret_cast<BineGpuVkImage>(static_cast<VkImage>(color)),
                                 display, !BbToggle::Disabled(1u << 30) ? 1 : 0);
}

u32 FrameGeneration::TakeOutputs(VAddr display, std::array<Output, MaxGenerated>& out) {
    if (!backend_) return 0u;
    std::array<BineFrameGenOutputDesc, MaxGenerated> raw{};
    for (auto& r : raw) {
        r.struct_size = sizeof(r);
        r.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    }
    const u32 n = Api()->frame_gen_take_outputs(backend_, display, raw.data(), MaxGenerated);
    for (u32 i = 0; i < n; ++i) {
        out[i] = Output{
            .image = vk::Image{reinterpret_cast<VkImage>(raw[i].image)},
            .view = vk::ImageView{reinterpret_cast<VkImageView>(raw[i].view)},
            .format = static_cast<vk::Format>(raw[i].format),
            .width = raw[i].width,
            .height = raw[i].height,
            .frame = raw[i].frame,
            .wait_semaphore = vk::Semaphore{reinterpret_cast<VkSemaphore>(raw[i].wait_semaphore)},
            .wait_value = raw[i].wait_value,
            .target = raw[i].target,
            .lut_view = vk::ImageView{reinterpret_cast<VkImageView>(raw[i].lut_view)},
            .lut_sampler = vk::Sampler{reinterpret_cast<VkSampler>(raw[i].lut_sampler)},
            .lut_layout = static_cast<vk::ImageLayout>(raw[i].lut_layout),
        };
    }
    return n;
}

void FrameGeneration::NoteDisplayLut(vk::ImageView view, vk::Sampler sampler,
                                     vk::ImageLayout layout) {
    if (backend_) {
        Api()->frame_gen_note_display_lut(
            backend_, reinterpret_cast<BineGpuVkImageView>(static_cast<VkImageView>(view)),
            reinterpret_cast<BineGpuVkSampler>(static_cast<VkSampler>(sampler)),
            static_cast<int32_t>(layout));
    }
}

namespace {
BineFrameGenOutputDesc PackFgOut(const FrameGeneration::Output& o) noexcept {
    BineFrameGenOutputDesc d{};
    d.struct_size = sizeof(d);
    d.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    d.image = reinterpret_cast<BineGpuVkImage>(static_cast<VkImage>(o.image));
    d.view = reinterpret_cast<BineGpuVkImageView>(static_cast<VkImageView>(o.view));
    d.wait_semaphore =
        reinterpret_cast<BineGpuVkSemaphore>(static_cast<VkSemaphore>(o.wait_semaphore));
    d.wait_value = o.wait_value;
    d.frame = o.frame;
    d.format = static_cast<uint32_t>(o.format);
    d.width = o.width;
    d.height = o.height;
    d.target = o.target;
    d.lut_view = reinterpret_cast<BineGpuVkImageView>(static_cast<VkImageView>(o.lut_view));
    d.lut_sampler = reinterpret_cast<BineGpuVkSampler>(static_cast<VkSampler>(o.lut_sampler));
    d.lut_layout = static_cast<int32_t>(o.lut_layout);
    return d;
}
} // namespace

void FrameGeneration::ApplyDisplayLut(const Output& output) {
    if (!backend_) return;
    const auto d = PackFgOut(output);
    Api()->frame_gen_apply_display_lut(backend_, &d);
}

void FrameGeneration::RecordDisplayLut(vk::CommandBuffer cmdbuf, const Output& output) {
    if (!backend_ || !cmdbuf) return;
    const auto d = PackFgOut(output);
    Api()->frame_gen_record_display_lut(
        backend_, static_cast<BineGpuVkCommandBuffer>(static_cast<VkCommandBuffer>(cmdbuf)), &d);
}

void FrameGeneration::ReleaseOutput(u32 target, u64 frame, vk::Semaphore semaphore, u64 value) {
    if (backend_) {
        Api()->frame_gen_release_output(
            backend_, target, frame,
            reinterpret_cast<BineGpuVkSemaphore>(static_cast<VkSemaphore>(semaphore)), value);
    }
}

// --- FrameDumper free helpers & TemporalUpscaler ------------------------------------------------

void DumpRaw(const Instance& instance, Scheduler& scheduler, vk::CommandBuffer cmdbuf,
             vk::Image image, u32 width, u32 height, u32 bytes_per_texel, int index,
             const char* name, const char* format) {
    const auto ops = MakeSyncOps(&scheduler);
    BineDumpImageDesc d{sizeof(d),
                        BINE_GPU_UPSCALE_ABI_VERSION,
                        reinterpret_cast<BineGpuVkImage>(static_cast<VkImage>(image)),
                        width,
                        height,
                        bytes_per_texel,
                        static_cast<uint32_t>(vk::ImageAspectFlagBits::eColor),
                        name,
                        format};
    Api()->dumper_dump_images(
        instance.RawAbiHandle(), &ops,
        static_cast<BineGpuVkCommandBuffer>(static_cast<VkCommandBuffer>(cmdbuf)), index, &d, 1);
}

void DumpPresented(const Instance& instance, Scheduler& scheduler, vk::CommandBuffer cmdbuf,
                   vk::Image image, u32 width, u32 height, vk::Format format, int index,
                   const char* name) {
    const bool bgra = format == vk::Format::eB8G8R8A8Unorm || format == vk::Format::eB8G8R8A8Srgb;
    DumpRaw(instance, scheduler, cmdbuf, image, width, height, 4, index, name,
            bgra ? "bgra" : "rgba");
}

void DumpFinalFrameIfDue(const Instance& instance, Scheduler& scheduler, vk::CommandBuffer cmdbuf,
                         vk::Image image, u32 width, u32 height, vk::Format format) {
    const auto ops = MakeSyncOps(&scheduler);
    Api()->dumper_dump_final_if_due(
        instance.RawAbiHandle(), &ops,
        static_cast<BineGpuVkCommandBuffer>(static_cast<VkCommandBuffer>(cmdbuf)),
        reinterpret_cast<BineGpuVkImage>(static_cast<VkImage>(image)), width, height,
        static_cast<uint32_t>(format), BbStats::gpu_frames.load(std::memory_order_relaxed));
}

TemporalUpscaler::TemporalUpscaler(const Instance& instance_, Scheduler& scheduler_,
                                   VideoCore::TextureCache& texture_cache_, Runtime& runtime_,
                                   CameraMotion& camera_motion_, SceneTargets& scene_targets_)
    : instance{instance_},
      scheduler{scheduler_},
      texture_cache{texture_cache_},
      runtime{runtime_},
      camera_motion{camera_motion_},
      scene_targets{scene_targets_} {
    BbSettings::ConfigureUpscalerSupport(instance.IsFsr4Int8Supported(),
                                         instance.IsFsr411Supported());
    frame_generation = std::make_unique<FrameGeneration>(instance, scheduler);
    {
        const Dlss* dlss = Dlss::Get();
        static std::string problem;
        problem = !dlss ? "the DLSS bridge and NVIDIA's DLSS library are not installed"
                        : dlss->Problem();
        BbSettings::ConfigureDlssSupport(dlss && dlss->Available(), problem.c_str());
    }
    const char* env = bb_env("BB_UPSCALER");
    enabled = !(env && std::strcmp(env, "none") == 0);
    if (const char* hash = bb_env("BB_UPSCALE_BEFORE_CS")) {
        trigger_hash = std::strtoull(hash, nullptr, 16);
    }
    if (const char* hash = bb_env("BB_UI_TRIGGER_VS")) {
        ui_trigger_vs = std::strtoull(hash, nullptr, 16);
    }
    if (const char* res = bb_env("BB_OUTPUT_RES")) {
        u32 w = 0, h = 0;
        if (std::sscanf(res, "%ux%u", &w, &h) == 2 && w && h) {
            target_width = w;
            target_height = h;
        }
    }
    scaled_session = bb_env("BB_RENDER_RES") && bb_env("BB_RENDER_RES")[0];
    render_width = 1920;
    render_height = 1080;
    if (const char* res = bb_env("BB_RENDER_RES")) {
        u32 w = 0, h = 0;
        if (std::sscanf(res, "%ux%u", &w, &h) == 2 && w && h) {
            render_width = w;
            render_height = h;
        }
    }
    native_width = render_width;
    native_height = render_height;
    if (const char* hyb = bb_env("BB_LIVE_HYBRID"); scaled_session && hyb && hyb[0] == '1') {
        hybrid = true;
        const auto& settings = BbSettings::Get();
        startup_preset = settings.startup_upscaler == BbSettings::UpscalerOff
                             ? BbSettings::NativeAA
                             : settings.startup_preset;
        scene_targets.SetNative({native_width, native_height});
    }
    BbSettings::Get().scene_proxies =
        scene_targets.DepthProxies() && !bb_env_off("BB_SCENE_PROXIES");

    const auto ops = MakeSyncOps(&scheduler);
    BineUpscalerConfig cfg{};
    cfg.struct_size = sizeof(cfg);
    cfg.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    cfg.target_width = target_width;
    cfg.target_height = target_height;
    cfg.render_width = render_width;
    cfg.render_height = render_height;
    cfg.scaled_session = scaled_session ? 1 : 0;
    cfg.hybrid = hybrid ? 1 : 0;
    cfg.fsr411_assets_dir = bb_env("BB_FSR411_DIR");
    backend_ = Api()->upscaler_create(instance.RawAbiHandle(), &ops, camera_motion.RawAbiHandle(),
                                      frame_generation->RawAbiHandle(), &cfg);
    if (backend_) {
        BbSettings::ConfigureFsrAmdSupport(Api()->upscaler_is_amd_available(backend_) != 0);
        SyncStatusFromBackend();
    }
    if (enabled && !instance.IsStorageImageWriteWithoutFormatEnabled()) {
        enabled = false;
    }
    SyncFastState();
}

TemporalUpscaler::~TemporalUpscaler() {
    if (backend_) Api()->upscaler_destroy(backend_);
}

void TemporalUpscaler::SyncStatusFromBackend() {
    if (!backend_) return;
    BineUpscalerStatusOut st{};
    st.struct_size = sizeof(st);
    st.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    if (!Api()->upscaler_get_status(backend_, &st)) return;
    failed = st.has_failed != 0;
    auto& s = BbSettings::Get();
    s.fsr4_models_available = st.fsr4_models_available;
    s.fsr_amd_models = st.fsr_amd_models;
    if (st.fsr4_problem) {
        const char* kept = nullptr;
        KeepStableString(st.fsr4_problem, kept);
        s.fsr4_problem = kept;
    } else {
        s.fsr4_problem = nullptr;
    }
    if (st.fsr4_model_active) {
        const char* kept = nullptr;
        KeepStableString(st.fsr4_model_active, kept);
        s.fsr4_model_active = kept;
    }
    if (st.fsr_amd_provider) {
        const char* kept = nullptr;
        KeepStableString(st.fsr_amd_provider, kept);
        s.fsr_amd_provider = kept;
    }
    if ((st.fsr4_failed || st.dlss_failed) && st.active_upscaler == BINE_UPSCALER_KIND_FSR3 &&
        s.upscaler.load() != BbSettings::UpscalerFsr3) {
        s.upscaler = BbSettings::UpscalerFsr3;
    }
}

bool TemporalUpscaler::ComputeActiveNow() const noexcept {
    const int upscaler = BbSettings::Get().upscaler.load(std::memory_order_relaxed);
    return enabled && !failed &&
           (upscaler == BbSettings::UpscalerFsr3 || BbSettings::IsFsr4(upscaler) ||
            upscaler == BbSettings::UpscalerTaa || upscaler == BbSettings::UpscalerFsr1 ||
            upscaler == BbSettings::UpscalerDlss) &&
           !BbToggle::Disabled(1u << 24);
}

void TemporalUpscaler::SyncFastState() noexcept {
    u64 word = u64(ui_phase) | (u64(display_redirect) << 1) | (u64(done_this_frame) << 2) |
               ((u64(ui_color.index) & 0x0FFFFFFFull) << 8) | (u64(ui_depth.index) << 36);
    if (enabled) word |= kFastEnabled;
    if (ComputeActiveNow()) word |= kFastActive;
    if (ProxiesOn() && scene_targets.Reduced()) word |= kFastProxiesReduced;
    fast_state_word_.store(word, std::memory_order_relaxed);
}

bool TemporalUpscaler::ReactiveOn() const {
    return BbSettings::Get().reactive && !BbToggle::Disabled(1u << 27) &&
           BbSettings::Get().upscaler != BbSettings::UpscalerDlss &&
           BbSettings::Get().upscaler != BbSettings::UpscalerTaa &&
           !BbSettings::IsSpatial(BbSettings::Get().upscaler);
}

void TemporalUpscaler::OnSceneColor(VideoCore::ImageId color) {
    scene_color = color;
    ui_redirect.OnSceneStart();
    scene_color_address.store(texture_cache.GetImage(color).info.guest_address,
                              std::memory_order_relaxed);
}

bool TemporalUpscaler::ProxiesOn() const {
    return !scaled_session || (hybrid && scene_targets.Reduced());
}

bool TemporalUpscaler::ReducedScene(const VideoCore::Image& color) const {
    return ProxiesOn() && scene_targets.Reduced() && scene_targets.EligibleScene(color);
}

std::array<u32, 2> TemporalUpscaler::SceneSize(u32 w, u32 h) const {
    if (ProxiesOn()) return {render_width, render_height};
    auto size = camera_motion.RenderSize();
    if (size[0] == 0 || size[1] == 0) size = {render_width, render_height};
    return {std::min(size[0], w), std::min(size[1], h)};
}

float TemporalUpscaler::SceneMipBias() const {
    const int upscaler = BbSettings::Get().upscaler;
    if (!Active() || upscaler == BbSettings::UpscalerTaa || BbSettings::IsSpatial(upscaler)) {
        return 0.0f;
    }
    static const float fsr_offset = [] {
        const char* env = bb_env("BB_SCENE_MIP_BIAS_OFFSET");
        return env && env[0] ? std::clamp(float(std::atof(env)), -4.0f, 0.0f) : -1.0f;
    }();
    const bool fsr = upscaler == BbSettings::UpscalerFsr3 || BbSettings::IsFsr4(upscaler);
    return Motion::UpscalerMipBias(BbSettings::Get().active_render_width.load(),
                                   Scaled() ? target_width : 1920u, fsr ? fsr_offset : 0.0f);
}

bool TemporalUpscaler::Scaled() const {
    return scaled_session || target_width != 1920 || target_height != 1080 ||
           BbSettings::IsSpatial(BbSettings::Get().upscaler);
}

void TemporalUpscaler::NoteReset(u32 why) {
    if (backend_) Api()->upscaler_note_reset(backend_, why);
}

bool TemporalUpscaler::OnFrameStart() {
    static const char* preset_file = bb_env("BB_PRESET_FILE");
    if (preset_file && ++preset_file_frames % 64 == 0) {
        if (FILE* f = std::fopen(preset_file, "r")) {
            int value = 0, output = -1, provider = -1, aspect = -1;
            const int fields = std::fscanf(f, "%d %d %d %d", &value, &output, &provider, &aspect);
            if (fields >= 1 && value >= 0 && value < BbSettings::PresetCount)
                BbSettings::Get().preset.store(value);
            if (fields == 4 && aspect >= 0 && aspect < BbSettings::AspectCount)
                BbSettings::Get().aspect.store(aspect);
            const auto outputs = BbSettings::Outputs(BbSettings::Get().aspect);
            if (fields >= 2 && output >= 0 && output < outputs.count)
                BbSettings::Get().output_res.store(BbSettings::PackSize(outputs.sizes[output]));
            if (fields >= 3 && provider >= 0 && provider < BbSettings::UpscalerCount)
                BbSettings::Get().upscaler.store(provider);
            std::fclose(f);
        }
    }
    const auto& settings = BbSettings::Get();
    const int preset = BbSettings::RenderPreset();
    if (applied_preset != preset || settings.upscaler == BbSettings::UpscalerOff) failed = false;
    if (backend_ && Api()->upscaler_consume_dispatch_failed(backend_)) failed = true;

    const bool active = ComputeActiveNow();
    const bool jitter_on = active && settings.jitter && !BbToggle::Disabled(1u << 25) &&
                           !BbSettings::IsSpatial(settings.upscaler);
    const int upscaler = settings.upscaler.load();
    auto output_size = BbSettings::CurrentOutput();
    if (!settings.scene_proxies.load(std::memory_order_relaxed) && startup_output != 0) {
        output_size = BbSettings::UnpackSize(startup_output);
    }
    if (!BineHost::CameraAspect() && output_size.width * 9 != output_size.height * 16) {
        if (output_size.width * 9 > output_size.height * 16)
            output_size.width = int(std::lround(output_size.height * 16 / 9.0 / 2)) * 2;
        else
            output_size.height = int(std::lround(output_size.width * 9 / 16.0 / 2)) * 2;
    }
    const u32 output = BbSettings::PackSize(output_size);
    const bool output_changed = (!scaled_session || hybrid) && applied_output != output;
    if (startup_output == 0) {
        startup_output = output;
        if (BbSettings::Get().startup_output.width == 0)
            BbSettings::Get().startup_output = output_size;
    }
    if (output_changed) {
        target_width = u32(output_size.width);
        target_height = u32(output_size.height);
        failed = false;
    }
    if (const float aspect = enabled ? float(target_width) / float(target_height) : 16.0f / 9.0f;
        aspect != applied_aspect) {
        applied_aspect = aspect;
        BbGuestHooks::SetDisplayAspect(aspect);
    }
    const bool changed = output_changed || applied_preset != preset || active != last_active ||
                         jitter_on != last_jitter || applied_upscaler != upscaler;
    const bool reset_fsr4 =
        applied_upscaler != upscaler || (output_changed && BbSettings::IsFsr4(upscaler));

    if (backend_) {
        BineUpscalerRuntimeParams p{};
        p.struct_size = sizeof(p);
        p.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
        p.upscaler = upscaler;
        p.preset = preset;
        p.anti_aliasing = settings.anti_aliasing.load(std::memory_order_relaxed);
        p.debug_view = settings.debug_view;
        p.fsr4_model = settings.fsr4_model.load();
        p.output_width = target_width;
        p.output_height = target_height;
        p.sharpness = settings.sharpness.load();
        p.reactive_scale = settings.reactive_scale;
        p.reactive_max = settings.reactive_max;
        p.reactive_threshold = settings.reactive_threshold;
        p.mip_bias_offset = -1.0f;
        static const bool linear_env = !bb_env_off("BB_FSR4_LINEAR");
        static const bool lean_env = !bb_env_off("BB_FSR4_LEAN");
        p.flags = (jitter_on ? BINE_UPSCALER_PARAM_JITTER_ON : 0u) |
                  (settings.sharpen ? BINE_UPSCALER_PARAM_SHARPEN_ON : 0u) |
                  ((settings.reactive && !BbToggle::Disabled(1u << 27))
                       ? BINE_UPSCALER_PARAM_REACTIVE_ON
                       : 0u) |
                  (settings.fsr4_auto_exposure ? BINE_UPSCALER_PARAM_FSR4_AUTO_EXPOSURE : 0u) |
                  (settings.fsr4_invert_jitter.load() ? BINE_UPSCALER_PARAM_FSR4_INVERT_JITTER
                                                      : 0u) |
                  ((linear_env && !BbToggle::Disabled(BbToggle::Fsr4EncodedInput))
                       ? BINE_UPSCALER_PARAM_FSR4_LINEAR
                       : 0u) |
                  (lean_env ? BINE_UPSCALER_PARAM_FSR4_LEAN : 0u) |
                  (bb_env_on("BB_FSR4_MOTION_Y_FLIP") ? BINE_UPSCALER_PARAM_FSR4_MOTION_Y_FLIP
                                                      : 0u) |
                  (BbToggle::Disabled(1u << 26) ? BINE_UPSCALER_PARAM_INVERT_FSR_JITTER : 0u) |
                  (BbToggle::Disabled(1u << 28) ? BINE_UPSCALER_PARAM_DEBUG_REACTIVE_FORCE : 0u);
        p.taa_flags =
            (bb_env("BB_TAA_DIAGNOSTICS")
                 ? u32(std::clamp(std::atoi(bb_env("BB_TAA_DIAGNOSTICS")), 1, 3))
                 : 0u) |
            (BbToggle::Disabled(BbToggle::TaaTonemapBlend) ? 1u << 8 : 0u) |
            (BbToggle::Disabled(BbToggle::TaaClip) ? 2u << 8 : 0u) |
            (BbToggle::Disabled(BbToggle::TaaVariance) ? 4u << 8 : 0u) |
            (BbToggle::Disabled(BbToggle::TaaFilter) ? 8u << 8 : 0u) |
            (BbToggle::Disabled(BbToggle::TaaKeepNearerHistory) ? 16u << 8 : 0u);
        Api()->upscaler_sync_params(backend_, &p, reset_fsr4 ? 1 : 0);
        SyncStatusFromBackend();
    }

    const auto scene_size = [&](SceneResolution::Size wanted) {
        const auto nat = scene_targets.Native();
        return BbSettings::Get().scene_proxies.load(std::memory_order_relaxed) || nat.width == 0
                   ? wanted
                   : nat;
    };
    if (!scaled_session) {
        scene_targets.SetSize(
            scene_size(SceneResolution::ForPreset(active ? preset : 0, {target_width, target_height})));
        render_width = scene_targets.Size().width;
        render_height = scene_targets.Size().height;
    } else if (hybrid) {
        const int wanted = active ? preset : 0;
        auto sc = SceneResolution::ForPreset(wanted, {target_width, target_height});
        const auto near_four_thirds = [](u32 nat, u32 pr) {
            return pr > 16 && std::abs(double(nat) / pr - 4.0 / 3.0) < 0.004;
        };
        if (near_four_thirds(native_width, sc.width)) sc.width -= 8;
        if (near_four_thirds(native_height, sc.height)) sc.height -= 8;
        static const bool upsize = !bb_env_off("BB_SCENE_UPSIZE");
        if (!upsize && (sc.width > native_width || sc.height > native_height)) {
            const double fit =
                std::min(double(native_width) / sc.width, double(native_height) / sc.height);
            sc.width = std::max(16u, u32(sc.width * fit) & ~1u);
            sc.height = std::max(16u, u32(sc.height * fit) & ~1u);
        }
        static const bool proxy_epoch_fix = !bb_env_off("BB_SCENE_PROXY_EPOCH_FIX");
        const bool near_native =
            proxy_epoch_fix &&
            std::abs(static_cast<int>(sc.width) - static_cast<int>(native_width)) <= 8 &&
            std::abs(static_cast<int>(sc.height) - static_cast<int>(native_height)) <= 8;
        const bool native_scene = (wanted == startup_preset && output == startup_output) ||
                                  (sc.width == native_width && sc.height == native_height) ||
                                  near_native;
        scene_targets.SetSize(native_scene ? SceneResolution::Size{native_width, native_height}
                                           : scene_size(sc));
        render_width = scene_targets.Size().width;
        render_height = scene_targets.Size().height;
    }
    if (!BbSettings::Get().scene_proxies.load(std::memory_order_relaxed) &&
        scene_targets.Reduced()) {
        scene_targets.SetSize(scene_targets.Native());
        render_width = scene_targets.Size().width;
        render_height = scene_targets.Size().height;
    }
    BbSettings::Get().active_render_width = Scaled() ? render_width : scene_targets.Size().width;
    BbSettings::Get().active_render_height = Scaled() ? render_height : scene_targets.Size().height;
    BbSettings::Get().frame_generation_restart =
        frame_generation && frame_generation->Wanted() && !Scaled();

    if (changed) {
        NoteReset(0);
        jitter_index = 0;
    } else if (!dispatched_last_frame) {
        NoteReset(1);
    }
    applied_preset = preset;
    applied_output = output;
    applied_upscaler = upscaler;
    last_active = active;
    last_jitter = jitter_on;
    dispatched_last_frame = false;
    if (ui_trace_on) ui_trace.clear();

    static const bool keep_display_redirect = !bb_env_off("BB_UI_KEEP_DISPLAY_REDIRECT");
    display_redirect = ui_redirect.OnFrameStart(keep_display_redirect, ui_phase, Scaled(),
                                                output_changed, static_cast<bool>(ui_image_handle_));
    ui_phase = false;
    done_this_frame = false;
    hdr_upscaled_this_frame = false;
    smaa_done = false;
    ldr_target = {};
    scene_color = {};
    SyncFastState();
    if (!jitter_on) {
        jitter = {};
        return changed;
    }
    const auto halton = [](u32 idx, u32 base) {
        float f = 1.0f, r = 0.0f;
        for (u32 i = idx; i > 0; i /= base) {
            f /= float(base);
            r += f * float(i % base);
        }
        return r;
    };
    const u32 phases = Scaled() ? Motion::JitterPhases(render_width, target_width)
                                : Motion::JitterPhases(scene_targets.Size().width, 1920);
    jitter_index = jitter_index % phases + 1;
    jitter = {halton(jitter_index, 2) - 0.5f, halton(jitter_index, 3) - 0.5f};
    return changed;
}

void TemporalUpscaler::OnDisplayPassEnd() noexcept {
    if (display_redirect) {
        display_redirect = false;
        SyncFastState();
    }
}

bool TemporalUpscaler::CanRunHdrBeforePost() const noexcept {
    const int up = BbSettings::Get().upscaler.load(std::memory_order_relaxed);
    if (BbSettings::IsSpatial(up)) return false;
    if (!Scaled()) return true;
    if (!ProxiesOn() || !scene_targets.Reduced() || !scene_color) return false;
    const auto& color = texture_cache.GetImage(scene_color);
    return color.info.size.width >= target_width && color.info.size.width < target_width + 8 &&
           color.info.size.height >= target_height && color.info.size.height < target_height + 8;
}

vk::ImageView TemporalUpscaler::CachedView(const VideoCore::Image& image, vk::Format format,
                                           vk::ImageAspectFlags aspect) {
    if (!backend_) return vk::ImageView{};
    return vk::ImageView{reinterpret_cast<VkImageView>(Api()->upscaler_cached_view(
        backend_, reinterpret_cast<BineGpuVkImage>(static_cast<VkImage>(image.GetImage())),
        image.image_uid, static_cast<uint32_t>(format), static_cast<uint32_t>(aspect)))};
}

void TemporalUpscaler::OnBlendedSceneDraw() {
    if (!backend_ || !scene_color || !Active() || !ReactiveOn()) return;
    auto& color = texture_cache.GetImage(scene_color);
    const bool reduced = ReducedScene(color);
    const u32 ow = color.info.size.width, oh = color.info.size.height;
    const auto scene = Scaled() ? SceneSize(ow, oh) : std::array<u32, 2>{ow, oh};
    const u32 w = reduced ? scene_targets.Size().width : scene[0];
    const u32 h = reduced ? scene_targets.Size().height : scene[1];
    if (color.info.pixel_format != vk::Format::eR16G16B16A16Sfloat ||
        !(color.usage_flags & vk::ImageUsageFlagBits::eTransferSrc)) {
        return;
    }
    vk::Image source = color.GetImage();
    vk::ImageLayout source_layout = vk::ImageLayout::eTransferSrcOptimal;
    if (reduced) {
        VideoCore::ImageViewInfo ci;
        ci.format = color.info.pixel_format;
        const auto proxy = scene_targets.Read(scene_color, ci, vk::PipelineStageFlagBits2::eCopy,
                                               vk::AccessFlagBits2::eTransferRead);
        if (!proxy.image) return;
        source = proxy.image;
        source_layout = proxy.layout;
    } else {
        runtime.Transit(&color, vk::ImageLayout::eTransferSrcOptimal,
                        vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferRead);
        runtime.FlushBarriers();
    }
    const bool hdr_path = CanRunHdrBeforePost();
    Api()->upscaler_record_opaque_snapshot(
        backend_, w, h, hdr_path ? ow : (Scaled() ? target_width : ow),
        hdr_path ? oh : (Scaled() ? target_height : oh), hdr_path ? 1 : 0,
        reinterpret_cast<BineGpuVkImage>(static_cast<VkImage>(source)),
        static_cast<int32_t>(source_layout));
    SyncStatusFromBackend();
}

void TemporalUpscaler::OnSceneComposite() {
    if (!backend_ || !scene_color || failed || !ReactiveOn()) return;
    auto& color = texture_cache.GetImage(scene_color);
    const bool reduced = ReducedScene(color);
    const auto scene = Scaled() ? SceneSize(color.info.size.width, color.info.size.height)
                                : std::array<u32, 2>{color.info.size.width, color.info.size.height};
    const u32 w = reduced ? scene_targets.Size().width : scene[0];
    const u32 h = reduced ? scene_targets.Size().height : scene[1];
    if (reduced) {
        VideoCore::ImageViewInfo ci;
        ci.format = color.info.pixel_format;
        const auto proxy = scene_targets.Read(scene_color, ci);
        Api()->upscaler_record_scene_composite(
            backend_, w, h, nullptr,
            reinterpret_cast<BineGpuVkImageView>(static_cast<VkImageView>(proxy.view)));
        return;
    }
    const bool need_mutable =
        V2Ready::DccBarrierFixEnabled() &&
        color.info.pixel_format != vk::Format::eR16G16B16A16Sfloat;
    if (!(color.usage_flags & vk::ImageUsageFlagBits::eStorage) || need_mutable) {
        runtime.EnsureBackingUsage(&color, vk::ImageUsageFlagBits::eStorage, need_mutable);
        if (!(color.usage_flags & vk::ImageUsageFlagBits::eStorage)) return;
    }
    runtime.Transit(&color, vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eComputeShader,
                    vk::AccessFlagBits2::eShaderRead);
    runtime.FlushBarriers();
    Api()->upscaler_record_scene_composite(
        backend_, w, h, reinterpret_cast<BineGpuVkImage>(static_cast<VkImage>(color.GetImage())),
        nullptr);
}

void TemporalUpscaler::OnDispatch(u64 cs_hash) {
    if (cs_hash != trigger_hash || done_this_frame || failed || !CanRunHdrBeforePost()) return;
    const bool was_raster_scaling = RasterScaling();
    done_this_frame = true;
    SyncFastState();
    if (!scene_color || !camera_motion.Ready() || !ComputeActiveNow()) {
        if (Scaled()) {
            done_this_frame = false;
            SyncFastState();
        } else if (was_raster_scaling) {
            GameVkDirect::InvalidateScenePassEnv();
        }
        NoteReset(!scene_color ? 2 : !camera_motion.Ready() ? 3 : 4);
        return;
    }
    Run();
    if (Scaled() && !hdr_upscaled_this_frame) {
        done_this_frame = false;
    } else if (was_raster_scaling) {
        GameVkDirect::InvalidateScenePassEnv();
    }
    SyncFastState();
}

void TemporalUpscaler::Run() {
    if (!backend_) return;
    auto& color = texture_cache.GetImage(scene_color);
    auto& depth = texture_cache.GetImage(camera_motion.Depth());
    const u32 ow = color.info.size.width, oh = color.info.size.height;
    const bool reduced = ReducedScene(color) && scene_targets.EligibleScene(depth);
    const u32 w = reduced ? scene_targets.Size().width : ow;
    const u32 h = reduced ? scene_targets.Size().height : oh;
    if (color.info.pixel_format != vk::Format::eR16G16B16A16Sfloat || depth.info.size.width != ow ||
        depth.info.size.height != oh) {
        return;
    }
    if (!(color.usage_flags & vk::ImageUsageFlagBits::eStorage)) {
        runtime.EnsureBackingUsage(&color, vk::ImageUsageFlagBits::eStorage);
        if (!(color.usage_flags & vk::ImageUsageFlagBits::eStorage)) return;
    }
    scheduler.EndRendering();
    const auto color_view =
        CachedView(color, vk::Format::eR16G16B16A16Sfloat, vk::ImageAspectFlagBits::eColor);
    vk::Image in_c = color.GetImage(), in_d = depth.GetImage();
    vk::ImageView in_cv = color_view, in_dv{};
    if (reduced) {
        // The HDR merge preserves guest alpha. Resolve before Read restores the proxy
        // to the compute layout, then let the native write invalidate the proxy.
        scene_targets.NativeAccess(color, vk::AccessFlagBits2::eMemoryRead);
        VideoCore::ImageViewInfo ci;
        ci.format = color.info.pixel_format;
        const auto c = scene_targets.Read(scene_color, ci);
        ci.format = depth.info.pixel_format;
        const auto d = scene_targets.Read(camera_motion.Depth(), ci);
        if (!c.image || !c.view || !d.image || !d.view) return;
        in_c = c.image;
        in_d = d.image;
        in_cv = c.view;
        in_dv = d.view;
        runtime.Transit(&color, vk::ImageLayout::eGeneral,
                        vk::PipelineStageFlagBits2::eComputeShader,
                        vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite);
        runtime.FlushBarriers();
    } else {
        in_dv = CachedView(depth, depth.info.pixel_format, vk::ImageAspectFlagBits::eDepth);
        runtime.Transit(&depth, vk::ImageLayout::eGeneral,
                        vk::PipelineStageFlagBits2::eComputeShader,
                        vk::AccessFlagBits2::eShaderRead);
        runtime.Transit(&color, vk::ImageLayout::eGeneral,
                        vk::PipelineStageFlagBits2::eComputeShader,
                        vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite);
        runtime.FlushBarriers();
    }
    camera_motion.CommitForUpscaler();
    BineUpscalerHdrRunDesc hd{};
    hd.struct_size = sizeof(hd);
    hd.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    hd.scene_color = MakeImgDesc(color.GetImage(), color_view, color.info.pixel_format,
                                 vk::ImageAspectFlagBits::eColor, color.usage_flags,
                                 vk::ImageLayout::eGeneral, ow, oh);
    hd.input_color = MakeImgDesc(in_c, in_cv, color.info.pixel_format,
                                 vk::ImageAspectFlagBits::eColor, color.usage_flags,
                                 vk::ImageLayout::eGeneral, w, h);
    hd.input_depth = MakeImgDesc(in_d, in_dv, depth.info.pixel_format,
                                 vk::ImageAspectFlagBits::eDepth, depth.usage_flags,
                                 vk::ImageLayout::eGeneral, w, h);
    vk::Image obj_motion_img{};
    vk::ImageView obj_motion_view{};
    camera_motion.PrepareObjectMotion(w, h, obj_motion_img, obj_motion_view);
    hd.object_motion_image =
        reinterpret_cast<BineGpuVkImage>(static_cast<VkImage>(obj_motion_img));
    hd.object_motion_view =
        reinterpret_cast<BineGpuVkImageView>(static_cast<VkImageView>(obj_motion_view));
    hd.render_width = w;
    hd.render_height = h;
    hd.output_width = ow;
    hd.output_height = oh;
    hd.gpu_frame_number = BbStats::gpu_frames.load(std::memory_order_relaxed);

    const auto cur_cam = camera_motion.CurrentPoseAbi();
    const auto prev_cam = camera_motion.PreviousPoseAbi();
    const auto prev_j = camera_motion.PreviousJitter();
    if (Api()->upscaler_run_hdr(backend_, &hd, &cur_cam, &prev_cam, jitter.data(), prev_j.data(),
                                camera_motion.CameraCut() ? 1 : 0)) {
        dispatched_last_frame = true;
        hdr_upscaled_this_frame = true;
        if (reduced) {
            scene_targets.ResolveAll();
        }
        V2Ready::NoteImageModified(scene_color);
    }
    SyncStatusFromBackend();
}

void TemporalUpscaler::RunScaled() {
    if (!backend_) return;
    auto& color = texture_cache.GetImage(ldr_target);
    auto& depth = texture_cache.GetImage(camera_motion.Depth());
    const u32 iw = color.info.size.width, ih = color.info.size.height;
    const auto [w, h] = SceneSize(iw, ih);
    const u32 ow = target_width, oh = target_height;
    if (depth.info.size.width != iw || depth.info.size.height != ih || w > ow || h > oh) return;

    const bool depth_blit_ok = Api()->upscaler_depth_blit_supported(backend_) != 0;
    if (depth_blit_ok) {
        runtime.Transit(&depth, vk::ImageLayout::eTransferSrcOptimal,
                        vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferRead);
        runtime.FlushBarriers();
    }
    vk::Image depth_image = depth.GetImage(), color_image = color.GetImage();
    vk::ImageView depth_view{}, color_view{};
    auto depth_usage = depth.usage_flags;
    auto color_usage = color.usage_flags;
    u32 source_width = iw, source_height = ih;
    if (ProxiesOn()) {
        VideoCore::ImageViewInfo ci, di;
        ci.format = color.info.pixel_format;
        di.format = depth.info.pixel_format;
        const auto cp = scene_targets.Read(ldr_target, ci);
        const auto dp = scene_targets.Read(camera_motion.Depth(), di);
        if (!cp.image || !cp.view || !dp.image || !dp.view) return;
        color_image = cp.image;
        color_view = cp.view;
        color_usage = cp.usage;
        depth_image = dp.image;
        depth_view = dp.view;
        depth_usage = dp.usage;
        source_width = w;
        source_height = h;
    } else {
        depth_view = CachedView(depth, depth.info.pixel_format, vk::ImageAspectFlagBits::eDepth);
        color_view = CachedView(color, color.info.pixel_format, vk::ImageAspectFlagBits::eColor);
        runtime.Transit(&depth, vk::ImageLayout::eGeneral,
                        vk::PipelineStageFlagBits2::eComputeShader,
                        vk::AccessFlagBits2::eShaderRead);
        // The FSR bridge imports GENERIC_READ as GENERAL and tracks layout from there.
        runtime.Transit(&color, vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eComputeShader,
                        vk::AccessFlagBits2::eShaderRead);
        runtime.FlushBarriers();
    }

    camera_motion.CommitForUpscaler();
    BineUpscalerScaledRunDesc sd{};
    sd.struct_size = sizeof(sd);
    sd.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    sd.input_color = MakeImgDesc(color_image, color_view, color.info.pixel_format,
                                 vk::ImageAspectFlagBits::eColor, color_usage,
                                 vk::ImageLayout::eGeneral, source_width, source_height);
    sd.input_depth = MakeImgDesc(depth_image, depth_view, depth.info.pixel_format,
                                 vk::ImageAspectFlagBits::eDepth, depth_usage,
                                 vk::ImageLayout::eGeneral, source_width, source_height);
    sd.scene_depth_for_ui = MakeImgDesc(depth.GetImage(), {}, depth.info.pixel_format,
                                        vk::ImageAspectFlagBits::eDepth, depth.usage_flags,
                                        vk::ImageLayout::eTransferSrcOptimal, iw, ih);
    vk::Image obj_motion_img{};
    vk::ImageView obj_motion_view{};
    camera_motion.PrepareObjectMotion(w, h, obj_motion_img, obj_motion_view);
    sd.object_motion_image =
        reinterpret_cast<BineGpuVkImage>(static_cast<VkImage>(obj_motion_img));
    sd.object_motion_view =
        reinterpret_cast<BineGpuVkImageView>(static_cast<VkImageView>(obj_motion_view));
    sd.scene_width = w;
    sd.scene_height = h;
    sd.source_width = source_width;
    sd.source_height = source_height;
    sd.output_width = ow;
    sd.output_height = oh;
    sd.ui_color_format = static_cast<uint32_t>(color.info.pixel_format);
    sd.ui_depth_format = static_cast<uint32_t>(depth.info.pixel_format);
    sd.gpu_frame_number = BbStats::gpu_frames.load(std::memory_order_relaxed);

    const auto cur_cam = camera_motion.CurrentPoseAbi();
    const auto prev_cam = camera_motion.PreviousPoseAbi();
    const auto prev_j = camera_motion.PreviousJitter();
    BineGpuVkImage raw_ui = nullptr;
    const bool ok = Api()->upscaler_run_scaled(
                        backend_, &sd, &cur_cam, &prev_cam, jitter.data(), prev_j.data(),
                        camera_motion.CameraCut() ? 1 : 0, &raw_ui) != 0;
    done_this_frame = true;
    if (ok) {
        dispatched_last_frame = true;
        ui_phase = true;
        ui_redirect.OnUiPhase();
        hudless_taken = false;
        ui_color = ldr_target;
        ui_depth = camera_motion.Depth();
        ui_width = ow;
        ui_height = oh;
        ui_format = color.info.pixel_format;
        ui_image_handle_ = vk::Image{reinterpret_cast<VkImage>(raw_ui)};
    }
    SyncStatusFromBackend();
    SyncFastState();
}

bool TemporalUpscaler::SmaaWanted() const {
    return BbSettings::Get().anti_aliasing.load(std::memory_order_relaxed) == BbSettings::AaSmaa &&
           !Active() && camera_motion.Ready();
}

vk::Image TemporalUpscaler::RunSmaa(VideoCore::ImageId color_id, bool proxy) {
    if (!backend_) return vk::Image{};
    auto& color = texture_cache.GetImage(color_id);
    if (color.info.pixel_format != vk::Format::eR8G8B8A8Unorm ||
        !(color.usage_flags & vk::ImageUsageFlagBits::eSampled)) {
        return vk::Image{};
    }
    vk::ImageView view;
    vk::ImageLayout layout = vk::ImageLayout::eGeneral;
    u32 w = color.info.size.width, h = color.info.size.height;
    if (proxy) {
        VideoCore::ImageViewInfo info;
        info.format = color.info.pixel_format;
        const auto t = scene_targets.Read(color_id, info);
        view = t.view;
        layout = t.layout;
        w = render_width;
        h = render_height;
    } else {
        view = CachedView(color, vk::Format::eR8G8B8A8Unorm, vk::ImageAspectFlagBits::eColor);
        runtime.Transit(&color, vk::ImageLayout::eGeneral,
                        vk::PipelineStageFlagBits2::eComputeShader,
                        vk::AccessFlagBits2::eShaderRead);
        runtime.FlushBarriers();
    }
    return vk::Image{reinterpret_cast<VkImage>(Api()->upscaler_run_smaa(
        backend_, reinterpret_cast<BineGpuVkImageView>(static_cast<VkImageView>(view)),
        static_cast<int32_t>(layout), w, h))};
}

void TemporalUpscaler::PrepareUiDepth(VideoCore::ImageId depth_id) {
    if (!backend_) return;
    const auto depth_fmt = depth_id ? texture_cache.GetImage(depth_id).info.pixel_format
                                    : vk::Format::eD32SfloatS8Uint;
    BineUpscaleImageDesc dsrc{};
    const BineUpscaleImageDesc* dptr = nullptr;
    if (depth_id && Api()->upscaler_depth_blit_supported(backend_)) {
        auto& dimg = texture_cache.GetImage(depth_id);
        runtime.Transit(&dimg, vk::ImageLayout::eTransferSrcOptimal,
                        vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferRead);
        runtime.FlushBarriers();
        dsrc = MakeImgDesc(dimg.GetImage(), {}, dimg.info.pixel_format,
                           vk::ImageAspectFlagBits::eDepth, dimg.usage_flags,
                           vk::ImageLayout::eTransferSrcOptimal, dimg.info.size.width,
                           dimg.info.size.height);
        dptr = &dsrc;
    }
    Api()->upscaler_prepare_ui_depth(backend_, ui_width, ui_height,
                                     static_cast<uint32_t>(ui_format),
                                     static_cast<uint32_t>(depth_fmt), dptr);
}

void TemporalUpscaler::RunUiOnly(VideoCore::ImageId color_id, VideoCore::ImageId depth_id) {
    if (!backend_) return;
    auto& color = texture_cache.GetImage(color_id);
    static const bool keep_display_redirect = !bb_env_off("BB_UI_KEEP_DISPLAY_REDIRECT");
    const bool ui_res_match = ui_image_handle_ && ui_width == target_width &&
                              ui_height == target_height && ui_format == color.info.pixel_format;
    if (ui_redirect.CanPreserveUiImage(keep_display_redirect, color_id == ui_color,
                                         static_cast<bool>(camera_motion.Depth()), ui_res_match)) {
        if (depth_id) {
            PrepareUiDepth(depth_id);
        }
        done_this_frame = ui_phase = true;
        ui_redirect.OnUiPhase();
        ui_depth = depth_id;
        SyncFastState();
        return;
    }
    const auto depth_format = depth_id ? texture_cache.GetImage(depth_id).info.pixel_format
                                       : vk::Format::eD32SfloatS8Uint;
    BineUpscalerUiOnlyDesc ud{};
    ud.struct_size = sizeof(ud);
    ud.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    ud.output_width = target_width;
    ud.output_height = target_height;
    ud.ui_color_format = static_cast<uint32_t>(color.info.pixel_format);
    ud.ui_depth_format = static_cast<uint32_t>(depth_format);
    ud.has_scene_depth = camera_motion.Depth() ? 1 : 0;

    if (depth_id && Api()->upscaler_depth_blit_supported(backend_)) {
        auto& dimg = texture_cache.GetImage(depth_id);
        runtime.Transit(&dimg, vk::ImageLayout::eTransferSrcOptimal,
                        vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferRead);
        runtime.FlushBarriers();
        ud.scene_depth_for_ui = MakeImgDesc(
            dimg.GetImage(), {}, dimg.info.pixel_format, vk::ImageAspectFlagBits::eDepth,
            dimg.usage_flags, vk::ImageLayout::eTransferSrcOptimal, dimg.info.size.width,
            dimg.info.size.height);
    }

    const bool proxy_scene = !hdr_upscaled_this_frame && ProxiesOn() && camera_motion.Depth() &&
                             scene_targets.Reduced() && scene_targets.EligibleScene(color);
    const vk::Image smoothed =
        (color_id == ldr_target && SmaaWanted()) ? RunSmaa(color_id, proxy_scene) : vk::Image{};
    if (smoothed) {
        ud.source_color = MakeImgDesc(
            smoothed, {}, color.info.pixel_format, vk::ImageAspectFlagBits::eColor, {},
            vk::ImageLayout::eGeneral, proxy_scene ? render_width : color.info.size.width,
            proxy_scene ? render_height : color.info.size.height);
    } else if (proxy_scene) {
        VideoCore::ImageViewInfo vi;
        vi.format = color.info.pixel_format;
        const auto pr = scene_targets.Read(color_id, vi, vk::PipelineStageFlagBits2::eTransfer,
                                           vk::AccessFlagBits2::eTransferRead);
        ud.source_color = MakeImgDesc(pr.image, pr.view, color.info.pixel_format,
                                      vk::ImageAspectFlagBits::eColor, pr.usage, pr.layout,
                                      render_width, render_height);
    } else {
        runtime.Transit(&color, vk::ImageLayout::eTransferSrcOptimal,
                        vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferRead);
        runtime.FlushBarriers();
        ud.source_color =
            MakeImgDesc(color.GetImage(), {}, color.info.pixel_format,
                        vk::ImageAspectFlagBits::eColor, color.usage_flags,
                        vk::ImageLayout::eTransferSrcOptimal, color.info.size.width,
                        color.info.size.height);
    }
    Api()->upscaler_run_ui_only(backend_, &ud);
    done_this_frame = ui_phase = true;
    ui_redirect.OnUiPhase();
    ui_color = color_id;
    ui_depth = depth_id;
    ui_width = target_width;
    ui_height = target_height;
    ui_format = color.info.pixel_format;
    BineGpuVkImage raw_ui = nullptr;
    const uint32_t swz[4] = {0, 0, 0, 0};
    Api()->upscaler_acquire_ui_color_view(backend_, static_cast<uint32_t>(ui_format), swz, 0,
                                          &raw_ui);
    ui_image_handle_ = vk::Image{reinterpret_cast<VkImage>(raw_ui)};
    SyncFastState();
}

void TemporalUpscaler::OnColorTarget(VideoCore::ImageId color) {
    if (ui_phase || !camera_motion.Depth()) return;
    const auto& image = texture_cache.GetImage(color);
    const auto& depth = texture_cache.GetImage(camera_motion.Depth());
    if (image.info.pixel_format == vk::Format::eR8G8B8A8Unorm &&
        image.info.size.width == depth.info.size.width &&
        image.info.size.height == depth.info.size.height) {
        ldr_target = color;
    }
}

bool TemporalUpscaler::UiPhaseCandidate(u64 vs_hash, bool native_viewport) const {
    if (!Scaled()) return vs_hash == ui_trigger_vs;
    if (ui_phase) return false;
    return vs_hash == ui_trigger_vs || UiComposition::MovieShader(vs_hash) || native_viewport;
}

void TemporalUpscaler::OnDraw(u64 vs_hash, VideoCore::ImageId color, VideoCore::ImageId depth,
                              bool native_viewport) {
    if (!Scaled() && vs_hash == ui_trigger_vs) {
        if (!smaa_done && ldr_target && (!color || color == ldr_target) && SmaaWanted()) {
            if (const vk::Image smoothed = RunSmaa(ldr_target)) {
                auto& image = texture_cache.GetImage(ldr_target);
                runtime.Transit(&image, vk::ImageLayout::eTransferDstOptimal,
                                vk::PipelineStageFlagBits2::eCopy,
                                vk::AccessFlagBits2::eTransferWrite);
                runtime.FlushBarriers();
                const auto region =
                    UpscaleVk::MakeCopy2D(image.info.size.width, image.info.size.height);
                scheduler.Record(
                    [smoothed, target = image.GetImage(), region](vk::CommandBuffer cmd) {
                        cmd.copyImage(smoothed, vk::ImageLayout::eGeneral, target,
                                      vk::ImageLayout::eTransferDstOptimal, region);
                    });
            }
        }
        smaa_done = true;
        done_this_frame = true;
        SyncFastState();
    }
    if (ui_phase && !color && depth && depth != ui_depth && ui_color) {
        const auto& depth_image = texture_cache.GetImage(depth);
        const auto& ui_target = texture_cache.GetImage(ui_color);
        if (depth_image.info.size.width == ui_target.info.size.width &&
            depth_image.info.size.height == ui_target.info.size.height) {
            PrepareUiDepth(depth);
            ui_depth = depth;
            SyncFastState();
        }
        return;
    }
    if (!Scaled() || !color) return;
    if (ui_phase) {
        if (color == ui_color && depth && depth != ui_depth) {
            PrepareUiDepth(depth);
            ui_depth = depth;
            SyncFastState();
        }
        return;
    }
    const auto& image = texture_cache.GetImage(color);
    const bool movie = vs_hash == ui_trigger_vs || UiComposition::MovieShader(vs_hash) ||
                       (scaled_session && native_viewport);
    const bool ui_draw =
        movie &&
        (image.info.pixel_format == vk::Format::eR8G8B8A8Unorm ||
         image.info.pixel_format == vk::Format::eR8G8B8A8Srgb) &&
        RenderTarget(image.info.size.width, image.info.size.height) &&
        !FrameCapture::IsDisplayBuffer(image.info.guest_address);
    switch (UiComposition::Choose(Scaled(), ui_draw, camera_motion.Ready() && ldr_target == color,
                                  Active() && !failed && !hdr_upscaled_this_frame)) {
    case UiComposition::Background::None:
        return;
    case UiComposition::Background::Temporal:
        RunScaled();
        if (ui_phase) {
            if (on_upscaled && ui_image_handle_) {
                on_upscaled(ui_image_handle_, ui_width, ui_height);
            }
            return;
        }
        [[fallthrough]];
    case UiComposition::Background::Copy:
        if ((!Active() || hdr_upscaled_this_frame) && camera_motion.Ready() && ldr_target &&
            ldr_target != color) {
            return;
        }
        RunUiOnly(color, depth);
        return;
    }
}

bool TemporalUpscaler::RedirectColor(VideoCore::ImageId color,
                                     const VideoCore::ImageViewInfo& view_info, Target& target) {
    if (!backend_) return false;
    if (ui_phase && color == ui_color) {
        const uint32_t swz[4] = {0, 0, 0, 0};
        BineGpuVkImage raw_ui = nullptr;
        const auto raw_v = Api()->upscaler_acquire_ui_color_view(
            backend_, static_cast<uint32_t>(view_info.format), swz, 0, &raw_ui);
        ui_image_handle_ = vk::Image{reinterpret_cast<VkImage>(raw_ui)};
        if (!hudless_taken && ui_image_handle_) {
            hudless_taken = true;
            if (frame_generation) frame_generation->CaptureHudless(ui_image_handle_);
        }
        target = {vk::ImageView{reinterpret_cast<VkImageView>(raw_v)}, vk::ImageLayout::eGeneral,
                  ui_width, ui_height, true};
        return static_cast<bool>(target.view);
    }
    const auto& image = texture_cache.GetImage(color);
    const VAddr address = image.info.guest_address;
    if (!FrameCapture::IsDisplayBuffer(address)) {
        display_redirect = false;
        ui_redirect.OnNonDisplayTarget(color == ui_color);
        SyncFastState();
        return false;
    }
    const auto raw_v = Api()->upscaler_acquire_display_view(
        backend_, address, static_cast<uint32_t>(image.info.pixel_format),
        static_cast<uint32_t>(view_info.format), ui_width, ui_height, display_redirect ? 1 : 0);
    if (!display_redirect || !raw_v) return false;
    target = {vk::ImageView{reinterpret_cast<VkImageView>(raw_v)}, vk::ImageLayout::eGeneral,
              ui_width, ui_height, false};
    return true;
}

bool TemporalUpscaler::RedirectDepth(VideoCore::ImageId depth, Target& target) {
    if (!backend_ || !ui_phase || depth != ui_depth) return false;
    const auto raw_v = Api()->upscaler_get_ui_depth_view(backend_);
    if (!raw_v) return false;
    target = {vk::ImageView{reinterpret_cast<VkImageView>(raw_v)}, vk::ImageLayout::eGeneral,
              ui_width, ui_height, true};
    return true;
}

bool TemporalUpscaler::IsUiColorAddress(VAddr address) const {
    return ui_color && texture_cache.GetImage(ui_color).info.guest_address == address;
}

bool TemporalUpscaler::RedirectSampled(VideoCore::ImageId image,
                                       const VideoCore::ImageViewInfo& info, vk::ImageView& view,
                                       vk::ImageLayout& layout) {
    if (!backend_ || !display_redirect || image != ui_color) return false;
    const uint32_t swz[4] = {static_cast<uint32_t>(info.mapping.r),
                             static_cast<uint32_t>(info.mapping.g),
                             static_cast<uint32_t>(info.mapping.b),
                             static_cast<uint32_t>(info.mapping.a)};
    BineGpuVkImage raw_ui = nullptr;
    const auto raw_v = Api()->upscaler_acquire_ui_color_view(
        backend_, static_cast<uint32_t>(info.format), swz, 1, &raw_ui);
    if (!raw_v) return false;
    view = vk::ImageView{reinterpret_cast<VkImageView>(raw_v)};
    layout = vk::ImageLayout::eGeneral;
    return true;
}

void TemporalUpscaler::OnDisplayPassStart(VAddr address) {
    static u64 last_cleanup_frame = 0;
    const u64 current_frame = BbStats::frame_number.load(std::memory_order_relaxed);
    if (current_frame - last_cleanup_frame >= 60) {
        scene_targets.CleanupStaleEntries();
        last_cleanup_frame = current_frame;
    }
    static const bool finish_without_ui = !bb_env_off("BB_SCENE_WITHOUT_UI");
    if (finish_without_ui && Scaled() && !ui_phase && ldr_target && camera_motion.Ready()) {
        if (Active() && !failed && !hdr_upscaled_this_frame) RunScaled();
        if (!ui_phase) RunUiOnly(ldr_target, camera_motion.Depth());
    }
    if (frame_generation && ui_phase && ui_image_handle_) {
        pending_interpolation = ui_image_handle_;
        pending_display = address;
    }
}

bool TemporalUpscaler::FrameGenerationWanted() const {
    return frame_generation && frame_generation->Wanted();
}

void TemporalUpscaler::RunPendingInterpolation() {
    const vk::Image image = pending_interpolation;
    pending_interpolation = vk::Image{};
    if (image && frame_generation) {
        frame_generation->Interpolate(image, pending_display);
    }
}

bool TemporalUpscaler::DisplayOverride(VAddr address, Display& display) {
    if (backend_) {
        BineGpuVkImage img = nullptr;
        uint32_t fmt = 0, w = 0, h = 0;
        if (Api()->upscaler_get_display_override(backend_, address, &img, &fmt, &w, &h)) {
            display = {vk::Image{reinterpret_cast<VkImage>(img)}, static_cast<vk::Format>(fmt), w,
                       h};
            if (PresentDumpDue()) {
                DumpPresented(display.image, display.width, display.height, display.format);
            }
            return true;
        }
    }
    return display_override && display_override(address, display);
}

bool TemporalUpscaler::PresentDumpDue() {
    static const char* dump = bb_env("BB_PRESENT_DUMP_TRIGGER");
    static const int dump_count = [] {
        const char* env = bb_env("BB_PRESENT_DUMP_COUNT");
        return env ? std::max(1, std::atoi(env)) : 1;
    }();
    if (dump && present_dump_remaining == 0 && std::remove(dump) == 0) {
        present_dump_remaining = dump_count;
    }
    if (present_dump_remaining == 0) return false;
    --present_dump_remaining;
    return true;
}

void TemporalUpscaler::DumpPresented(vk::Image image, u32 width, u32 height, vk::Format format) {
    scheduler.EndRendering();
    Vulkan::DumpPresented(instance, scheduler, scheduler.CommandBuffer(), image, width, height,
                          format, present_dump_index++, "present");
}

} // namespace Vulkan
