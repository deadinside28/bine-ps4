// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "upscale/vk_fsr4.h"
#include "shim/bb_env.h"
#include "bbport_toggles.h"

#include <vector>
#include <utility>
#include <thread>
#include <string>
#include <fstream>
#include <deque>
#include <cstdlib>
#include <cstdio>
#include <chrono>
#include <atomic>
#include <algorithm>

#include "ffx_vk_fsr4_v07.h"
#include "ffx_vk_fsr4_v07_assets.h"
#include "bbport_settings.h"
#include "upscale/fsr411/fsr411.h"
#include "upscale/vk_fsr_amd.h"
#include "vulkan/instance.h"
#include "render/scheduler.h"

namespace Vulkan {

namespace {

std::string AssetDir() {
    const char* dir = bb_env("BB_FSR4_DIR");
    return dir && dir[0] ? dir : "fsr4_shaders";
}

bool ReadFile(const std::string& path, std::vector<u8>& data) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        return false;
    }
    data.resize(size_t(file.tellg()));
    file.seekg(0);
    return bool(file.read(reinterpret_cast<char*>(data.data()), std::streamsize(data.size())));
}

FfxFsr4ModelPreset ModelPreset(int preset) {
    switch (preset) {
    case 0:
        return FFX_FSR4_MODEL_PRESET_NATIVE_AA;
    case 1:
        return FFX_FSR4_MODEL_PRESET_QUALITY;
    case 2:
        return FFX_FSR4_MODEL_PRESET_BALANCED;
    case 3:
        return FFX_FSR4_MODEL_PRESET_PERFORMANCE;
    default:
        return FFX_FSR4_MODEL_PRESET_ULTRA_PERFORMANCE;
    }
}

} // namespace

struct Fsr4Upscaler::Impl {
    const Instance& instance;
    Scheduler& scheduler;
    std::vector<u8> scratch;
    FfxInterface backend{};
    bool backend_ok = false;
    ffxContext context{};
    bool context_ok = false;
    int model = -1;
    u32 out_width = 0, out_height = 0;
    std::string problem;
    bool fatal = false;
    u64 next_frame_id = 1;
    std::deque<std::pair<u64, u64>> in_flight; ///< provider frame id, scheduler tick
    // bbport: FSR 4.1.1 (upscaler=fsr411): the replay of AMD's 4.1.1 DLL (fsr411/).
    std::unique_ptr<Fsr411::Upscaler> fsr411;
    int fsr411_model = -1; ///< the fsr4_model it was made for
    std::deque<u64> fsr411_ticks; ///< scheduler ticks of its recent frames (constant ring)
    std::string fsr411_described;
    // bbport #213: a model's pipelines take seconds to compile (20 s on the Steam Deck, the game
    // frozen meanwhile). Prepare() builds the next one in another Impl on a thread; the caller
    // keeps FSR 3.1 until it is ready.
    std::unique_ptr<Impl> staging;
    std::thread staging_thread;
    std::atomic<bool> staging_done{false};
    int staging_preset = -1;
    u32 staging_width = 0, staging_height = 0;
    std::unique_ptr<Fsr411::Upscaler> staging411;
    std::thread staging411_thread;
    std::atomic<bool> staging411_done{false};
    bool staging411_ultra = false;
    u32 staging411_width = 0, staging411_height = 0;
    int staging411_model = -1;
    /// bbport: upscaler fsr_amd, AMD's own DLLs (vk_fsr_amd); only in the Impl the upscaler owns.
    std::unique_ptr<FsrAmd> amd;

    Impl(const Instance& instance_, Scheduler& scheduler_)
        : instance{instance_}, scheduler{scheduler_} {}

    ~Impl() {
        if (staging_thread.joinable()) {
            staging_thread.join();
        }
        if (staging411_thread.joinable()) {
            staging411_thread.join();
        }
        if (staging) {
            staging->DestroyObjects();
        }
        Destroy();
    }

    /// `recording`: called from Record(), inside the upscaler's pass on the command buffer it
    /// records into: the earlier frames' dispatches are in earlier submissions (each frame ends
    /// with one), so only those are waited for. Finish() would send the command buffer.
    void Destroy(bool recording = false) {
        if (!backend_ok && !context_ok) {
            return;
        }
        if (recording) {
            scheduler.WaitSubmittedWork();
        } else {
            scheduler.Finish();
        }
        DestroyObjects();
    }

    /// The model's objects, with no wait: none of them is in use by the GPU.
    void DestroyObjects() {
        if (context_ok) {
            ffxFsr4V07DestroyContext(&context, nullptr);
            context_ok = false;
        }
        if (backend_ok) {
            ffxFsr4VkDestroyContext(reinterpret_cast<FfxFsr4VkContext*>(scratch.data()));
            backend_ok = false;
        }
        backend = {};
        in_flight.clear();
        model = -1;
    }

    void Fail(std::string reason, bool permanent) {
        if (problem != reason) {
            std::printf("Upscaler: FSR 4 unavailable: %s\n", reason.c_str());
        }
        problem = std::move(reason);
        fatal |= permanent;
    }

    bool CreateBackend(int preset, u32 ow, u32 oh) {
        FfxFsr4V07AssetSet assets{};
        if (!ffxFsr4V07BuildAssetSet(ModelPreset(preset), ow, oh, &assets)) {
            Fail("output size is not supported by the v07 model", true);
            return false;
        }
        const std::string dir = AssetDir() + "/";
        std::array<std::vector<u8>, FFX_FSR4_VK_PASS_COUNT> code;
        std::vector<u8> initializer, weights;
        // bbport: tools/fsr4_optimize.sh puts fixed or faster passes into opt/ (post through
        // shared memory, pass 11 without out-of-bounds writes); BB_FSR4_OPT=0 keeps the originals.
        const bool use_opt = !bb_env_off("BB_FSR4_OPT");
        u32 optimized = 0;
        const auto load = [&](const char* name, std::vector<u8>& data) {
            if (use_opt && ReadFile(dir + "opt/" + name, data)) {
                ++optimized;
                return true;
            }
            if (ReadFile(dir + name, data)) {
                return true;
            }
            Fail("missing " + dir + name + " (run tools/fetch_fsr4_assets.sh)", true);
            return false;
        };
        if (!load(assets.pre, code[0])) return false;
        for (u32 pass = 0; pass < FFX_FSR4_MODEL_PASS_COUNT; ++pass) {
            if (!load(assets.model[pass], code[1 + pass])) return false;
        }
        if (!load(assets.post, code[13]) || !load(assets.rcas, code[14]) ||
            !load(assets.spdAutoExposure, code[15]) || !load(assets.initializer, initializer) ||
            !load(assets.prePassWeights, weights)) {
            return false;
        }
        if (initializer.size() != FFX_FSR4_V07_INITIALIZER_BYTES ||
            weights.size() != FFX_FSR4_V07_PRE_PASS_WEIGHTS_BYTES) {
            Fail("model weights have an unexpected size", true);
            return false;
        }
        if (optimized) {
            std::printf("Upscaler: FSR 4, %u passes from %sopt/\n", optimized, dir.c_str());
        }
        static const std::array<std::string, FFX_FSR4_VK_PASS_COUNT> entries = [] {
            std::array<std::string, FFX_FSR4_VK_PASS_COUNT> names;
            names.fill("main");
            for (u32 pass = 1; pass <= FFX_FSR4_MODEL_PASS_COUNT; ++pass) {
                names[pass] = "fsr4_model_v07_i8_pass" + std::to_string(pass);
            }
            return names;
        }();
        FfxFsr4VkCreateInfo ci{};
        ci.device = instance.GetDevice();
        ci.physicalDevice = instance.GetPhysicalDevice();
        for (u32 i = 0; i < FFX_FSR4_VK_PASS_COUNT; ++i) {
            if (code[i].size() % 4) {
                Fail("invalid SPIR-V asset", true);
                return false;
            }
            ci.shaders[i] = {reinterpret_cast<const uint32_t*>(code[i].data()), code[i].size(),
                             entries[i].c_str()};
        }
        ci.modelInitializer = initializer.data();
        ci.modelInitializerSize = initializer.size();
        ci.prePassWeights = weights.data();
        ci.prePassWeightsSize = weights.size();
        scratch.assign(ffxFsr4VkGetScratchMemorySize(), 0);
        ci.scratchBuffer = scratch.data();
        ci.scratchBufferSize = scratch.size();
        if (const VkResult result = ffxFsr4VkCreateContext(&ci, &backend);
            result != VK_SUCCESS) {
            Fail("Vulkan backend creation failed (" + std::to_string(int(result)) + ")", true);
            backend = {};
            return false;
        }
        backend_ok = true;

        const u32 aligned_w = (ow + 7u) & ~7u;
        const u32 aligned_h = (oh + 7u) & ~7u;
        ffxCreateContextDescUpscale up_ci{};
        // Any preset's render size fits: the context is not recreated for a size change.
        up_ci.maxUpscaleSize = {.width = aligned_w, .height = aligned_h};
        up_ci.maxRenderSize = up_ci.maxUpscaleSize;
        up_ci.flags = FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE | FFX_UPSCALE_ENABLE_AUTO_EXPOSURE;
        up_ci.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE;

        const auto create_with_backend = [&] {
            ffxFsr4V07SetBackendInterface(&backend);
            const auto res = ffxFsr4V07CreateContext(&context, &up_ci.header, nullptr);
            ffxFsr4V07SetBackendInterface(nullptr);
            return res;
        };
        if (const auto status = create_with_backend(); status != FFX_API_RETURN_OK) {
            Fail("provider context creation failed (" + std::to_string(status) + ")", true);
            return false;
        }
        context_ok = true;
        model = preset;
        out_width = ow;
        out_height = oh;
        std::printf("Upscaler: FSR 4 v07 INT8 %s model, %s tier, output %ux%u\n",
                    ffxFsr4ModelPresetName(ModelPreset(preset)), assets.tier, ow, oh);
        return true;
    }

    void Retire() {
        while (!in_flight.empty() && scheduler.IsFree(in_flight.front().second)) {
            const u64 retired_frame = in_flight.front().first;
            in_flight.pop_front();
            ffxFsr4VkRetireFrame(&backend, retired_frame);
        }
    }

    VkResult Register(const Image& image, VkAccessFlags access) {
        FfxFsr4VkExternalImageState ext_state{};
        ext_state.accessMask = access;
        ext_state.restoreAccessMask = access;
        ext_state.layout = VK_IMAGE_LAYOUT_GENERAL;
        ext_state.restoreLayout = VK_IMAGE_LAYOUT_GENERAL;
        ext_state.stageMask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        ext_state.restoreStageMask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        ext_state.view = image.view;
        ext_state.image = image.image;
        ext_state.structSize = sizeof(ext_state);
        return ffxFsr4VkSetExternalImageState(&backend, &ext_state);
    }

    /// A replay for the menu's fsr4_model (BbSettings::Fsr4Model); also tells the menu which
    /// models there are.
    std::unique_ptr<Fsr411::Upscaler> MakeFsr411(int model) const {
        const char* env = bb_env("BB_FSR411_DIR");
        const std::string dir = env && env[0] ? env : "fsr4_411";
        Fsr411::Features features{.fp8_matrices = instance.IsFsr411Fp8Supported(),
                                  .fp16_matrices = instance.IsFsr411MatrixSupported(),
                                  .integrated = instance.IsIntegrated()};
        features.model = BbSettings::Fsr4ModelName(model);
        BbSettings::Get().fsr4_models_available.store(Fsr411::AvailableModels(dir, features),
                                                      std::memory_order_relaxed);
        return std::make_unique<Fsr411::Upscaler>(instance.GetPhysicalDevice(), instance.GetDevice(),
                                                  dir, features);
    }

    /// BB_FSR4_MODEL_CYCLE=N (diagnostics): the menu's model switched to the next available one
    /// every N seconds, as a player switching it live would.
    static void CycleModel() {
        static const long period = [] {
            const char* env = bb_env("BB_FSR4_MODEL_CYCLE");
            return env ? std::strtol(env, nullptr, 10) : 0L;
        }();
        if (period <= 0) {
            return;
        }
        static auto last = std::chrono::steady_clock::now();
        const auto now = std::chrono::steady_clock::now();
        if (now - last < std::chrono::seconds(period)) {
            return;
        }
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
                return;
            }
        }
    }

    /// Prepare() for FSR 4.1.1: its asset set is built by a second replay on a thread.
    bool Prepare411(int preset, u32 ow, u32 oh) {
        CycleModel();
        const bool ultra = preset >= 4;
        const int wanted = BbSettings::Get().fsr4_model.load(std::memory_order_relaxed);
        if (!instance.IsFsr411Supported() ||
            (fsr411 && fsr411_model == wanted && fsr411->Matches(ultra, ow, oh))) {
            return true;
        }
        if (staging411_thread.joinable()) {
            if (!staging411_done.load(std::memory_order_acquire)) {
                return false;
            }
            staging411_thread.join();
            if (staging411_ultra == ultra && staging411_width == ow && staging411_height == oh &&
                staging411_model == wanted) {
                scheduler.Finish(); // the replay it replaces may still be in flight
                fsr411 = std::move(staging411); // a failed build reports through Record()
                fsr411_model = staging411_model;
                fsr411_ticks.clear();
                return true;
            }
            staging411.reset(); // built for another output; never recorded with
        }
        staging411 = MakeFsr411(wanted);
        staging411_model = wanted;
        staging411_ultra = ultra;
        staging411_width = ow;
        staging411_height = oh;
        staging411_done.store(false, std::memory_order_relaxed);
        staging411_thread = std::thread([this] {
            staging411->Build(staging411_ultra, staging411_width, staging411_height);
            staging411_done.store(true, std::memory_order_release);
        });
        std::printf("Upscaler: FSR 4.1.1 %ux%u being built in the background (FSR 3.1 meanwhile)\n", ow, oh);
        return false;
    }

    bool Record411(const Frame& f) {
        if (!instance.IsFsr411Supported()) {
            Fail("FSR 4.1.1 needs INT8 dot products and VK_VALVE_shader_mixed_float_dot_product", true);
            return false;
        }
        if (!fsr411) {
            fsr411_model = BbSettings::Get().fsr4_model.load(std::memory_order_relaxed);
            fsr411 = MakeFsr411(fsr411_model);
        }
        // Its constant ring holds kFramesInFlight frames: the oldest must be done.
        while (fsr411_ticks.size() >= Fsr411::kFramesInFlight) {
            scheduler.Wait(fsr411_ticks.front());
            fsr411_ticks.pop_front();
        }
        Fsr411::Frame g;
        g.cmdbuf = f.cmdbuf;
        g.color = {f.color.image, f.color.view, f.color.width, f.color.height};
        g.depth = {f.depth.image, f.depth.view, f.depth.width, f.depth.height};
        g.motion = {f.motion.image, f.motion.view, f.motion.width, f.motion.height};
        g.output = {f.output.image, f.output.view, f.output.width, f.output.height};
        g.render_width = f.render_width;
        g.render_height = f.render_height;
        g.ultra_performance = f.preset >= 4;
        g.jitter[0] = f.jitter[0];
        g.jitter[1] = f.jitter[1];
        g.motion_scale[1] = BbToggle::Disabled(BbToggle::Fsr4MotionYFlip) ? -1.0f : 1.0f;
        g.sharpness = f.sharpness;
        g.sharpen = f.sharpen && f.sharpness > 0.0f;
        g.skip_rcas = f.skip_rcas;
        g.lean = f.lean;
        g.reset = f.reset;
        g.auto_exposure = f.auto_exposure;
        if (!fsr411->Record(g)) {
            // Missing assets are permanent for this session; the menu shows the reason.
            Fail("FSR 4.1.1: " + fsr411->Error(), fsr411->Error().starts_with("missing"));
            return false;
        }
        fsr411_ticks.push_back(scheduler.CurrentTick());
        if (const std::string d = fsr411->Describe(); d != fsr411_described) {
            fsr411_described = d;
            std::printf("Upscaler: FSR 4.1.1 replay, %s\n", d.c_str());
            BbSettings::Get().fsr4_model_active.store(fsr411->ModelName(), std::memory_order_relaxed);
        }
        problem.clear();
        return true;
    }

    /// Whether the model for `preset` and this output is ready; if not, it is built in the
    /// background (false until then). Permanent problems answer true: Record() reports them.
    bool Prepare(int preset, u32 ow, u32 oh) {
        if (BbSettings::Get().upscaler == BbSettings::UpscalerFsrAmd) {
            return !amd || amd->Prepare(ow, oh, BbSettings::Get().fsr4_auto_exposure);
        }
        if (BbSettings::Get().upscaler == BbSettings::UpscalerFsr411) {
            return Prepare411(std::clamp(preset, 0, 4), ow, oh);
        }
        if (fatal || !instance.IsFsr4Int8Supported()) {
            return true;
        }
        preset = std::clamp(preset, 0, 4);
        if (context_ok && preset == model && ow == out_width && oh == out_height) {
            return true;
        }
        if (staging_thread.joinable()) {
            if (!staging_done.load(std::memory_order_acquire)) {
                return false;
            }
            staging_thread.join();
            if (staging_preset == preset && staging_width == ow && staging_height == oh) {
                Install();
                return true;
            }
            staging->DestroyObjects(); // built for another preset or output
            staging.reset();
        }
        staging = std::make_unique<Impl>(instance, scheduler);
        staging_preset = preset;
        staging_width = ow;
        staging_height = oh;
        staging_done.store(false, std::memory_order_relaxed);
        staging_thread = std::thread([this] {
            staging->CreateBackend(staging_preset, staging_width, staging_height);
            staging_done.store(true, std::memory_order_release);
        });
        std::printf("Upscaler: FSR 4 model %ux%u being built in the background (FSR 3.1 meanwhile)\n",
                    ow, oh);
        return false;
    }

    /// A fresh start after a menu change: no context, no permanent failure; a model being
    /// built keeps building (Prepare() takes it if it fits).
    void Reset() {
        Destroy();
        if (amd) amd->Reset();
        fsr411.reset();
        fsr411_ticks.clear();
        fsr411_described.clear();
        problem.clear();
        fatal = false;
    }

    /// The staged model replaces the current one (or its failure is reported).
    void Install() {
        if (!staging->context_ok) {
            Fail(staging->problem.empty() ? "model creation failed" : staging->problem, staging->fatal);
            staging->DestroyObjects();
            staging.reset();
            return;
        }
        Destroy();
        scratch.swap(staging->scratch);
        backend = staging->backend;
        backend_ok = staging->backend_ok;
        context = staging->context;
        context_ok = staging->context_ok;
        model = staging->model;
        out_width = staging->out_width;
        out_height = staging->out_height;
        staging->backend_ok = staging->context_ok = false; // now ours
        staging.reset();
        problem.clear();
    }

    bool Record(const Frame& f) {
        if (BbSettings::Get().upscaler == BbSettings::UpscalerFsrAmd) {
            std::string why;
            bool permanent = false;
            if (!amd || !amd->Record(f, why, permanent)) {
                Fail(amd ? why : "AMD's FSR DLLs are not loaded", permanent || !amd);
                return false;
            }
            problem.clear();
            return true;
        }
        if (BbSettings::Get().upscaler == BbSettings::UpscalerFsr411) {
            return Record411(f);
        }
        if (fatal) {
            return false;
        }
        if (!instance.IsFsr4Int8Supported()) {
            Fail("the GPU lacks INT8 dot product / compute derivative support", true);
            return false;
        }
        const int preset = std::clamp(f.preset, 0, 4);
        if (!context_ok || preset != model || f.output.width != out_width ||
            f.output.height != out_height) {
            Destroy(true);
            if (!CreateBackend(preset, f.output.width, f.output.height)) {
                Destroy(true);
                return false;
            }
        }
        Retire();
        const u64 frame_id = next_frame_id++;
        VkResult begin = ffxFsr4VkBeginFrame(&backend, frame_id);
        while (begin == VK_NOT_READY && !in_flight.empty()) {
            scheduler.Wait(in_flight.front().second);
            Retire();
            begin = ffxFsr4VkBeginFrame(&backend, frame_id);
        }
        if (begin != VK_SUCCESS) {
            Fail("no free provider frame (" + std::to_string(int(begin)) + ")", false);
            return false;
        }
        // bbport: a frame begun here must reach RetireFrame even when it records nothing,
        // or every later BeginFrame fails (VK_ERROR_VALIDATION_FAILED_EXT).
        const auto abandon = [&] { in_flight.emplace_back(frame_id, scheduler.CurrentTick()); };
        constexpr VkAccessFlags read = VK_ACCESS_SHADER_READ_BIT;
        const std::array<std::pair<const Image*, VkAccessFlags>, 4> images{{
            {&f.color, read},
            {&f.depth, read},
            {&f.motion, read},
            {&f.output, read | VK_ACCESS_SHADER_WRITE_BIT},
        }};
        static constexpr const char* names[] = {"color", "depth", "motion", "output"};
        for (u32 i = 0; i < images.size(); ++i) {
            if (const VkResult result = Register(*images[i].first, images[i].second);
                result != VK_SUCCESS) {
                Fail(std::string{"external image registration failed ("} + names[i] + ", " +
                         std::to_string(int(result)) + ")",
                     false);
                abandon();
                return false;
            }
        }
        const auto to_ffx_resource = [](const Image& img, u32 fmt, u32 state) {
            return FfxApiResource{
                .resource = reinterpret_cast<void*>(VkImageView(img.view)),
                .description =
                    {
                        .type = FFX_RESOURCE_TYPE_TEXTURE2D,
                        .format = fmt,
                        .width = img.width,
                        .height = img.height,
                        .depth = 1u,
                        .mipCount = 1u,
                    },
                .state = state,
            };
        };
        ffxDispatchDescUpscale dispatch{};
        dispatch.header.type = FFX_API_DISPATCH_DESC_TYPE_UPSCALE;
        dispatch.commandList = reinterpret_cast<void*>(VkCommandBuffer(f.cmdbuf));
        dispatch.output = to_ffx_resource(f.output, FFX_SURFACE_FORMAT_R16G16B16A16_FLOAT,
                                          FFX_API_RESOURCE_STATE_UNORDERED_ACCESS);
        dispatch.motionVectors = to_ffx_resource(f.motion, FFX_SURFACE_FORMAT_R16G16_FLOAT,
                                                 FFX_API_RESOURCE_STATE_COMPUTE_READ);
        dispatch.depth =
            to_ffx_resource(f.depth, FFX_SURFACE_FORMAT_R32_FLOAT, FFX_API_RESOURCE_STATE_COMPUTE_READ);
        dispatch.color = to_ffx_resource(f.color, FFX_SURFACE_FORMAT_R16G16B16A16_FLOAT,
                                         FFX_API_RESOURCE_STATE_COMPUTE_READ);
        dispatch.upscaleSize = {f.output.width, f.output.height};
        dispatch.renderSize = {f.render_width, f.render_height};
        dispatch.jitterOffset = {f.jitter[0], f.jitter[1]};
        dispatch.motionVectorScale = {
            1.0f, BbToggle::Disabled(BbToggle::Fsr4MotionYFlip) ? -1.0f : 1.0f};
        dispatch.enableAutoExposure = f.auto_exposure;
        dispatch.enableSharpening = f.sharpen && f.sharpness > 0.0f;
        dispatch.sharpness = f.sharpness;
        dispatch.reset = f.reset;
        dispatch.preExposure = 1.0f;
        dispatch.frameTimeDelta = f.frame_ms;
        dispatch.viewSpaceToMetersFactor = 1.0f;
        dispatch.cameraFovAngleVertical = f.vertical_fov;
        dispatch.cameraFar = f.far_plane;
        dispatch.cameraNear = f.near_plane;
        if (const auto result = ffxFsr4V07Dispatch(&context, &dispatch.header);
            result != FFX_API_RETURN_OK) {
            Fail("dispatch failed (" + std::to_string(result) + ")", false);
            abandon();
            return false;
        }
        in_flight.emplace_back(frame_id, scheduler.CurrentTick());
        problem.clear();
        return true;
    }
};

Fsr4Upscaler::Fsr4Upscaler(const Instance& instance, Scheduler& scheduler)
    : impl{std::make_unique<Impl>(instance, scheduler)} {
    impl->amd = std::make_unique<FsrAmd>(instance, scheduler);
}

Fsr4Upscaler::~Fsr4Upscaler() = default;

bool Fsr4Upscaler::AmdAvailable() const noexcept {
    return impl->amd && impl->amd->Available();
}

bool Fsr4Upscaler::Record(const Frame& frame) {
    return impl->Record(frame);
}

bool Fsr4Upscaler::Prepare(int preset, u32 output_width, u32 output_height) {
    return impl->Prepare(preset, output_width, output_height);
}

void Fsr4Upscaler::Reset() {
    impl->Reset();
}

const char* Fsr4Upscaler::Problem() const noexcept {
    return impl->problem.empty() ? nullptr : impl->problem.c_str();
}

bool Fsr4Upscaler::Fatal() const noexcept {
    return impl->fatal;
}

vk::ImageView Fsr4Upscaler::MlsrOutputView() const noexcept {
    return (impl->fsr411 && BbSettings::Get().upscaler == BbSettings::UpscalerFsr411)
               ? vk::ImageView{impl->fsr411->MlsrOutputView()}
               : vk::ImageView{};
}

} // namespace Vulkan
