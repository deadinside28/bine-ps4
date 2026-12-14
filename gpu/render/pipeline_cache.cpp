// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: program and pipeline selection (see pipeline_cache.h).

#include <algorithm>
#include "shim/bb_env.h"
#include <atomic>
#include <bit>
#include <chrono>
#include <xxhash.h>
#include <condition_variable>
#include <csetjmp>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <map>
#include <mutex>
#include <fstream>
#include <thread>
#include <unordered_set>

#ifdef _WIN32
#include <windows.h>
#else
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
#endif

#include "bbport_sections.h"
#include "bbport_toggles.h"
#include "buffers/buffer_cache.h"
#include "gnm_lib/bbport_gnm_ready.h"
#include "common/hash.h"
#include "common/scope_exit.h"
#include "render/compile_log.h"
#include "render/gpl_pipeline_cache.h"
#include "render/gpl_spirv_cache.h"
#include "render/gpl_state_cache.h"
#include "render/pipeline_gpl.h"
#include "render/shader_scanner.h"
#include "render/v2_ready.h"
#include "render/v2_stage_synth.h"
#include "common/io_file.h"
#include "common/path_util.h"
#include "common/serdes.h"
#include "common/thread.h"
#include "core/emulator_settings.h"
#include "cp/command_processor.h"
#include "shim/bine_host_bridge.h"
#include "gcn/decoder.h"
#include "bbport_free_check.h"
#include "render/gcn_to_vk.h"
#include "render/blob_store.h"
#include "render/driver_pcache.h"
#include "render/pipeline_cache.h"
#include "bbport_settings.h"
#include "render/pipeline_store.h"
#include "render/scheduler.h"
#include "render/shader_capture.h"
#include "render/vk_draw_prep.h"
#include "shader/info.h"
#include "shader/runtime_info.h"
#include "upscale/motion_history.h"
#include "vulkan/instance.h"
#include "vulkan/shader_module.h"
#include "render/pipeline_cache_internal.h"

namespace Vulkan {

// Pipeline compile statistics, reported by BB_FRAME_STATS. g_bb_compiles counts the real
// vkCreateGraphicsPipelines/vkCreateComputePipelines calls the game's pipelines cost: a GPL
// optimized-cache hit and a pipeline preloaded from the store create no driver pipeline and are
// not counted (BB_COMPILE_TRACE still lists every pipeline object).
std::atomic<u64> g_bb_compile_ns;
std::atomic<u32> g_bb_compiles;
/// For the overlay's "Compiling shaders" line: pipelines made in the background (the cache's
/// preload and imported recipes), queued and done, and whether recipes are being imported.
std::atomic<u32> g_bb_background_pipelines_total, g_bb_background_pipelines_done;
/// Every real compile so far (g_bb_compiles is taken by the frame statistics every few seconds).
std::atomic<u32> g_bb_compiles_total;
std::atomic<bool> g_bb_shader_import_active;

namespace {

constexpr u32 SpirvVersion1_6 = 0x00010600U;

constexpr std::array DescriptorHeapSizes = {
    vk::DescriptorPoolSize{vk::DescriptorType::eSampler, 1024},
    vk::DescriptorPoolSize{vk::DescriptorType::eStorageBuffer, 8192},
    vk::DescriptorPoolSize{vk::DescriptorType::eUniformBuffer, 512},
    vk::DescriptorPoolSize{vk::DescriptorType::eStorageImage, 1024},
    vk::DescriptorPoolSize{vk::DescriptorType::eSampledImage, 8192},
};

Shader::Profile MakeProfile(const Instance& bine_instance, u32 bine_sparsePageShift) {
    const auto& bine_vk12 = bine_instance.GetVk12Properties();
    const auto bine_driver = bine_instance.GetDriverID();
    const bool bine_nvidia = bine_driver == vk::DriverId::eNvidiaProprietary;
    Shader::Profile bine_profile{};
    bine_profile.max_viewport_width = bine_instance.GetMaxViewportWidth();
    bine_profile.max_viewport_height = bine_instance.GetMaxViewportHeight();
    bine_profile.max_shared_memory_size = bine_instance.MaxComputeSharedMemorySize();
    bine_profile.max_vertex_output_components =
        bine_instance.GetProperties().limits.maxVertexOutputComponents;
    bine_profile.max_fragment_input_components =
        bine_instance.GetProperties().limits.maxFragmentInputComponents;
    bine_profile.supported_spirv = SpirvVersion1_6;
    bine_profile.subgroup_size = bine_instance.SubgroupSize();
    bine_profile.sparse_page_shift = bine_sparsePageShift;
    bine_profile.support_int8 = bine_instance.IsShaderInt8Supported();
    bine_profile.support_int16 = bine_instance.IsShaderInt16Supported();
    bine_profile.support_int64 = bine_instance.IsShaderInt64Supported();
    bine_profile.support_float16 = bine_instance.IsShaderFloat16Supported();
    bine_profile.support_float64 = bine_instance.IsShaderFloat64Supported();
    bine_profile.supports_denorm_behavior_independence =
        bine_vk12.denormBehaviorIndependence != vk::ShaderFloatControlsIndependence::eNone;
    bine_profile.supports_rounding_mode_independence =
        bine_vk12.roundingModeIndependence != vk::ShaderFloatControlsIndependence::eNone;
    bine_profile.support_fp16_denorm_preserve = bool(bine_vk12.shaderDenormPreserveFloat16);
    bine_profile.support_fp16_denorm_flush = bool(bine_vk12.shaderDenormFlushToZeroFloat16);
    bine_profile.support_fp16_round_to_zero = bool(bine_vk12.shaderRoundingModeRTZFloat16);
    bine_profile.support_fp32_denorm_preserve = bool(bine_vk12.shaderDenormPreserveFloat32);
    bine_profile.support_fp32_denorm_flush = bool(bine_vk12.shaderDenormFlushToZeroFloat32);
    bine_profile.support_fp32_round_to_zero = bool(bine_vk12.shaderRoundingModeRTZFloat32);
    bine_profile.support_fp64_denorm_preserve = bool(bine_vk12.shaderDenormPreserveFloat64);
    bine_profile.support_fp64_denorm_flush = bool(bine_vk12.shaderDenormFlushToZeroFloat64);
    bine_profile.support_fp64_round_to_zero = bool(bine_vk12.shaderRoundingModeRTZFloat64);
    bine_profile.support_fp16_signed_zero_inf_nan_preserve =
        bool(bine_vk12.shaderSignedZeroInfNanPreserveFloat16);
    bine_profile.support_fp32_signed_zero_inf_nan_preserve =
        bool(bine_vk12.shaderSignedZeroInfNanPreserveFloat32);
    bine_profile.support_fp64_signed_zero_inf_nan_preserve =
        bool(bine_vk12.shaderSignedZeroInfNanPreserveFloat64);
    bine_profile.supports_image_load_store_lod = bine_instance.IsImageLoadStoreLodSupported();
    bine_profile.supports_native_cube_calc = bine_instance.IsAmdGcnShaderSupported();
    bine_profile.supports_trinary_minmax = bine_instance.IsAmdShaderTrinaryMinMaxSupported();
    bine_profile.supports_buffer_fp32_atomic_min_max =
        bine_instance.IsShaderAtomicFloatBuffer32MinMaxSupported();
    bine_profile.supports_image_fp32_atomic_min_max =
        bine_instance.IsShaderAtomicFloatImage32MinMaxSupported();
    bine_profile.supports_buffer_int64_atomics = bine_instance.IsBufferInt64AtomicsSupported();
    bine_profile.supports_shared_int64_atomics = bine_instance.IsSharedInt64AtomicsSupported();
    bine_profile.supports_workgroup_explicit_memory_layout =
        bine_instance.IsWorkgroupMemoryExplicitLayoutSupported();
    bine_profile.supports_amd_shader_explicit_vertex_parameter =
        bine_instance.IsAmdShaderExplicitVertexParameterSupported();
    bine_profile.supports_fragment_shader_barycentric =
        bine_instance.IsFragmentShaderBarycentricSupported();
    bine_profile.supports_shader_subgroup_clock = bine_instance.IsShaderSubgroupClockSupported();
    bine_profile.needs_manual_interpolation =
        bine_instance.IsFragmentShaderBarycentricSupported() && bine_nvidia;
    bine_profile.needs_integer_interpolation_fix = [&] {
        if (const char* bine_env = bb_env("BB_INTERP_INT_FIX")) {
            return bine_env[0] == '1';
        }
        return !bine_instance.IsFragmentShaderBarycentricSupported() && bine_nvidia;
    }();
    bine_profile.needs_lds_barriers =
        bine_nvidia || bine_driver == vk::DriverId::eMesaKosmickrisp;
    bine_profile.needs_buffer_offsets = bine_instance.StorageMinAlignment() > 4;
    bine_profile.needs_unorm_fixup = bine_driver == vk::DriverId::eMesaKosmickrisp;
    bine_profile.needs_clip_distance_emulation = bine_nvidia;
    bine_profile.supports_shader_stencil_export = bine_instance.IsShaderStencilExportSupported();
    bine_profile.gcn_nan = bb_env_on("BB_GCN_NAN") != 0;
    bine_profile.paged_buffers = VideoCore::BufferCache::LayerPagedActive();
    Shader::paged_crossing_exclude =
        bb_env_off("BB_PAGED_COPY_CROSSING") ? BineHost::BufferCopyShader() : 0;
    bine_profile.buffer_copy_shader_hash = BineHost::BufferCopyShader();
    bine_profile.supports_shader_draw_parameters = bine_instance.SupportsShaderDrawParameters();
    bine_profile.stage_subgroup_sizes = {
        bine_instance.SubgroupSize(vk::ShaderStageFlagBits::eFragment),
        bine_instance.SubgroupSize(vk::ShaderStageFlagBits::eTessellationControl),
        bine_instance.SubgroupSize(vk::ShaderStageFlagBits::eTessellationEvaluation),
        bine_instance.SubgroupSize(vk::ShaderStageFlagBits::eVertex),
        bine_instance.SubgroupSize(vk::ShaderStageFlagBits::eGeometry),
        bine_instance.SubgroupSize(vk::ShaderStageFlagBits::eCompute),
    };
    // BB_V2_INTERP (diagnostic, for isolating a fragment defect from the 32-lane path):
    // `khr` forces the KHR barycentrics and the hand-written per-vertex interpolation (the
    // emulated Turing profile), `khr-host` keeps KHR but lets the host interpolate (the manual
    // path off), `amd` forces AMD's explicit vertex parameters. Unset or empty: the profile above.
    if (const char* bine_interp = bb_env("BB_V2_INTERP");
        bine_interp != nullptr && bine_interp[0] != '\0') {
        const std::string_view bine_mode{bine_interp};
        const bool bine_amd = bine_mode == "amd";
        const bool bine_khr = bine_mode == "khr" || bine_mode == "khr-host";
        const bool bine_manual = bine_mode == "khr";
        bine_profile.supports_amd_shader_explicit_vertex_parameter = bine_amd;
        bine_profile.supports_fragment_shader_barycentric = bine_khr;
        bine_profile.needs_manual_interpolation = bine_manual;
        bine_profile.needs_integer_interpolation_fix = false;
        if (bine_amd && !bine_instance.IsAmdShaderExplicitVertexParameterSupported()) {
            std::printf("GPU: BB_V2_INTERP=amd, but the device has no enabled "
                        "VK_AMD_shader_explicit_vertex_parameter: its modules will not validate\n");
        }
        if (bine_khr && !bine_instance.IsFragmentShaderBarycentricSupported()) {
            std::printf("GPU: BB_V2_INTERP=%s, but the device has no enabled "
                        "VK_KHR_fragment_shader_barycentric: its modules will not validate\n",
                        bine_interp);
        }
        if (!bine_amd && !bine_khr) {
            std::printf("GPU: BB_V2_INTERP=%s is not khr, khr-host or amd: forcing the "
                        "no-barycentrics interface\n",
                        bine_interp);
        }
        std::printf("GPU: BB_V2_INTERP=%s override: AMD explicit vertex parameter %d, KHR "
                    "barycentrics %d, manual interpolation %d\n",
                    bine_interp, bine_amd ? 1 : 0, bine_khr ? 1 : 0, bine_manual ? 1 : 0);
    }
    // BB_V2_CLIP_EMULATION (diagnostic): 0/1 forces the emulated clip-distance varying on or off.
    // Off leaves the built-in clip/cull-distance interface to the host: a device that has it
    // (AMD) keeps working, one without it rejects the module.
    if (const char* bine_clip = bb_env("BB_V2_CLIP_EMULATION");
        bine_clip != nullptr && bine_clip[0] != '\0') {
        bine_profile.needs_clip_distance_emulation = bb_env_on("BB_V2_CLIP_EMULATION") != 0;
        std::printf("GPU: BB_V2_CLIP_EMULATION=%d override\n",
                    bine_profile.needs_clip_distance_emulation ? 1 : 0);
    }
    u32 bine_auto_wave32_mask = 0;
    {
        using Stage = vk::ShaderStageFlagBits;
        const std::pair<Stage, u32> stage_bits[] = {
            {Stage::eCompute, 5},
            {Stage::eGeometry, 4},
            {Stage::eVertex, 3},
            {Stage::eTessellationEvaluation, 2},
            {Stage::eTessellationControl, 1},
            {Stage::eFragment, 0},
        };
        for (const auto& [vk_stage, sw_idx] : stage_bits) {
            if (bine_instance.CanAutoWave32(vk_stage)) {
                bine_auto_wave32_mask |= 1u << sw_idx;
            }
        }
    }
    ShaderV2::SetAutoWave32Stages(bine_auto_wave32_mask);
    if (ShaderV2::AutoWave32Enabled()) {
        std::printf("GPU: BB_V2_AUTO_WAVE32=1: eligible stage mask %#x (fragment %d, compute %d)\n",
                    bine_auto_wave32_mask,
                    (bine_auto_wave32_mask & (1u << u32(Shader::SwStage::Fragment))) != 0 ? 1 : 0,
                    (bine_auto_wave32_mask & (1u << u32(Shader::SwStage::Compute))) != 0 ? 1 : 0);
    }
    return bine_profile;
}

} // namespace

PipelineCache::PipelineCache(const Instance& bine_instance, Scheduler& bine_scheduler,
                             BbCp::CommandProcessor* bine_liverpool, u32 bine_sparsePageShift)
    : instance{bine_instance}, scheduler{bine_scheduler}, liverpool{bine_liverpool},
      desc_heap{instance, scheduler.GetWorkSemaphore(), DescriptorHeapSizes},
      profile{MakeProfile(bine_instance, bine_sparsePageShift)} {
    if (const char* bine_wave = bb_env("BB_V2_WAVE"); bine_wave != nullptr && bine_wave[0] != '\0') {
        // The diagnostic's effect per stage: ForcedWaveSize silently keeps the profile's size
        // where the driver cannot force the requested one (RADV vertex-class stages).
        std::printf("GPU: effective subgroup sizes: fragment %u, tess control %u, tess eval %u, "
                    "vertex %u, geometry %u, compute %u\n",
                    profile.SubgroupSize(u32(Shader::SwStage::Fragment)),
                    profile.SubgroupSize(u32(Shader::SwStage::TessellationControl)),
                    profile.SubgroupSize(u32(Shader::SwStage::TessellationEval)),
                    profile.SubgroupSize(u32(Shader::SwStage::Vertex)),
                    profile.SubgroupSize(u32(Shader::SwStage::Geometry)),
                    profile.SubgroupSize(u32(Shader::SwStage::Compute)));
    }
    sel.regs = &liverpool->regs;
    if (RegsState::Mode() != 0) {
        select_regs = std::make_unique<RegsState>(liverpool->regs);
        remembered_headers = std::make_unique<RememberedHeader[]>(RememberedHeaderSlots);
        remembered_entries = std::make_unique<RememberedEntry[]>(RememberedEntrySlots);
    }
    pipeline_cache = DriverPcache::Create(instance);
    if (DriverPcache::Enabled()) {
        driver_pcache = std::make_unique<DriverPcache::Saver>(instance, *pipeline_cache);
    }
    if (GplManager::IsEnabledByEnv() && instance.IsGraphicsPipelineLibrarySupported()) {
        gpl_manager = std::make_unique<GplManager>(instance);
    }
}

std::atomic<u64> PipelineCache::fetch_shader_skips{0};

PipelineCache::~PipelineCache() {
    StopGplBackgroundTasks();
    if (deferred_compiler) {
        deferred_compiler->Discard();
        deferred_compiler.reset();
    }
    if (gpl_manager) {
        gpl_manager->Shutdown();
    }
    if (preload_compiler) {
        preload_compiler->Discard(); // a closing game does not wait for the rest
    }
    if (const u64 bine_skips = fetch_shader_skips.load(); bine_skips != 0) {
        std::printf("Pipeline: %llu draw(s) skipped: their fetch shader does not decode\n",
                    static_cast<unsigned long long>(bine_skips));
    }
    ShaderV2::PrintAutoWave32Summary("destroy");
}

void PipelineCache::DrainGplRetired(u64 current_frame) {
    if (gpl_manager) {
        gpl_manager->DrainRetired(current_frame);
    }
}

void PipelineCache::StopGplBackgroundTasks() {
    gpl_precompile_stop.store(true, std::memory_order_release);
    if (gpl_precompile_thread.joinable()) {
        gpl_precompile_thread.join();
    }
    if (gpl_flusher_thread.joinable()) {
        gpl_flusher_thread.request_stop();
        gpl_flusher_wake.notify_all();
        gpl_flusher_thread.join();
    }
}

void PipelineCache::StartGplStateFlusher() {
    if (gpl_flusher_thread.joinable()) {
        return;
    }
    gpl_flusher_thread = std::jthread([this](std::stop_token stop) {
        Common::SetCurrentThreadName("bb:GplStateFlush");
        const std::filesystem::path states_path = ShaderV2::GplStateCache::DefaultPath();
        const std::filesystem::path pipelines_path = GplPipelineStateCache::DefaultPath();
        const std::filesystem::path runtime_spirv_path =
            ShaderV2::GplSpirvCache::DefaultRuntimePath();
        const auto ready_info = ShaderV2::BuildRuntimeReadyInfo(profile);
        const auto key =
            ShaderV2::MakeDefaultGplStateCacheKey(ready_info, &profile, gpl_scan_fingerprint);
        std::unique_lock lock{gpl_flusher_mutex};
        while (!stop.stop_requested()) {
            if (gpl_flusher_wake.wait_for(lock, stop, std::chrono::seconds(5),
                                          [] { return false; }) ||
                stop.stop_requested()) {
                break;
            }
            const bool states_dirty = ShaderV2::GplStateCache::Global().IsDirty();
            const bool pipes_dirty = GplPipelineStateCache::Global().IsDirty();
            const bool runtime_dirty = ShaderV2::GplSpirvCache::RuntimeDirty();
            if (states_dirty || pipes_dirty || runtime_dirty) {
                lock.unlock();
                if (states_dirty) {
                    ShaderV2::GplStateCache::Global().SaveIfDirty(states_path, key);
                }
                if (pipes_dirty) {
                    GplPipelineStateCache::Global().SaveIfDirty(pipelines_path, key);
                }
                if (runtime_dirty) {
                    // The game compiles Ready modules while it plays; the next start needs
                    // their exact SPIR-V to LTO-link the pipeline keys recorded alongside.
                    if (ShaderV2::GplSpirvCache::SaveRuntimeIfDirty(runtime_spirv_path, key)) {
                        LOG_INFO(Render, "gpl_spirv_runtime.bin: saved {} entries",
                                 ShaderV2::GplSpirvCache::RuntimeCount());
                    }
                }
                lock.lock();
            }
        }
    });
}

void PipelineCache::RunStartupGplPrecompile(bool show_ui) {
    if (!GplManager::IsEnabledByEnv() || !gpl_manager || !gpl_manager->IsSupported() ||
        !V2Ready::Available()) {
        return;
    }
    const std::filesystem::path game_dir = ShaderV2::ShaderScanner::ResolveGameDirectory();
    gpl_scan_fingerprint = ShaderV2::ComputeGameDirStamp(game_dir);

    ShaderV2::PrecompileOptions opts{};
    opts.game_dir = game_dir;
    opts.profile = &profile;
    opts.ready_info = ShaderV2::BuildRuntimeReadyInfo(profile);
    opts.has_ready_info = true;
    opts.compile_stage_libraries = !bb_env_off("BB_SHADER_PRECOMPILE_LIBS");
    opts.compile_compute = !bb_env_off("BB_SHADER_PRECOMPILE_COMPUTE");
    opts.fossilize_cache = !bb_env_off("BB_GPL_FOSSILIZE_CACHE");
    opts.spirv_mmap = !bb_env_off("BB_GPL_SPIRV_MMAP");
    {
        const auto dev_props = instance.GetPhysicalDevice().getProperties();
        opts.has_driver_identity = true;
        opts.driver_vendor_id = dev_props.vendorID;
        opts.driver_device_id = dev_props.deviceID;
        opts.driver_version = dev_props.driverVersion;
        std::memcpy(opts.driver_pipeline_cache_uuid.data(), dev_props.pipelineCacheUUID.data(),
                    opts.driver_pipeline_cache_uuid.size());
    }
    opts.set_fossilize_warm_mode = [this](bool on) {
        if (gpl_manager) {
            gpl_manager->SetFossilizeWarmMode(on);
        }
    };
    opts.save_driver_pcache = [this]() {
        if (driver_pcache) {
            driver_pcache->SaveNow();
        }
    };
    opts.show_ui = show_ui;
    opts.gpl_manager = gpl_manager.get();
    opts.eds3_pre_raster = gpl_manager && gpl_manager->IsEds3PreRasterEnabled();
    opts.device_handle =
        static_cast<u64>(reinterpret_cast<std::uintptr_t>(static_cast<VkDevice>(instance.GetDevice())));
    opts.ready_layout_handle =
        static_cast<u64>(reinterpret_cast<std::uintptr_t>(static_cast<VkPipelineLayout>(V2Ready::PipelineLayout())));
    opts.pipeline_cache_handle =
        static_cast<u64>(reinterpret_cast<std::uintptr_t>(static_cast<VkPipelineCache>(*pipeline_cache)));

    const bool force_sync = !bb_env_off("BB_SHADER_PRECOMPILE_SYNC");
    const bool populate_v2_modules =
        !bb_env_off("BB_SHADER_PRECOMPILE_V2_MODULES") && ShaderV2::Enabled() &&
        ShaderV2::ReadyWanted();
    const bool warm_hit = ShaderV2::ShaderScanner::HasValidWarmCache(opts);
    const bool async_libs = !bb_env_off("BB_SHADER_PRECOMPILE_ASYNC_LIBS");

    if (warm_hit || force_sync) {
        opts.stop_requested = &gpl_precompile_stop;
        gpl_precompile_stop.store(false, std::memory_order_release);
        if (populate_v2_modules) {
            opts.on_ready_module = [this](u64 pgm_hash, u32 sw_stage, u64 stage_state_hash,
                                          u32 subgroup_size, u32 ud_mask,
                                          const GcnV2::Spirv::VertexStageInfo* vertex,
                                          const GcnV2::Spirv::FragmentStageInfo* fragment,
                                          const GcnV2::Spirv::ReadyInfo& ready_info,
                                          GcnV2::Translation& translation) {
                return StorePrecompiledReadyV2Module(pgm_hash, sw_stage, stage_state_hash,
                                                     subgroup_size, ud_mask, vertex, fragment,
                                                     ready_info, translation);
            };
        }
        if (opts.compile_compute) {
            opts.on_compute_module = [this](u64 pgm_hash, u64 stage_state_hash, u32 subgroup_size,
                                            const GcnV2::Spirv::ComputeInfo& compute_info,
                                            GcnV2::Translation& translation) {
                return StorePrecompiledComputeV2Module(pgm_hash, stage_state_hash, subgroup_size,
                                                       compute_info, translation);
            };
            opts.on_compute_warm = [this](u64 pgm_hash, u64 stage_state_hash, u32 subgroup_size,
                                          std::span<const u32> spirv) {
                return WarmPrecompiledComputeSpirv(pgm_hash, stage_state_hash, subgroup_size,
                                                    spirv);
            };
        }
        std::vector<ShaderV2::SpirvCacheItem> async_items;
        if (warm_hit && !opts.compile_stage_libraries && async_libs && !opts.fossilize_cache) {
            opts.out_async_spirv = &async_items;
        }
        const ShaderV2::PrecompileStats stats =
            ShaderV2::ShaderScanner::RunStartupPrecompile(opts);
        opts.out_async_spirv = nullptr;
        if (stats.ran) {
            gpl_scan_fingerprint = stats.game_scan_fingerprint;
            if (!bb_env_off("BB_GPL_PREPUBLISH_READY")) {
                const auto meta_path =
                    ShaderV2::GplStateCache::DefaultPath().parent_path() / "gpl_ready_meta.bin";
                const auto meta_key = ShaderV2::MakeDefaultGplStateCacheKey(
                    opts.ready_info, &profile, gpl_scan_fingerprint);
                const std::string meta_str = meta_path.string();
                if (warm_hit) {
                    const u64 loaded = BbGnmReady::LoadPrecompiledReadyStages(
                        meta_str.c_str(), meta_key.v2_module_version, meta_key.translator_hash,
                        meta_key.ready_flags, meta_key.game_scan_fingerprint);
                    if (loaded > 0) {
                        std::printf("ShaderScanner: pre-published %llu Ready image stages from "
                                    "gpl_ready_meta.bin\n",
                                    static_cast<unsigned long long>(loaded));
                        std::fflush(stdout);
                    }
                } else {
                    (void)BbGnmReady::SavePrecompiledReadyStages(
                        meta_str.c_str(), meta_key.v2_module_version, meta_key.translator_hash,
                        meta_key.ready_flags, meta_key.game_scan_fingerprint);
                }
            }
            if (driver_pcache) {
                driver_pcache->SaveNow();
            }
        }
        if (!async_items.empty()) {
            const u32 hw = std::thread::hardware_concurrency();
            opts.num_threads = std::min<u32>(2u, std::max<u32>(1u, hw / 4u));
            opts.stop_requested = &gpl_precompile_stop;
            gpl_precompile_stop.store(false, std::memory_order_release);
            gpl_precompile_thread = std::jthread([this, opts, items = std::move(async_items)]() mutable {
                Common::SetCurrentThreadName("bb:GplWarmLibs");
                ShaderV2::ShaderScanner::WarmStageLibraries(opts, std::move(items));
                if (!gpl_precompile_stop.load(std::memory_order_acquire) && driver_pcache) {
                    driver_pcache->SaveNow();
                }
            });
        }
    } else {
        const u32 hw = std::thread::hardware_concurrency();
        opts.num_threads = std::min<u32>(std::max<u32>(1u, hw / 2u), 4u);
        opts.stop_requested = &gpl_precompile_stop;
        gpl_precompile_stop.store(false, std::memory_order_release);
        std::printf("ShaderScanner: cold start, running asynchronously on %u thread(s) "
                    "(BB_SHADER_PRECOMPILE_SYNC=0 to run asynchronously)\n",
                    opts.num_threads);
        gpl_precompile_thread = std::jthread([this, opts]() {
            Common::SetCurrentThreadName("bb:GplPrecompile");
            const ShaderV2::PrecompileStats stats =
                ShaderV2::ShaderScanner::RunStartupPrecompile(opts);
            if (!gpl_precompile_stop.load(std::memory_order_acquire) && stats.ran) {
                if (driver_pcache) {
                    driver_pcache->SaveNow();
                }
                const auto ready_info = ShaderV2::BuildRuntimeReadyInfo(profile);
                const auto key = ShaderV2::MakeDefaultGplStateCacheKey(
                    ready_info, &profile, gpl_scan_fingerprint);
                ShaderV2::GplStateCache::Global().SaveIfDirty(
                    ShaderV2::GplStateCache::DefaultPath(), key);
                GplPipelineStateCache::Global().SaveIfDirty(
                    GplPipelineStateCache::DefaultPath(), key);
            }
        });
    }
    StartGplStateFlusher();
}

bool PipelineCache::PrepareGraphicsPipeline(PipelineSelection& bine_workerSel) {
    bine_workerSel.indirect = false;
    // The workers run the v2 pair gate too (TryV2Stages without compiling), so their key carries
    // v2_stages when the modules are there.
    // Tessellation stages read constant buffers from memory at selection time: not prepared.
    if (bine_workerSel.regs->stage_enable.hs_en) {
        return false;
    }
    return RefreshGraphicsKey(bine_workerSel) && !bine_workerSel.worker->failed;
}

const Pipeline::Deferral* PipelineCache::Deferral() {
    static const bool bine_enabled = !bb_env_off("BB_DEFERRED_PIPELINES");
    if (!bine_enabled) {
        return nullptr;
    }
    if (!deferred_compiler) {
        // Two: the driver's compiles share the process's one malloc arena (main(): M_ARENA_MAX 1)
        // with the shader translation on the GPU command thread. inFAMOUS, a cold start (PC,
        // 16 threads): 8 workers made the translations 5.6x slower (3.5 s of them), 2 workers
        // 2.5x; the GPU command thread spent 1.0 s compiling where it had spent 3.0 s.
        const char* bine_env = bb_env("BB_DEFERRED_PIPELINE_THREADS");
        const u32 bine_threads = std::max(bine_env && *bine_env ? u32(std::strtoul(bine_env, nullptr, 10)) : 2u, 1u);
        deferred_compiler = std::make_unique<PipelineCompiler>(bine_threads);
        deferral.submit = [this](std::function<void()> bine_job) {
            deferred_compiler->Submit(std::move(bine_job));
        };
        std::printf("GPU: new pipelines compile on %u threads, the draws recorded once they are "
                    "ready (BB_DEFERRED_PIPELINES=0: on the GPU command thread)\n",
                    bine_threads);
    }
    return &deferral;
}

PipelineCompiler& PipelineCache::Compiler() {
    if (!compiler) {
        const char* bine_env = bb_env("BB_ASYNC_PIPELINE_THREADS");
        const u32 bine_threads =
            std::max(bine_env && *bine_env ? u32(std::strtoul(bine_env, nullptr, 10))
                                 : std::clamp(std::thread::hardware_concurrency() / 4, 1u, 4u),
                     1u);
        compiler = std::make_unique<PipelineCompiler>(bine_threads);
        std::printf("GPU: new pipelines of passes drawn every frame compile on %u threads "
                    "(BB_ASYNC_PIPELINES=0: on the GPU thread, the game waits)\n",
                    bine_threads);
    }
    return *compiler;
}

std::string PipelineCache::GetShaderName(HwStage bine_stage, u64 bine_hash, std::optional<size_t> bine_perm) {
    if (bine_perm) {
        return fmt::format("{}_{:#018x}_{}", bine_stage, bine_hash, *bine_perm);
    }
    return fmt::format("{}_{:#018x}", bine_stage, bine_hash);
}

void PipelineCache::DumpShader(std::span<const u32> bine_code, u64 bine_hash, HwStage bine_stage,
                               size_t bine_permIdx, std::string_view bine_ext) {
    if (!EmulatorSettings.IsDumpShaders()) {
        return;
    }
    using namespace Common::FS;
    const auto bine_dumpDir = GetUserPath(PathType::ShaderDir) / "dumps";
    if (!std::filesystem::exists(bine_dumpDir)) {
        std::filesystem::create_directories(bine_dumpDir);
    }
    const auto bine_filename = fmt::format("{}.{}", GetShaderName(bine_stage, bine_hash, bine_permIdx), bine_ext);
    const auto bine_file = IOFile{bine_dumpDir / bine_filename, FileAccessMode::Create};
    bine_file.WriteSpan(bine_code);
}

} // namespace Vulkan
