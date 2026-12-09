// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport vulkan: thin C++ adapter wiring PS4/host callbacks into `bine-sdk/include/bine/gpu_vulkan_abi.h`
// with zero direct C++ `#include`s of `bine`.
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

#include <bine/gpu_vulkan_abi.h>

#include "bbport_timeline.h"
#include "bbport_toggles.h"
#include "buffers/buffer.h"
#include "common/assert.h"
#include "core/emulator_settings.h"
#include "platform/ps4_core_api.h"
#include "render/direct_submit_batch.h"
#include "render/gcn_to_vk.h"
#include "render/scheduler.h"
#include "render/shader_stats.h"
#include "render/submit_mutex.h"
#include "render/v2_ready.h"
#include "render/vk_breadcrumbs.h"
#include "render/vk_low_latency.h"
#include "render/vk_submit_sync.h"
#include "sdl_window.h"
#include "shader/abi_v2/bindless.h"
#include "shim/bb_env.h"
#include "shim/bine_host_bridge.h"
#include "upscale/vk_dlss.h"
#include "vulkan/command_pool.h"
#include "vulkan/descriptor_heap.h"
#include "vulkan/instance.h"
#include "vulkan/platform.h"
#include "vulkan/staging_pool.h"
#include "vulkan/swapchain.h"
#include "vulkan/timeline.h"
#ifdef _WIN32
#include "platform/win32/nvidia_profile.h"
#endif

namespace Vulkan {

namespace {

[[nodiscard]] const BineGpuVulkanApi* RequireVulkanApi() {
    const BineGpuVulkanApi* api = bine_gpu_vulkan_get_api();
    ASSERT_MSG(bine_gpu_vulkan_api_usable(api) != 0,
               "BineCore Vulkan C99 ABI unavailable or version mismatch");
    return api;
}

[[nodiscard]] BineVkTriState ReadEnvTriState(const char* name, bool require_one = false) {
    const char* val = bb_env(name);
    if (val == nullptr || val[0] == '\0') {
        return BINE_VK_TRISTATE_AUTO;
    }
    if (val[0] == '1') {
        return BINE_VK_TRISTATE_ON;
    }
    if (val[0] == '0') {
        return BINE_VK_TRISTATE_OFF;
    }
    return require_one ? BINE_VK_TRISTATE_OFF : BINE_VK_TRISTATE_ON;
}

void EnsureLoaderDispatcherInitialized() {
    if (VULKAN_HPP_DEFAULT_DISPATCHER.vkGetInstanceProcAddr != nullptr) {
        return;
    }
#ifdef _WIN32
    static vk::detail::DynamicLoader loader;
#else
    static vk::detail::DynamicLoader loader{"libvulkan.so.1"};
#endif
    const auto gipa = loader.getProcAddress<PFN_vkGetInstanceProcAddr>("vkGetInstanceProcAddr");
    if (gipa != nullptr) {
        VULKAN_HPP_DEFAULT_DISPATCHER.init(gipa);
    }
}

[[nodiscard]] uint32_t ReadNvLimitsModeFromEnv() {
    const char* val = bb_env("BB_EMULATE_NV_LIMITS");
    if (val != nullptr && std::strcmp(val, "turing") == 0) {
        return BINE_VK_NV_LIMITS_TURING;
    }
    if (bb_env_on("BB_EMULATE_NV_LIMITS")) {
        return BINE_VK_NV_LIMITS_PASCAL;
    }
    return BINE_VK_NV_LIMITS_OFF;
}

void OnPreInstanceCreateHook(void*) {
#ifdef _WIN32
    BbNvidiaProfile::Apply();
#endif
}

uint32_t OnQueryExtraInstanceExtensions(void*, const char** out_names, uint32_t max_names) {
    Dlss* dlss = Dlss::Get();
    if (dlss == nullptr) {
        return 0u;
    }
    std::vector<const char*> exts;
    dlss->AppendInstanceExtensions(exts);
    const uint32_t n = std::min<uint32_t>(static_cast<uint32_t>(exts.size()), max_names);
    for (uint32_t i = 0; i < n; ++i) {
        out_names[i] = exts[i];
    }
    return n;
}

uint32_t OnQueryExtraDeviceExtensions(void*, BineGpuVkInstance inst, BineGpuVkPhysicalDevice phys,
                                      const char** out_names, uint32_t max_names) {
    EnsureLoaderDispatcherInitialized();
    const vk::Instance vk_inst{static_cast<VkInstance>(inst)};
    if (vk_inst && !VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr) {
        VULKAN_HPP_DEFAULT_DISPATCHER.init(vk_inst);
    }
    Dlss* dlss = Dlss::Get();
    if (dlss == nullptr) {
        return 0u;
    }
    std::vector<const char*> exts;
    dlss->AppendDeviceExtensions(vk_inst,
                                 vk::PhysicalDevice{static_cast<VkPhysicalDevice>(phys)}, exts);
    const uint32_t n = std::min<uint32_t>(static_cast<uint32_t>(exts.size()), max_names);
    for (uint32_t i = 0; i < n; ++i) {
        out_names[i] = exts[i];
    }
    return n;
}

void OnExtraDeviceExtensionsFailed(void*, int32_t) {
    if (Dlss* dlss = Dlss::Get()) {
        dlss->Disable("the Vulkan device does not start with NGX's extensions: NVIDIA's "
                      "libcuda.so.1 or the nvidia-uvm module is missing");
    }
}

void OnDeviceCreatedHook(void*, BineGpuVkInstance inst, BineGpuVkPhysicalDevice phys,
                         BineGpuVkDevice dev) {
    EnsureLoaderDispatcherInitialized();
    const vk::Instance vk_inst{static_cast<VkInstance>(inst)};
    const vk::Device vk_dev{static_cast<VkDevice>(dev)};
    if (vk_inst) {
        VULKAN_HPP_DEFAULT_DISPATCHER.init(vk_inst);
    }
    if (vk_dev) {
        VULKAN_HPP_DEFAULT_DISPATCHER.init(vk_dev);
    }
    if (Dlss* dlss = Dlss::Get()) {
        dlss->Initialize(vk_inst,
                         vk::PhysicalDevice{static_cast<VkPhysicalDevice>(phys)},
                         vk_dev);
    }
}

void OnDeviceIntegratedHook(void*, int32_t is_integrated) {
    V2Ready::NoteDeviceIntegrated(is_integrated != 0);
}

void OnShaderStatsAvailableHook(void*, int32_t available) {
    BbShaderStats::SetAvailable(available != 0);
}

void OnDeviceLostHook(void*, const char* context) {
    Breadcrumbs::ReportDeviceLost(context != nullptr ? context : "a Vulkan call");
}

void OnDeviceMemoryEventHook(void*, uint32_t, BineGpuVkDeviceMemory, uint64_t size,
                             int32_t is_alloc, uint64_t vma_block_size) {
    struct AllocKinds {
        std::atomic<u64> block_n, block_b, dedicated_n, dedicated_b, freed_n, freed_b;
        std::atomic<u32> printed;
    };
    static AllocKinds kinds{};

    if (is_alloc != 0) {
        BbStats::device_alloc_bytes.fetch_add(size, std::memory_order_relaxed);
        (size == vma_block_size ? kinds.block_n : kinds.dedicated_n)
            .fetch_add(1u, std::memory_order_relaxed);
        (size == vma_block_size ? kinds.block_b : kinds.dedicated_b)
            .fetch_add(size, std::memory_order_relaxed);
    } else {
        BbStats::device_free_bytes.fetch_add(size, std::memory_order_relaxed);
        kinds.freed_n.fetch_add(1u, std::memory_order_relaxed);
        kinds.freed_b.fetch_add(size, std::memory_order_relaxed);
    }

    const u32 now = BbStats::coarse_second.load(std::memory_order_relaxed);
    if (now - kinds.printed.load(std::memory_order_relaxed) >= 10u) {
        kinds.printed.store(now, std::memory_order_relaxed);
        std::printf(
            "Device memory (10 s): %llu VMA blocks %llu MiB, %llu dedicated %llu MiB "
            "allocated; %llu freed %llu MiB; new mirrors %llu MiB (promoted %llu, merged %llu, "
            "compacted %llu), new images %llu MiB\n",
            static_cast<unsigned long long>(kinds.block_n.exchange(0)),
            static_cast<unsigned long long>(kinds.block_b.exchange(0) >> 20),
            static_cast<unsigned long long>(kinds.dedicated_n.exchange(0)),
            static_cast<unsigned long long>(kinds.dedicated_b.exchange(0) >> 20),
            static_cast<unsigned long long>(kinds.freed_n.exchange(0)),
            static_cast<unsigned long long>(kinds.freed_b.exchange(0) >> 20),
            static_cast<unsigned long long>(BbStats::mirror_new_bytes.exchange(0) >> 20),
            static_cast<unsigned long long>(BbStats::mirror_new_by[0].exchange(0) >> 20),
            static_cast<unsigned long long>(BbStats::mirror_new_by[1].exchange(0) >> 20),
            static_cast<unsigned long long>(BbStats::mirror_new_by[2].exchange(0) >> 20),
            static_cast<unsigned long long>(BbStats::image_new_bytes.exchange(0) >> 20));
    }
}

void PopulateBaseInstanceConfig(BineVkInstanceConfig& cfg, Frontend::WindowSystemType window_type,
                                bool enable_validation) {
    bine_vk_instance_config_init(&cfg);
    cfg.app_name = "bbport";
    cfg.engine_name = "bbport";
    cfg.target_api_version = TargetVulkanApiVersion;
    cfg.window_system_type = static_cast<uint32_t>(window_type);
    cfg.enable_validation = enable_validation ? 1u : 0u;
    cfg.validation_core = EmulatorSettings.IsVkValidationCoreEnabled() ? 1u : 0u;
    cfg.validation_sync = EmulatorSettings.IsVkValidationSyncEnabled() ? 1u : 0u;
    cfg.hdr_allowed = EmulatorSettings.IsHdrAllowed() ? 1u : 0u;
    cfg.nv_limits_mode = ReadNvLimitsModeFromEnv();
    cfg.imitate_nvidia = ReadEnvTriState("BB_IMITATE_NVIDIA", true);
    if (cfg.imitate_nvidia == BINE_VK_TRISTATE_ON || cfg.nv_limits_mode != BINE_VK_NV_LIMITS_OFF) {
#ifndef _WIN32
        setenv("BB_BREADCRUMB_READS", "1", 0);
#endif
    }
    cfg.unified_memory_override = ReadEnvTriState("BB_UNIFIED_MEMORY");
    cfg.anti_lag = ReadEnvTriState("BB_ANTI_LAG", true);
    cfg.bundled_vk_layer_path = bb_env("BB_BUNDLED_VK_LAYER_PATH");
    cfg.readback_queue = ReadEnvTriState("BB_READBACK_QUEUE");
    cfg.async_compute_queue = ReadEnvTriState("BB_FG_ASYNC", true);
    cfg.robustness = ReadEnvTriState("BB_ROBUSTNESS");
    cfg.bindless_wanted = ReadEnvTriState("BB_V2_BINDLESS");
    cfg.gpl_wanted = bb_gpl_precompile_enabled() != 0 ? BINE_VK_TRISTATE_ON : BINE_VK_TRISTATE_OFF;
    cfg.multi_draw_wanted = !bb_env_off("BB_MULTI_DRAW") ? BINE_VK_TRISTATE_ON : BINE_VK_TRISTATE_OFF;
    cfg.shader_stats_wanted =
        BbShaderStats::Enabled() ? BINE_VK_TRISTATE_ON : BINE_VK_TRISTATE_OFF;
    cfg.guest_uncached = ReadEnvTriState("BB_GUEST_UNCACHED", true);
    cfg.big_alloc_stacks = ReadEnvTriState("BB_BIG_ALLOC_STACKS", true);
    cfg.wave_override_spec = bb_env("BB_V2_WAVE");
    cfg.compute_wave64_hashes = bb_env("BB_V2_WAVE64_COMPUTE");
    cfg.bindless_image_capacity_total = Shader::AbiV2::BindlessImageCapacityTotal;
    cfg.bindless_sampler_capacity = Shader::AbiV2::BindlessSamplerCapacity;
    cfg.bindless_min_push_constants_size =
        Shader::AbiV2::BindlessPushOffset + sizeof(Shader::AbiV2::BindlessPushData);

    if (const long long vram_mb = bb_env_int("BB_VRAM_LIMIT_MB", 0); vram_mb > 0) {
        cfg.vram_limit_bytes = static_cast<uint64_t>(vram_mb) << 20;
    }
    if (const long long vma_mb = bb_env_int("BB_VMA_BLOCK_MB", 0); vma_mb > 0) {
        cfg.vma_block_bytes = static_cast<uint64_t>(vma_mb) << 20;
    }

    cfg.on_pre_instance_create = &OnPreInstanceCreateHook;
    cfg.query_extra_instance_extensions = &OnQueryExtraInstanceExtensions;
    cfg.query_extra_device_extensions = &OnQueryExtraDeviceExtensions;
    cfg.on_extra_device_extensions_failed = &OnExtraDeviceExtensionsFailed;
    cfg.on_device_created = &OnDeviceCreatedHook;
    cfg.on_device_integrated = &OnDeviceIntegratedHook;
    cfg.on_shader_stats_available = &OnShaderStatsAvailableHook;
    cfg.on_device_memory_event = &OnDeviceMemoryEventHook;
    cfg.on_device_lost = &OnDeviceLostHook;
    if (const BineCoreApi* core_api = BinePs4::CoreApi()) {
        cfg.env_ops = core_api->env_ops;
        cfg.log_sink = core_api->log_sink;
    }
    if (cfg.env_ops == nullptr) {
        cfg.env_ops = bb_env_bine_ops();
    }
}

std::atomic<BineVkInstanceHandle> g_active_instance_handle{nullptr};

} // namespace

// --- Platform helpers ---------------------------------------------------------------------------

vk::UniqueInstance CreateInstance(Frontend::WindowSystemType window_type, bool enable_validation) {
    const BineGpuVulkanApi* api = RequireVulkanApi();
    EnsureLoaderDispatcherInitialized();
    BineVkInstanceConfig cfg{};
    PopulateBaseInstanceConfig(cfg, window_type, enable_validation);

    BineGpuVkInstance raw_inst = nullptr;
    BineGpuPFN_vkGetInstanceProcAddr gipa = nullptr;
    const vk::Result res =
        static_cast<vk::Result>(api->create_standalone_instance(&cfg, &raw_inst, &gipa));
    Check<"create the Vulkan instance">(res);
    if (gipa != nullptr) {
        VULKAN_HPP_DEFAULT_DISPATCHER.init(gipa);
    }
    const vk::Instance inst{static_cast<VkInstance>(raw_inst)};
    VULKAN_HPP_DEFAULT_DISPATCHER.init(inst);
    return vk::UniqueInstance{
        inst,
        vk::detail::ObjectDestroy<vk::detail::NoParent, VULKAN_HPP_DEFAULT_DISPATCHER_TYPE>{}};
}

vk::SurfaceKHR CreateSurface(vk::Instance instance, const Frontend::WindowSDL& window) {
    const BineGpuVulkanApi* api = RequireVulkanApi();
    const auto info = window.GetWindowInfo();
    BineVkWindowSurfaceDesc desc{};
    bine_vk_window_surface_desc_init(&desc);
    desc.window_system_type = static_cast<uint32_t>(info.type);
    desc.display_connection = info.display_connection;
    desc.render_surface = info.render_surface;

    BineGpuVkSurfaceKHR raw_surface = VK_NULL_HANDLE;
    const vk::Result res = static_cast<vk::Result>(api->create_window_surface(
        static_cast<BineGpuVkInstance>(static_cast<VkInstance>(instance)), &desc, &raw_surface));
    ASSERT_MSG(res == vk::Result::eSuccess && raw_surface != VK_NULL_HANDLE,
               "no window surface ({})", vk::to_string(res));
    return vk::SurfaceKHR{static_cast<VkSurfaceKHR>(raw_surface)};
}

vk::UniqueDebugUtilsMessengerEXT CreateDebugCallback(vk::Instance instance) {
    const BineGpuVulkanApi* api = RequireVulkanApi();
    const BineCoreApi* core_api = BinePs4::CoreApi();
    const BineLogSink* log_sink = core_api ? core_api->log_sink : nullptr;
    uint64_t raw_u64 = 0ull;
    const vk::Result res = static_cast<vk::Result>(api->create_debug_messenger(
        static_cast<BineGpuVkInstance>(static_cast<VkInstance>(instance)), log_sink, &raw_u64));
    Check<"create the debug messenger">(res);
    VkDebugUtilsMessengerEXT raw{};
    std::memcpy(&raw, &raw_u64, sizeof(raw));
    return vk::UniqueDebugUtilsMessengerEXT{
        vk::DebugUtilsMessengerEXT{raw},
        vk::detail::ObjectDestroy<vk::Instance, VULKAN_HPP_DEFAULT_DISPATCHER_TYPE>{instance}};
}

// --- Instance -----------------------------------------------------------------------------------

Instance::Instance(Frontend::WindowSDL& bine_window, s32 bine_deviceIndex, bool bine_validation)
    : Instance(bine_window.GetWindowInfo(), bine_deviceIndex, bine_validation) {}

Instance::Instance(s32 bine_deviceIndex, bool bine_validation)
    : Instance(Frontend::WindowSystemInfo{}, bine_deviceIndex, bine_validation) {}

Instance::Instance(const Frontend::WindowSystemInfo& bine_windowInfo, s32 bine_deviceIndex,
                   bool bine_validation)
    : api_{RequireVulkanApi()} {
    EnsureLoaderDispatcherInitialized();
    BineVkInstanceConfig cfg{};
    PopulateBaseInstanceConfig(cfg, bine_windowInfo.type, bine_validation);
    cfg.device_index = bine_deviceIndex;

    std::vector<BineVkFormatRequirement> reqs;
    const auto surf_fmts = GcnToVk::SurfaceFormats();
    const auto depth_fmts = GcnToVk::DepthFormats();
    reqs.reserve(surf_fmts.size() + depth_fmts.size());
    for (const auto& f : surf_fmts) {
        reqs.push_back(BineVkFormatRequirement{
            .vk_format = static_cast<uint32_t>(f.vk_format),
            .category = 0u,
            .format_tag_a = static_cast<uint32_t>(f.data_format),
            .format_tag_b = static_cast<uint32_t>(f.number_format),
            .required_features2 =
                static_cast<uint64_t>(static_cast<VkFormatFeatureFlags2>(f.flags)),
        });
    }
    for (const auto& f : depth_fmts) {
        reqs.push_back(BineVkFormatRequirement{
            .vk_format = static_cast<uint32_t>(f.vk_format),
            .category = 1u,
            .format_tag_a = static_cast<uint32_t>(f.z_format),
            .format_tag_b = static_cast<uint32_t>(f.stencil_format),
            .required_features2 =
                static_cast<uint64_t>(static_cast<VkFormatFeatureFlags2>(f.flags)),
        });
    }
    cfg.format_requirements = reqs.data();
    cfg.format_requirement_count = static_cast<uint32_t>(reqs.size());

    const vk::Result res = static_cast<vk::Result>(api_->instance_create(&cfg, &handle_, &caps_));
    Check<"create the Vulkan device">(res);
    async_compute_lock_ = AsyncComputeLock{api_, handle_};

    (void)api_->instance_copy_vk_structs(handle_, &properties_, sizeof(properties_),
                                         &memory_properties_, sizeof(memory_properties_),
                                         &vk12_props_, sizeof(vk12_props_));

    // Synchronize libbbgpu.so's Vulkan-Hpp dynamic dispatch table with BineCore's loader & handles.
    if (caps_.get_instance_proc_addr != nullptr) {
        VULKAN_HPP_DEFAULT_DISPATCHER.init(caps_.get_instance_proc_addr);
        if (caps_.instance != nullptr) {
            VULKAN_HPP_DEFAULT_DISPATCHER.init(GetInstance());
        }
        if (caps_.device != nullptr) {
            VULKAN_HPP_DEFAULT_DISPATCHER.init(GetDevice());
            if (IsBufferMarker2Supported() &&
                !VULKAN_HPP_DEFAULT_DISPATCHER.vkCmdWriteBufferMarker2AMD &&
                caps_.get_device_proc_addr != nullptr) {
                VULKAN_HPP_DEFAULT_DISPATCHER.vkCmdWriteBufferMarker2AMD =
                    reinterpret_cast<PFN_vkCmdWriteBufferMarker2AMD>(
                        caps_.get_device_proc_addr(caps_.device, "vkCmdWriteBufferMarker2AMD"));
            }
        }
    }

    // Pre-cache standard VkFormat (< 256) features inline when not in NVIDIA imitation mode.
    const bool imitating_nv = (cfg.imitate_nvidia == BINE_VK_TRISTATE_ON) ||
                              (cfg.nv_limits_mode != BINE_VK_NV_LIMITS_OFF) ||
                              bb_env_on("BB_IMITATE_NVIDIA");
    if (!imitating_nv && caps_.physical_device != nullptr) {
        const vk::PhysicalDevice phys = GetPhysicalDevice();
        const auto cache_fmt = [&](vk::Format fmt) {
            const u32 idx = static_cast<u32>(fmt);
            if (idx == 0u || idx >= kFastFormatCount ||
                ((fast_format_valid_[idx >> 6] & (1ull << (idx & 63u))) != 0ull)) {
                return;
            }
            vk::FormatProperties3 props3{};
            vk::FormatProperties2 props2{.pNext = &props3};
            phys.getFormatProperties2(fmt, &props2);
            fast_format_features_[idx] = static_cast<u64>(static_cast<VkFormatFeatureFlags2>(
                props3.optimalTilingFeatures | props3.bufferFeatures));
            fast_format_valid_[idx >> 6] |= (1ull << (idx & 63u));
        };
        for (const auto& f : surf_fmts) {
            cache_fmt(f.vk_format);
        }
        for (const auto& f : depth_fmts) {
            cache_fmt(f.vk_format);
        }
        for (const auto fmt :
             {vk::Format::eR8G8Unorm, vk::Format::eR8Unorm, vk::Format::eD32SfloatS8Uint,
              vk::Format::eD24UnormS8Uint, vk::Format::eB8G8R8A8Srgb, vk::Format::eB8G8R8A8Unorm,
              vk::Format::eA2R10G10B10UnormPack32}) {
            cache_fmt(fmt);
        }
    }

    g_active_instance_handle.store(handle_, std::memory_order_release);
}

Instance::~Instance() {
    BineVkInstanceHandle expected = handle_;
    g_active_instance_handle.compare_exchange_strong(expected, nullptr, std::memory_order_acq_rel);
    if (handle_ != nullptr && api_ != nullptr) {
        api_->instance_destroy(handle_);
    }
}

std::string Instance::RequiredSubgroupStagesString() const {
    char buf[256]{};
    (void)api_->instance_required_subgroup_stages_str(handle_, buf, sizeof(buf));
    return std::string{buf};
}

vk::ResultValue<vk::ImageFormatProperties2> Instance::GetImageFormatProperties(
    vk::Format bine_format, vk::ImageType bine_type, vk::ImageTiling bine_tiling,
    vk::ImageUsageFlags bine_usage, vk::ImageCreateFlags bine_flags) const {
    BineVkImageFormatQuery q{};
    bine_vk_image_format_query_init(&q);
    q.format = static_cast<uint32_t>(bine_format);
    q.image_type = static_cast<uint32_t>(bine_type);
    q.tiling = static_cast<uint32_t>(bine_tiling);
    q.usage = static_cast<uint32_t>(static_cast<VkImageUsageFlags>(bine_usage));
    q.create_flags = static_cast<uint32_t>(static_cast<VkImageCreateFlags>(bine_flags));

    BineVkImageFormatResult r{};
    const auto res =
        static_cast<vk::Result>(api_->instance_get_image_format_properties(handle_, &q, &r));
    vk::ImageFormatProperties2 out{};
    out.imageFormatProperties = vk::ImageFormatProperties{
        .maxExtent = vk::Extent3D{r.max_extent_width, r.max_extent_height, r.max_extent_depth},
        .maxMipLevels = r.max_mip_levels,
        .maxArrayLayers = r.max_array_layers,
        .sampleCounts = static_cast<vk::SampleCountFlags>(r.sample_counts),
        .maxResourceSize = r.max_resource_size,
    };
    return {res, out};
}

void VmaDeviceUsage(u64& bine_blockBytes, u64& bine_allocationBytes) {
    const BineGpuVulkanApi* api = RequireVulkanApi();
    uint64_t blocks = 0;
    uint64_t allocs = 0;
    api->vma_device_usage(g_active_instance_handle.load(std::memory_order_acquire), &blocks,
                          &allocs);
    bine_blockBytes = blocks;
    bine_allocationBytes = allocs;
}

void VmaDeviceBudget(u64& bine_usageBytes, u64& bine_budgetBytes) {
    const BineGpuVulkanApi* api = RequireVulkanApi();
    uint64_t usage = 0;
    uint64_t budget = 0;
    api->vma_device_budget(g_active_instance_handle.load(std::memory_order_acquire), &usage,
                           &budget);
    bine_usageBytes = usage;
    bine_budgetBytes = budget;
}

// --- Timeline Semaphore -------------------------------------------------------------------------

Semaphore::Semaphore(const Instance& vk_instance) : api_{RequireVulkanApi()} {
    BineVkTimelineConfig cfg{};
    bine_vk_timeline_config_init(&cfg);
    if (const char* poll_env = bb_env("BB_TIMELINE_POLL_US"); poll_env && *poll_env) {
        cfg.poll_interval_us = std::strtoll(poll_env, nullptr, 10);
    } else {
        cfg.poll_interval_us = 50;
    }
    cfg.tsc_frequency_hz = BineHost::TscFrequency();
    cfg.watchdog_enabled =
        bb_env_on("BB_TICK_WAIT_WATCHDOG") ? BINE_VK_TRISTATE_ON : BINE_VK_TRISTATE_OFF;
    cfg.on_note_timeline = [](void*, BineGpuVkSemaphore sem) {
        SubmitSync::NoteTimeline(vk::Semaphore{static_cast<VkSemaphore>(sem)});
    };
    cfg.on_device_lost = &OnDeviceLostHook;

    const vk::Result res = static_cast<vk::Result>(
        api_->timeline_create(vk_instance.AbiHandle(), &cfg, &handle_, &state_));
    ASSERT_MSG(res == vk::Result::eSuccess && handle_ != nullptr && state_ != nullptr,
               "timeline semaphore: {}", vk::to_string(res));
}

Semaphore::~Semaphore() {
    if (handle_ != nullptr && api_ != nullptr) {
        api_->timeline_destroy(handle_);
    }
}

// --- CommandPool & SecondaryCommandPool ---------------------------------------------------------

CommandPool::CommandPool(const Instance& instance, Semaphore* timeline)
    : api_{RequireVulkanApi()} {
    const vk::Result res = static_cast<vk::Result>(
        api_->command_pool_create(instance.AbiHandle(), timeline->AbiHandle(), &handle_));
    ASSERT_MSG(res == vk::Result::eSuccess && handle_ != nullptr, "command pool: {}",
               vk::to_string(res));
}

SecondaryCommandPool::SecondaryCommandPool(const Instance& instance, Semaphore* timeline)
    : api_{RequireVulkanApi()} {
    const vk::Result res = static_cast<vk::Result>(
        api_->secondary_command_pool_create(instance.AbiHandle(), timeline->AbiHandle(), &handle_));
    ASSERT_MSG(res == vk::Result::eSuccess && handle_ != nullptr, "secondary command pool: {}",
               vk::to_string(res));
}

// --- DescriptorHeap -----------------------------------------------------------------------------

DescriptorHeap::DescriptorHeap(const Instance& vk_instance, Semaphore* timeline_sem,
                               std::span<const vk::DescriptorPoolSize> sizes,
                               u32 max_sets_per_pool)
    : api_{RequireVulkanApi()} {
    static_assert(sizeof(BineVkDescriptorPoolSize) == sizeof(vk::DescriptorPoolSize));
    const auto* abi_sizes = reinterpret_cast<const BineVkDescriptorPoolSize*>(sizes.data());
    const vk::Result res = static_cast<vk::Result>(api_->descriptor_heap_create(
        vk_instance.AbiHandle(), timeline_sem->AbiHandle(), abi_sizes,
        static_cast<uint32_t>(sizes.size()), max_sets_per_pool, &handle_));
    ASSERT_MSG(res == vk::Result::eSuccess && handle_ != nullptr, "descriptor pool: {}",
               vk::to_string(res));
}

// --- StagingBufferPool --------------------------------------------------------------------------

StagingBufferPool::StagingBufferPool(const Instance& vk_instance, Scheduler& sched)
    : api_{RequireVulkanApi()}, bridge_{&vk_instance, &sched} {
    bine_vk_staging_tick_ops_init(&tick_ops_);
    tick_ops_.user_data = &bridge_;
    tick_ops_.current_tick = [](void* ud) -> uint64_t {
        return static_cast<BridgeContext*>(ud)->scheduler->CurrentTick();
    };
    tick_ops_.is_free = [](void* ud, uint64_t tick) -> int32_t {
        return static_cast<BridgeContext*>(ud)->scheduler->IsFree(tick) ? 1 : 0;
    };

    bine_vk_staging_buffer_ops_init(&buffer_ops_);
    buffer_ops_.user_data = &bridge_;
    buffer_ops_.alloc = [](void* ud, uint64_t byte_size, uint32_t mem_type, const char* label,
                           void** out_user_buf, BineGpuVkBuffer* out_vk_buf, uint8_t** out_mapped,
                           uint64_t* out_cap) -> int32_t {
        const auto* ctx = static_cast<BridgeContext*>(ud);
        auto* buf = new VideoCore::Buffer(*ctx->instance, 0ull, byte_size,
                                          static_cast<VideoCore::MemoryType>(mem_type),
                                          label != nullptr ? std::string_view{label}
                                                           : std::string_view{"StagingBufferPool"});
        *out_user_buf = buf;
        *out_vk_buf = static_cast<BineGpuVkBuffer>(static_cast<VkBuffer>(buf->Handle()));
        *out_mapped = buf->mapped_data.empty() ? nullptr : buf->mapped_data.data();
        *out_cap = buf->SizeBytes();
        return 0;
    };
    buffer_ops_.free_buf = [](void*, void* user_buf) {
        delete static_cast<VideoCore::Buffer*>(user_buf);
    };
    buffer_ops_.flush = [](void*, void* user_buf, uint64_t offset, uint64_t size) {
        static_cast<VideoCore::Buffer*>(user_buf)->Flush(offset, size);
    };
    buffer_ops_.invalidate = [](void*, void* user_buf, uint64_t offset, uint64_t size) {
        static_cast<VideoCore::Buffer*>(user_buf)->Invalidate(offset, size);
    };

    BineVkStagingPoolConfig cfg{};
    bine_vk_staging_pool_config_init(&cfg);
    const char* env_keep = bb_env("BB_STAGING_KEEP_MB");
    const u64 keep_mb = env_keep ? std::strtoull(env_keep, nullptr, 10) : 512ull;
    cfg.keep_upload_bytes = (env_keep && keep_mb == 0ull) ? UINT64_MAX : (keep_mb << 20);
    const char* env_ttl = bb_env("BB_STAGING_VRAM_IDLE_MS");
    cfg.vram_idle_ttl_ms =
        (env_ttl && *env_ttl) ? static_cast<int64_t>(std::strtoll(env_ttl, nullptr, 10)) : 3000ll;
    cfg.tick_ops = &tick_ops_;
    cfg.buffer_ops = &buffer_ops_;

    const vk::Result res =
        static_cast<vk::Result>(api_->staging_pool_create(vk_instance.AbiHandle(), &cfg, &handle_));
    ASSERT_MSG(res == vk::Result::eSuccess && handle_ != nullptr, "staging pool: {}",
               vk::to_string(res));
}

StagingBufferPool::~StagingBufferPool() {
    if (handle_ != nullptr && api_ != nullptr) {
        api_->staging_pool_destroy(handle_);
    }
}

// --- Swapchain ----------------------------------------------------------------------------------

Swapchain::Swapchain(const Instance& vk_instance, const Frontend::WindowSDL& sdl_window)
    : api_{RequireVulkanApi()} {
    const auto win_info = sdl_window.GetWindowInfo();
    const std::string present_mode_str = EmulatorSettings.GetPresentMode();

    BineVkSwapchainConfig cfg{};
    bine_vk_swapchain_config_init(&cfg);
    cfg.surface_desc.window_system_type = static_cast<uint32_t>(win_info.type);
    cfg.surface_desc.display_connection = win_info.display_connection;
    cfg.surface_desc.render_surface = win_info.render_surface;
    cfg.initial_width = static_cast<uint32_t>(sdl_window.GetWidth());
    cfg.initial_height = static_cast<uint32_t>(sdl_window.GetHeight());
    cfg.present_mode_name = present_mode_str.c_str();
    if (const char* env_imgs = bb_env("BB_SWAPCHAIN_IMAGES")) {
        cfg.requested_image_count = static_cast<uint32_t>(std::strtoul(env_imgs, nullptr, 10));
    }
    cfg.hdr_allowed = EmulatorSettings.IsHdrAllowed() ? 1u : 0u;
    cfg.nvidia_mailbox_override =
        bb_env("BB_NVIDIA_MAILBOX") != nullptr ? BINE_VK_TRISTATE_ON : BINE_VK_TRISTATE_OFF;

    cfg.lock_queue = [](void*, const char* reason) {
        QueueMutex().lock(reason != nullptr ? reason : "swapchain");
    };
    cfg.unlock_queue = [](void*) {
        QueueMutex().unlock();
    };
    cfg.on_swapchain_created = [](void*, BineGpuVkSwapchainKHR sc) {
        LowLatency::Get().SwapchainCreated(vk::SwapchainKHR{static_cast<VkSwapchainKHR>(sc)});
    };
    cfg.on_swapchain_destroying = [](void*, BineGpuVkSwapchainKHR sc) {
        LowLatency::Get().SwapchainDestroying(vk::SwapchainKHR{static_cast<VkSwapchainKHR>(sc)});
    };

    const vk::Result res = static_cast<vk::Result>(
        api_->swapchain_create(vk_instance.AbiHandle(), &cfg, &handle_, &state_));
    ASSERT_MSG(res == vk::Result::eSuccess && handle_ != nullptr && state_ != nullptr,
               "swapchain: {}", vk::to_string(res));
}

Swapchain::~Swapchain() {
    if (handle_ != nullptr && api_ != nullptr) {
        api_->swapchain_destroy(handle_);
    }
}

bool Swapchain::AcquireNextImage() {
    const bool trace_lat = SubmitLatencyTraceEnabled();
    const u64 acq_t0 = trace_lat ? SubmitLatencyTrace::NowNs() : 0ull;
    const bool ok = api_->swapchain_acquire_next_image(handle_) != 0;
    if (trace_lat) [[unlikely]] {
        const u64 acq_t1 = SubmitLatencyTrace::NowNs();
        if (acq_t1 >= acq_t0) {
            SubmitLatencyTrace::RecordNs(SubmitLatencyTrace::Metric::WsiAcquire, acq_t1 - acq_t0);
        }
    }
    return ok;
}

bool Swapchain::Present(u64 present_id) {
    const bool trace_lat = SubmitLatencyTraceEnabled();
    const u64 pres_t0 = trace_lat ? SubmitLatencyTrace::NowNs() : 0ull;
    const auto start_ticks = BbTimeline::Now();
    const bool ok = api_->swapchain_present(handle_, present_id) != 0;
    if (trace_lat) [[unlikely]] {
        const u64 pres_t1 = SubmitLatencyTrace::NowNs();
        if (pres_t1 >= pres_t0) {
            SubmitLatencyTrace::RecordNs(SubmitLatencyTrace::Metric::WsiPresent, pres_t1 - pres_t0);
        }
    }
    BbTimeline::Note(BbTimeline::Presented, 0,
                     static_cast<u64>(BbTimeline::Now() - start_ticks));
    return ok;
}

} // namespace Vulkan
