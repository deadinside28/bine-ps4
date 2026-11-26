// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport vulkan: the Vulkan instance, the chosen GPU and the logical device with what the port
// enables on it: queues (graphics and present, a readback queue of a compute family), the VMA
// allocator, and the device's capabilities as the renderer and the shader translator ask them.
#pragma once

#include <cstdlib>
#include "shim/bb_env.h"
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "common/types.h"
#include "vulkan/platform.h"

namespace Frontend {
class WindowSDL;
struct WindowSystemInfo;
} // namespace Frontend

VK_DEFINE_HANDLE(VmaAllocator)

namespace Vulkan {

class Instance {
public:
    /// The device for the window (`device_index` < 0: the best GPU).
    Instance(Frontend::WindowSDL& bine_window, s32 bine_deviceIndex, bool bine_validation = false);
    /// A device without a window, for the renderer's regression tests.
    Instance(s32 bine_deviceIndex, bool bine_validation);
    ~Instance();
    Instance(const Instance&) = delete;
    Instance& operator=(const Instance&) = delete;

    vk::Instance GetInstance() const {
        return *instance;
    }
    vk::Device GetDevice() const {
        return *device;
    }
    vk::PhysicalDevice GetPhysicalDevice() const {
        return physical_device;
    }
    VmaAllocator GetAllocator() const {
        return allocator;
    }

    // Queues. Presenting goes through the graphics queue.
    static constexpr u32 NoFamily = ~0u;
    u32 GetGraphicsQueueFamilyIndex() const {
        return graphics_family;
    }
    u32 GetPresentQueueFamilyIndex() const {
        return graphics_family;
    }
    vk::Queue GetGraphicsQueue() const {
        return graphics_queue;
    }
    vk::Queue GetPresentQueue() const {
        return graphics_queue;
    }
    /// A queue of a compute family without graphics (null when there is none or with
    /// BB_READBACK_QUEUE=0), for reading back finished GPU writes without waiting behind frames.
    vk::Queue GetReadbackQueue() const {
        return readback_queue;
    }
    u32 GetReadbackQueueFamilyIndex() const {
        return readback_family;
    }
    /// A second queue of that compute family for asynchronous compute (frame generation runs
    /// there beside the next frame's graphics work): null when the family has one queue only or
    /// unless BB_FG_ASYNC=1 (off by default: no gain measured). Submissions to it lock AsyncComputeMutex().
    vk::Queue GetAsyncComputeQueue() const {
        return async_compute_queue;
    }
    u32 GetComputeQueueFamilyIndex() const {
        return compute_family;
    }
    std::mutex& AsyncComputeMutex() const {
        return async_compute_mutex;
    }

    const vk::PhysicalDeviceProperties& GetProperties() const noexcept {
        return properties;
    }
    // Identity.
    u32 GetVendorID() const {
        return properties.vendorID;
    }
    vk::DriverId GetDriverID() const {
        return driver_id;
    }
    u32 ApiVersion() const {
        return properties.apiVersion;
    }
    /// AMD GCN 3/4 (GFX8: Polaris, Tonga, Fiji, Carrizo, Stoney): RADV puts the chip in the device
    /// name ("... (RADV POLARIS10)"). The proprietary and PAL drivers name the card only.
    bool IsAmdGfx8() const {
        if (properties.vendorID != 0x1002) {
            return false;
        }
        const std::string_view bine_name{properties.deviceName.data()};
        for (const std::string_view bine_chip :
             {"POLARIS", "TONGA", "FIJI", "ICELAND", "CARRIZO", "STONEY", "VEGAM"}) {
            if (bine_name.find(bine_chip) != std::string_view::npos) {
                return true;
            }
        }
        return false;
    }
    /// Unified memory: the GPU shares the system's memory (integrated GPUs, Steam Deck, ARM
    /// handhelds, Apple silicon). The game's memory is then read in place, without VRAM mirrors
    /// (docs/unified_memory.md). BB_UNIFIED_MEMORY=1/0 overrides the device type (a driver that
    /// reports another, ports to other systems).
    bool IsIntegrated() const {
        static const int bine_forced = [] {
            const char* bine_env = bb_env("BB_UNIFIED_MEMORY");
            return bine_env && *bine_env ? (bine_env[0] == '1' ? 1 : 0) : -1;
        }();
        return bine_forced >= 0 ? bine_forced == 1
                           : properties.deviceType == vk::PhysicalDeviceType::eIntegratedGpu;
    }

    // Limits.
    float MaxSamplerAnisotropy() const {
        return properties.limits.maxSamplerAnisotropy;
    }
    float MaxSamplerLodBias() const {
        return properties.limits.maxSamplerLodBias;
    }
    u32 MaxComputeSharedMemorySize() const {
        return properties.limits.maxComputeSharedMemorySize;
    }
    /// The subgroup size the port builds for: the driver's, or 32 under BB_EMULATE_NV_LIMITS
    /// (NVIDIA's). The shader translators and the pipeline cache's profile take it from here; the
    /// pipelines' required size is WaveSize(), which asks the driver which stages accept it.
    u32 SubgroupSize() const {
        return subgroup_size;
    }
    /// Match the requirement actually attached by Pipelines::WaveSize, including stages
    /// on which the driver only accepts its native default (RADV vertex/tess/geometry).
    u32 SubgroupSize(vk::ShaderStageFlagBits stage) const {
        const u32 bine_forced = ForcedWaveSize(stage);
        if (bine_forced != 0) {
            return bine_forced;
        }
        if (emulates_nv_limits) {
            return IsSubgroupSize32Supported(stage) ? 32u : vk11_props.subgroupSize;
        }
        return IsSubgroupSize64Supported(stage) ? 64u : vk11_props.subgroupSize;
    }
    /// BB_V2_WAVE (diagnostic): the subgroup size this stage's pipelines and modules are built
    /// for, overriding the profile; 0 leaves the profile's choice. A value the driver cannot
    /// force for this stage is ignored (WaveSize returns null there).
    u32 ForcedWaveSize(vk::ShaderStageFlagBits stage) const;
    /// BB_V2_WAVE64_COMPUTE (diagnostic): this program's compute module and pipeline use a
    /// 64-lane subgroup even where the profile (or BB_V2_WAVE) says 32. False when the driver
    /// cannot force 64 for compute, so the module and the pipeline stay on the same size.
    bool ForcesComputeWave64(u64 program_hash) const;
    /// The compute subgroup size of one program: the per-program override first, then the
    /// stage's usual choice (profile and BB_V2_WAVE).
    u32 ComputeSubgroupSize(u64 program_hash) const;
    /// BB_V2_AUTO_WAVE32: true when this stage's driver accepts requiredSubgroupSize=32 and no
    /// explicit wave override (BB_V2_WAVE or BB_EMULATE_NV_LIMITS) forces a size for the stage.
    bool CanAutoWave32(vk::ShaderStageFlagBits stage) const {
        return ForcedWaveSize(stage) == 0 && !emulates_nv_limits &&
               SubgroupSize(stage) != 32u && IsSubgroupSize32Supported(stage);
    }
    /// BB_V2_AUTO_WAVE32 for compute: also respects BB_V2_WAVE64_COMPUTE.
    bool CanAutoComputeWave32(u64 program_hash) const {
        return !ForcesComputeWave64(program_hash) &&
               CanAutoWave32(vk::ShaderStageFlagBits::eCompute);
    }
    vk::DeviceSize NonCoherentAtomSize() const {
        return properties.limits.nonCoherentAtomSize;
    }
    vk::DeviceSize StorageMinAlignment() const {
        return properties.limits.minStorageBufferOffsetAlignment;
    }
    vk::DeviceSize UniformMinAlignment() const {
        return properties.limits.minUniformBufferOffsetAlignment;
    }
    u32 MaxPushDescriptors() const {
        return max_push_descriptors;
    }
    u32 MaxPushConstants() const {
        return properties.limits.maxPushConstantsSize;
    }
    u32 GetMaxFramebufferHeight() const {
        return properties.limits.maxFramebufferHeight;
    }
    u32 GetMaxFramebufferWidth() const {
        return properties.limits.maxFramebufferWidth;
    }
    u32 GetMaxViewportHeight() const {
        return properties.limits.maxViewportDimensions[1];
    }
    u32 GetMaxViewportWidth() const {
        return properties.limits.maxViewportDimensions[0];
    }
    u32 GetMaxVertexInputBindingStride() const {
        return properties.limits.maxVertexInputBindingStride;
    }
    u32 GetMaxSamplerAllocationCount() const {
        // KosmicKrisp fails sampler creation past 1024 unique samplers whatever it reports.
        const u32 bine_reported = properties.limits.maxSamplerAllocationCount;
        return driver_id == vk::DriverId::eMesaKosmickrisp ? 1024u : bine_reported;
    }
    vk::SampleCountFlags GetDepthSampleCounts() const {
        return properties.limits.framebufferDepthSampleCounts &
               properties.limits.framebufferStencilSampleCounts;
    }
    vk::SampleCountFlags GetColorSampleCounts() const {
        return properties.limits.framebufferColorSampleCounts;
    }
    const vk::PhysicalDeviceMemoryProperties& GetMemoryProperties() const noexcept {
        return memory_properties;
    }
    const vk::PhysicalDeviceVulkan12Properties& GetVk12Properties() const noexcept {
        return vk12_props;
    }

    // Core features.
    bool IsStorageImageWriteWithoutFormatEnabled() const {
        return features.shaderStorageImageWriteWithoutFormat;
    }
    bool IsAnisotropicFilteringSupported() const {
        return features.samplerAnisotropy;
    }
    bool IsDepthBoundsSupported() const {
        return features.depthBounds;
    }
    bool IsShaderInt16Supported() const {
        return features.shaderInt16;
    }
    bool IsShaderInt64Supported() const {
        return features.shaderInt64;
    }
    bool IsShaderFloat64Supported() const {
        return features.shaderFloat64;
    }
    /// VK_EXT_descriptor_indexing enabled for the v2 bindless set (BB_V2_BINDLESS).
    bool SupportsBindless() const {
        return bindless;
    }
    /// VK_KHR_buffer_device_address enabled for the v2 per-draw table (BB_V2_TABLE).
    bool SupportsBufferDeviceAddress() const {
        return vk12_features.bufferDeviceAddress;
    }
    /// shaderDrawParameters (Vulkan 1.1) enabled: a v2 table module may read gl_DrawID.
    bool SupportsShaderDrawParameters() const {
        return vk11_features.shaderDrawParameters;
    }
    bool IsOcclusionQueryPrecise() const {
        return features.occlusionQueryPrecise;
    }
    bool IsInheritedQueriesSupported() const {
        return features.inheritedQueries;
    }
    bool IsGeometryStageSupported() const {
        return features.geometryShader;
    }
    bool IsTessellationSupported() const {
        return features.tessellationShader;
    }
    bool IsLogicOpSupported() const {
        return features.logicOp;
    }
    bool IsShaderFloat16Supported() const {
        return vk12_features.shaderFloat16;
    }
    /// Low latency (NVIDIA Reflex): VK_NV_low_latency2 with VK_KHR_present_id are enabled.
    bool HasLowLatency() const {
        return ext.low_latency2;
    }
    /// Low latency (AMD Anti-Lag 2): VK_AMD_anti_lag is enabled (not with VK_NV_low_latency2).
    bool HasAntiLag() const {
        return ext.anti_lag;
    }
    /// Buffers can be given the device address they had in an earlier session (the object motion
    /// buffers: shaders embedding their addresses stay the same, and cached, across sessions).
    bool HasBufferAddressReplay() const {
        return vk12_features.bufferDeviceAddressCaptureReplay;
    }
    bool HasPresentId() const {
        return ext.present_id;
    }
    bool IsShaderFloat16Enabled() const {
        return vk12_features.shaderFloat16;
    }
    bool IsShaderInt8Supported() const {
        return vk12_features.shaderInt8;
    }
    bool IsBufferInt64AtomicsSupported() const {
        return vk12_features.shaderBufferInt64Atomics;
    }
    bool IsSharedInt64AtomicsSupported() const {
        return vk12_features.shaderSharedInt64Atomics;
    }
    bool IsSubgroupSizeControlEnabled() const {
        return vk13_features.subgroupSizeControl;
    }
    /// requiredSubgroupSize=64 is only valid for the stages the implementation lists (AMD:
    /// compute, and on some drivers fragment; never the vertex/geometry/tessellation stages).
    bool IsSubgroupSize64Supported(vk::ShaderStageFlagBits bine_stage) const {
        return vk13_features.subgroupSizeControl && vk13_props.minSubgroupSize <= 64 &&
               vk13_props.maxSubgroupSize >= 64 &&
               bool(vk13_props.requiredSubgroupSizeStages & bine_stage);
    }
    /// requiredSubgroupSize=32 for BB_EMULATE_NV_LIMITS; the same stage restrictions apply
    /// (RADV lists fragment, compute, task and mesh, so its vertex-class stages cannot be forced).
    bool IsSubgroupSize32Supported(vk::ShaderStageFlagBits bine_stage) const {
        return vk13_features.subgroupSizeControl && vk13_props.minSubgroupSize <= 32 &&
               vk13_props.maxSubgroupSize >= 32 &&
               bool(vk13_props.requiredSubgroupSizeStages & bine_stage);
    }
    /// BB_EMULATE_NV_LIMITS: the device is treated as NVIDIA's (see vulkan/nv_emulation.h).
    bool EmulatesNvidiaLimits() const {
        return emulates_nv_limits;
    }
    /// Stage bit names of VkPhysicalDeviceSubgroupSizeControlProperties::
    /// requiredSubgroupSizeStages, for the startup line of the emulation.
    std::string RequiredSubgroupStagesString() const;

    /// True when both robustBufferAccess2 and nullDescriptor are enabled on the device (false
    /// with BB_ROBUSTNESS=0); set-0 VK_NULL_HANDLE storage-buffer binding relies on this.
    [[nodiscard]] bool IsRobustBufferAccess2Enabled() const noexcept {
        return robust_buffer_access2;
    }

    /// True when the Vulkan instance was created with validation layers enabled.
    [[nodiscard]] bool IsValidationEnabled() const noexcept {
        return validation_enabled;
    }

    /// VK_EXT_dynamic_rendering_unused_attachments enabled on the device.
    [[nodiscard]] bool HasDynamicRenderingUnusedAttachments() const noexcept {
        return ext.dynamic_rendering_unused_attachments;
    }

    // Extensions.
    bool IsMaintenance8Supported() const {
        return ext.maintenance_8;
    }
    bool IsDeviceFaultSupported() const {
        return ext.device_fault;
    }
    bool IsBufferMarkerSupported() const {
        return ext.buffer_marker;
    }
    bool IsAttachmentFeedbackLoopLayoutSupported() const {
        return ext.feedback_loop;
    }
    bool IsCustomBorderColorSupported() const {
        return ext.custom_border_color;
    }
    bool IsShaderStencilExportSupported() const {
        return ext.stencil_export;
    }
    bool IsDepthClipControlSupported() const {
        return ext.depth_clip_control;
    }
    bool IsDepthClipEnableSupported() const {
        return ext.depth_clip_enable;
    }
    bool IsDepthRangeUnrestrictedSupported() const {
        return ext.depth_range_unrestricted;
    }
    bool IsExtendedDynamicState3Supported() const {
        return ext.dynamic_state_3;
    }
    bool IsDynamicColorWriteMaskSupported() const {
        return ext.dynamic_state_3 && dynamic_color_write_mask;
    }
    bool IsDynamicDepthClipEnableSupported() const {
        return ext.dynamic_state_3 && dynamic_depth_clip_enable && ext.depth_clip_enable;
    }
    bool IsDynamicDepthClipNegativeOneToOneSupported() const {
        return ext.dynamic_state_3 && dynamic_depth_clip_negative_one_to_one &&
               ext.depth_clip_control;
    }
    bool IsDynamicDepthClampEnableSupported() const {
        return ext.dynamic_state_3 && dynamic_depth_clamp_enable;
    }
    /// VK_KHR_maintenance7: one dynamic-rendering instance may carry inline commands and
    /// executeCommands together, so a game's recorded secondary joins an open pass instead of
    /// forcing a pass break.
    bool HasMaintenance7() const noexcept {
        return ext.maintenance_7;
    }
    bool IsVertexInputDynamicState() const {
        return ext.vertex_input_dynamic_state;
    }
    bool IsGraphicsPipelineLibrarySupported() const noexcept {
        return ext.graphics_pipeline_library;
    }
    bool IsGplFastLinkingSupported() const noexcept {
        return ext.graphics_pipeline_library && gpl_fast_linking;
    }
    bool IsGplIndependentInterpolationSupported() const noexcept {
        return ext.graphics_pipeline_library && gpl_independent_interpolation;
    }
    bool IsMultiDrawSupported() const {
        return ext.multi_draw;
    }
    u32 MaxMultiDrawCount() const {
        return max_multi_draw_count;
    }
    bool IsFragmentShaderBarycentricSupported() const {
        return ext.barycentric;
    }
    bool IsAmdShaderExplicitVertexParameterSupported() const {
        return ext.explicit_vertex_parameter;
    }
    bool IsListRestartSupported() const {
        return ext.list_restart && list_restart;
    }
    bool IsPatchListRestartSupported() const {
        return ext.list_restart && patch_list_restart;
    }
    bool IsProvokingVertexSupported() const {
        return ext.provoking_vertex;
    }
    bool IsImageLoadStoreLodSupported() const {
        return ext.image_load_store_lod;
    }
    bool IsAmdGcnShaderSupported() const {
        return ext.amd_gcn_shader;
    }
    bool IsAmdShaderTrinaryMinMaxSupported() const {
        return ext.trinary_minmax;
    }
    bool IsShaderAtomicFloatBuffer32MinMaxSupported() const {
        return ext.atomic_float2 && atomic_float_buffer_minmax;
    }
    bool IsShaderAtomicFloatImage32MinMaxSupported() const {
        return ext.atomic_float2 && atomic_float_image_minmax;
    }
    bool IsWorkgroupMemoryExplicitLayoutSupported() const {
        return ext.workgroup_layout && workgroup_layout_16bit;
    }
    bool IsMixedDepthSamplesSupported() const {
        return ext.nv_mixed_samples || ext.amd_mixed_samples;
    }
    bool IsMixedAnySamplesSupported() const {
        return ext.amd_mixed_samples;
    }
    bool Is2dViewOf3dSupported() const {
        return ext.view_2d_of_3d && view_2d_of_3d;
    }
    bool IsImageViewMinLodSupported() const {
        return ext.image_view_min_lod;
    }
    bool IsBlockTexelViewSupported() const {
        return block_texel_view;
    }
    bool IsShaderSubgroupClockSupported() const {
        return ext.shader_clock && subgroup_clock;
    }
    /// Guest memory can be exported as a dma-buf (BbGuestMemory).
    bool IsGuestMemoryExportSupported() const {
        return ext.memory_fd && ext.dma_buf;
    }
    /// Host memory can be imported (VK_EXT_external_memory_host; BbGuestMemory).
    bool IsHostMemoryImportSupported() const {
        return ext.memory_host;
    }
    /// BB_GUEST_UNCACHED=1 (AMD, diagnostic): the GPU reads the game's memory past its caches
    /// (VK_AMD_device_coherent_memory), as NVIDIA reads imported host memory.
    bool IsGuestUncached() const {
        return ext.guest_uncached;
    }

    // Upscalers.
    /// FSR 4 v07 INT8/DOT4: Float16, Int8, Int16, int8 dot products, linear compute derivatives,
    /// extended storage image formats.
    bool IsFsr4Int8Supported() const {
        return vk12_features.shaderFloat16 && vk12_features.shaderInt8 && features.shaderInt16 &&
               vk13_features.shaderIntegerDotProduct && ext.compute_derivatives &&
               derivatives_linear && features.shaderStorageImageExtendedFormats;
    }
    /// FSR 4.1.1: INT8 model passes and VK_VALVE_shader_mixed_float_dot_product.
    bool IsFsr411Supported() const {
        return IsFsr4Int8Supported() && ext.mixed_float_dot;
    }
    /// FSR 4.1.1 with FP16 matrices (the FP8 variant emulated, for testing).
    bool IsFsr411MatrixSupported() const {
        return IsFsr411Supported() && ext.cooperative_matrix && vk12_features.vulkanMemoryModel &&
               vk13_features.subgroupSizeControl && vk13_features.computeFullSubgroups &&
               vk12_features.storageBuffer8BitAccess;
    }
    /// FSR 4.1.1's FP8 matrix variant (RDNA4).
    bool IsFsr411Fp8Supported() const {
        return IsFsr411MatrixSupported() && ext.float8;
    }
    /// FP8 cooperative matrices (RDNA4): AMD's own FP8 FSR 4 model (upscaler fsr_amd).
    bool IsFloat8MatrixSupported() const {
        return ext.float8;
    }

    // Memory.
    bool CanReportMemoryUsage() const {
        return ext.memory_budget;
    }
    /// Bytes in use in the heaps the port counts (device local; all on integrated GPUs).
    [[nodiscard]] u64 GetDeviceMemoryUsage() const;
    /// The driver's current budget of those heaps (other processes' use taken out).
    [[nodiscard]] u64 GetDeviceMemoryBudgetNow() const;
    /// What the port plans to use at most (taken at startup).
    [[nodiscard]] u64 GetTotalMemoryBudget() const {
        return total_memory_budget;
    }

    // Formats.
    /// `bine_format`, or a stand-in with the features when it lacks them.
    [[nodiscard]] vk::Format GetSupportedFormat(vk::Format bine_format,
                                                vk::FormatFeatureFlags2 bine_flags) const;
    /// True when the device offers `bine_flags` on `bine_format`.
    [[nodiscard]] bool IsFormatSupported(vk::Format bine_format, vk::FormatFeatureFlags2 bine_flags) const;
    /// vkGetPhysicalDeviceImageFormatProperties2 by its arguments: the driver call does not
    /// return quickly and a format's answer does not change, while an image of one is made for
    /// every guest surface (textures/image.cpp).
    [[nodiscard]] vk::ResultValue<vk::ImageFormatProperties2> GetImageFormatProperties(
        vk::Format bine_format, vk::ImageType bine_type, vk::ImageTiling bine_tiling, vk::ImageUsageFlags bine_usage,
        vk::ImageCreateFlags bine_flags) const;

private:
    struct ImageFormatKey {
        vk::Format format;
        vk::ImageType type;
        vk::ImageTiling tiling;
        vk::ImageUsageFlags usage;
        vk::ImageCreateFlags flags;
        bool operator==(const ImageFormatKey&) const = default;
    };
    struct ImageFormatKeyHash {
        std::size_t operator()(const ImageFormatKey& bine_key) const noexcept {
            const auto bine_mix = [](std::size_t bine_hash, u32 bine_value) {
                return bine_hash ^ (std::size_t(bine_value) + 0x9e3779b9u + (bine_hash << 6) + (bine_hash >> 2));
            };
            std::size_t bine_hash = 0;
            bine_hash = bine_mix(bine_hash, u32(bine_key.format));
            bine_hash = bine_mix(bine_hash, u32(bine_key.type));
            bine_hash = bine_mix(bine_hash, u32(bine_key.tiling));
            bine_hash = bine_mix(bine_hash, u32(static_cast<VkImageUsageFlags>(bine_key.usage)));
            bine_hash = bine_mix(bine_hash, u32(static_cast<VkImageCreateFlags>(bine_key.flags)));
            return bine_hash;
        }
    };
    struct ImageFormatValue {
        vk::Result result;
        vk::ImageFormatProperties properties;
    };

    Instance(const Frontend::WindowSystemInfo& bine_windowInfo, s32 bine_deviceIndex, bool bine_validation);
    void PickPhysicalDevice(s32 bine_deviceIndex);
    void ReadProperties();
    void CreateDevice();
    void CreateAllocator();
    void ComputeMemoryBudget();
    void ReadFormats();
    vk::FormatFeatureFlags2 FormatFeatures(vk::Format bine_format) const;

    /// Extensions enabled on the device.
    struct Extensions {
        bool maintenance_5, maintenance_7, maintenance_8, buffer_marker, feedback_loop,
            depth_range_unrestricted,
            dynamic_state_3, custom_border_color, depth_clip_control, depth_clip_enable,
            vertex_input_dynamic_state, list_restart, explicit_vertex_parameter, barycentric,
            provoking_vertex, stencil_export, image_load_store_lod, amd_gcn_shader,
            trinary_minmax, nv_mixed_samples, amd_mixed_samples, atomic_float, atomic_float2,
            workgroup_layout, view_2d_of_3d, image_view_min_lod, memory_budget, memory_fd,
            dma_buf, memory_host, compute_derivatives, mixed_float_dot, cooperative_matrix,
            float8, shader_clock, guest_uncached, present_id, low_latency2, anti_lag,
            device_fault, multi_draw, dynamic_rendering_unused_attachments,
            graphics_pipeline_library;
    };

    vk::UniqueInstance instance;
    vk::UniqueDebugUtilsMessengerEXT debug_callback;
    vk::PhysicalDevice physical_device;
    vk::UniqueDevice device;
    VmaAllocator allocator{};
    vk::Queue graphics_queue;
    vk::Queue readback_queue;
    u32 graphics_family = 0;
    u32 readback_family = NoFamily;
    u32 compute_family = NoFamily;
    vk::Queue async_compute_queue;
    mutable std::mutex async_compute_mutex;

    vk::PhysicalDeviceProperties properties;
    vk::PhysicalDeviceMemoryProperties memory_properties;
    vk::PhysicalDeviceVulkan11Properties vk11_props;
    vk::PhysicalDeviceVulkan12Properties vk12_props;
    vk::PhysicalDeviceVulkan13Properties vk13_props;
    vk::DriverId driver_id{};
    u32 subgroup_size = 0;
    bool emulates_nv_limits = false;
    u32 max_push_descriptors = 0;
    u32 max_multi_draw_count = 0;
    vk::PhysicalDeviceFeatures features;
    vk::PhysicalDeviceVulkan11Features vk11_features;
    vk::PhysicalDeviceVulkan12Features vk12_features;
    vk::PhysicalDeviceVulkan13Features vk13_features;
    Extensions ext{};
    // Features of extensions the renderer checks one by one.
    bool dynamic_color_write_mask = false;
    bool dynamic_depth_clip_enable = false;
    bool dynamic_depth_clip_negative_one_to_one = false;
    bool dynamic_depth_clamp_enable = false;
    bool bindless = false;
    bool list_restart = false;
    bool patch_list_restart = false;
    bool atomic_float_buffer_minmax = false;
    bool atomic_float_image_minmax = false;
    bool workgroup_layout_16bit = false;
    bool view_2d_of_3d = false;
    bool subgroup_clock = false;
    bool derivatives_linear = false;
    bool block_texel_view = false;
    bool robust_buffer_access2 = false;
    bool validation_enabled = false;
    bool gpl_fast_linking = false;
    bool gpl_independent_interpolation = false;

    std::vector<std::string> available_extensions;
    std::unordered_map<vk::Format, vk::FormatFeatureFlags2> format_features;
    mutable std::mutex image_format_mutex;
    mutable std::unordered_map<ImageFormatKey, ImageFormatValue, ImageFormatKeyHash>
        image_format_cache;
    std::vector<u32> counted_heaps; ///< the heaps of the usage and budget figures
    u64 total_memory_budget = 0;
};

/// Memory statistics: device-local VMA blocks and the allocations in them (the difference is
/// free space VMA keeps).
void VmaDeviceUsage(u64& bine_blockBytes, u64& bine_allocationBytes);
void VmaDeviceBudget(u64& bine_usageBytes, u64& bine_budgetBytes); ///< the driver's VRAM usage, budget

} // namespace Vulkan
