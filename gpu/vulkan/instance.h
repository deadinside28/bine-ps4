// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport vulkan: thin C++ adapter over `bine-sdk/include/bine/gpu_vulkan_abi.h` for `Instance`.
// All handle, queue, limit, feature, and extension queries read inline from the cached C99 POD
// `BineVkDeviceCaps` snapshot (~0 ns overhead, zero direct C++ includes of `bine`).
#pragma once

#include <array>
#include <cstdlib>
#include <mutex>
#include <string>
#include <string_view>

#include <bine/gpu_vulkan_abi.h>

#ifndef BINE_VK_FEAT_DYNAMIC_POLYGON_MODE
#define BINE_VK_FEAT_DYNAMIC_POLYGON_MODE (1ull << 46)
#endif
#ifndef BINE_VK_FEAT_DYNAMIC_PROVOKING_VERTEX
#define BINE_VK_FEAT_DYNAMIC_PROVOKING_VERTEX (1ull << 47)
#endif

#include "common/types.h"
#include "shim/bb_env.h"
#include "vulkan/platform.h"

namespace Frontend {
class WindowSDL;
struct WindowSystemInfo;
} // namespace Frontend

VK_DEFINE_HANDLE(VmaAllocator)

namespace Vulkan {

class Instance {
public:
    [[nodiscard]] BineVkInstanceHandle RawAbiHandle() const noexcept { return AbiHandle(); }
    Instance(Frontend::WindowSDL& bine_window, s32 bine_deviceIndex, bool bine_validation = false);
    Instance(s32 bine_deviceIndex, bool bine_validation);
    ~Instance();
    Instance(const Instance&) = delete;
    Instance& operator=(const Instance&) = delete;

    [[nodiscard]] BineVkInstanceHandle AbiHandle() const noexcept {
        return handle_;
    }

    vk::Instance GetInstance() const noexcept {
        return vk::Instance{static_cast<VkInstance>(caps_.instance)};
    }
    vk::Device GetDevice() const noexcept {
        return vk::Device{static_cast<VkDevice>(caps_.device)};
    }
    vk::PhysicalDevice GetPhysicalDevice() const noexcept {
        return vk::PhysicalDevice{static_cast<VkPhysicalDevice>(caps_.physical_device)};
    }
    VmaAllocator GetAllocator() const noexcept {
        return reinterpret_cast<VmaAllocator>(caps_.allocator);
    }

    // Queues.
    static constexpr u32 NoFamily = ~0u;
    u32 GetGraphicsQueueFamilyIndex() const noexcept {
        return caps_.graphics_family;
    }
    u32 GetPresentQueueFamilyIndex() const noexcept {
        return caps_.present_family;
    }
    vk::Queue GetGraphicsQueue() const noexcept {
        return vk::Queue{static_cast<VkQueue>(caps_.graphics_queue)};
    }
    vk::Queue GetPresentQueue() const noexcept {
        return vk::Queue{static_cast<VkQueue>(caps_.present_queue)};
    }
    vk::Queue GetReadbackQueue() const noexcept {
        return vk::Queue{static_cast<VkQueue>(caps_.readback_queue)};
    }
    u32 GetReadbackQueueFamilyIndex() const noexcept {
        return caps_.readback_family;
    }
    vk::Queue GetAsyncComputeQueue() const noexcept {
        return vk::Queue{static_cast<VkQueue>(caps_.async_compute_queue)};
    }
    u32 GetComputeQueueFamilyIndex() const noexcept {
        return caps_.compute_family;
    }
    struct AsyncComputeLock {
        const BineGpuVulkanApi* api{nullptr};
        BineVkInstanceHandle handle{nullptr};
        void lock() const noexcept {
            if (api != nullptr && api->instance_lock_async_compute != nullptr &&
                handle != nullptr) {
                api->instance_lock_async_compute(handle);
            }
        }
        void unlock() const noexcept {
            if (api != nullptr && api->instance_unlock_async_compute != nullptr &&
                handle != nullptr) {
                api->instance_unlock_async_compute(handle);
            }
        }
    };
    AsyncComputeLock& AsyncComputeMutex() const noexcept {
        return async_compute_lock_;
    }

    const vk::PhysicalDeviceProperties& GetProperties() const noexcept {
        return properties_;
    }
    u32 GetVendorID() const noexcept {
        return caps_.vendor_id;
    }
    vk::DriverId GetDriverID() const noexcept {
        return static_cast<vk::DriverId>(caps_.driver_id);
    }
    u32 ApiVersion() const noexcept {
        return caps_.api_version;
    }
    bool IsAmdGfx8() const noexcept {
        return HasFeat(BINE_VK_FEAT_IS_AMD_GFX8);
    }
    bool IsIntegrated() const noexcept {
        return HasFeat(BINE_VK_FEAT_IS_INTEGRATED);
    }

    // Limits.
    float MaxSamplerAnisotropy() const noexcept {
        return caps_.max_sampler_anisotropy;
    }
    float MaxSamplerLodBias() const noexcept {
        return caps_.max_sampler_lod_bias;
    }
    u32 MaxComputeSharedMemorySize() const noexcept {
        return caps_.max_compute_shared_memory_size;
    }
    u32 SubgroupSize() const noexcept {
        return caps_.subgroup_size;
    }
    u32 SubgroupSize(vk::ShaderStageFlagBits stage) const noexcept {
        const u32 bine_forced = ForcedWaveSize(stage);
        if (bine_forced != 0) {
            return bine_forced;
        }
        if (EmulatesNvidiaLimits()) {
            return IsSubgroupSize32Supported(stage) ? 32u : caps_.native_subgroup_size;
        }
        return IsSubgroupSize64Supported(stage) ? 64u : caps_.native_subgroup_size;
    }
    u32 ForcedWaveSize(vk::ShaderStageFlagBits stage) const noexcept {
        return api_->instance_forced_wave_size(
            handle_, static_cast<uint32_t>(static_cast<VkShaderStageFlagBits>(stage)));
    }
    bool ForcesComputeWave64(u64 program_hash) const noexcept {
        return api_->instance_forces_compute_wave64(handle_, program_hash) != 0;
    }
    u32 ComputeSubgroupSize(u64 program_hash) const noexcept {
        return api_->instance_compute_subgroup_size(handle_, program_hash);
    }
    bool CanAutoWave32(vk::ShaderStageFlagBits stage) const noexcept {
        return ForcedWaveSize(stage) == 0 && !EmulatesNvidiaLimits() &&
               SubgroupSize(stage) != 32u && IsSubgroupSize32Supported(stage);
    }
    bool CanAutoComputeWave32(u64 program_hash) const noexcept {
        return !ForcesComputeWave64(program_hash) &&
               CanAutoWave32(vk::ShaderStageFlagBits::eCompute);
    }
    vk::DeviceSize NonCoherentAtomSize() const noexcept {
        return caps_.non_coherent_atom_size;
    }
    vk::DeviceSize StorageMinAlignment() const noexcept {
        return caps_.min_storage_buffer_offset_alignment;
    }
    vk::DeviceSize UniformMinAlignment() const noexcept {
        return caps_.min_uniform_buffer_offset_alignment;
    }
    u32 MaxPushDescriptors() const noexcept {
        return caps_.max_push_descriptors;
    }
    u32 MaxPushConstants() const noexcept {
        return caps_.max_push_constants_size;
    }
    u32 GetMaxFramebufferHeight() const noexcept {
        return caps_.max_framebuffer_height;
    }
    u32 GetMaxFramebufferWidth() const noexcept {
        return caps_.max_framebuffer_width;
    }
    u32 GetMaxViewportHeight() const noexcept {
        return caps_.max_viewport_height;
    }
    u32 GetMaxViewportWidth() const noexcept {
        return caps_.max_viewport_width;
    }
    u32 GetMaxVertexInputBindingStride() const noexcept {
        return caps_.max_vertex_input_binding_stride;
    }
    u32 GetMaxSamplerAllocationCount() const noexcept {
        return caps_.max_sampler_allocation_count;
    }
    vk::SampleCountFlags GetDepthSampleCounts() const noexcept {
        return static_cast<vk::SampleCountFlags>(caps_.depth_sample_counts);
    }
    vk::SampleCountFlags GetColorSampleCounts() const noexcept {
        return static_cast<vk::SampleCountFlags>(caps_.color_sample_counts);
    }
    const vk::PhysicalDeviceMemoryProperties& GetMemoryProperties() const noexcept {
        return memory_properties_;
    }
    const vk::PhysicalDeviceVulkan12Properties& GetVk12Properties() const noexcept {
        return vk12_props_;
    }

    // Core features.
    bool IsStorageImageWriteWithoutFormatEnabled() const noexcept {
        return HasFeat(BINE_VK_FEAT_STORAGE_IMAGE_WRITE_WITHOUT_FMT);
    }
    bool IsAnisotropicFilteringSupported() const noexcept {
        return HasFeat(BINE_VK_FEAT_SAMPLER_ANISOTROPY);
    }
    bool IsDepthBoundsSupported() const noexcept {
        return HasFeat(BINE_VK_FEAT_DEPTH_BOUNDS);
    }
    bool IsShaderInt16Supported() const noexcept {
        return HasFeat(BINE_VK_FEAT_SHADER_INT16);
    }
    bool IsShaderInt64Supported() const noexcept {
        return HasFeat(BINE_VK_FEAT_SHADER_INT64);
    }
    bool IsShaderFloat64Supported() const noexcept {
        return HasFeat(BINE_VK_FEAT_SHADER_FLOAT64);
    }
    bool SupportsBindless() const noexcept {
        return HasFeat(BINE_VK_FEAT_BINDLESS);
    }
    bool SupportsBufferDeviceAddress() const noexcept {
        return HasFeat(BINE_VK_FEAT_BUFFER_DEVICE_ADDRESS);
    }
    bool SupportsShaderDrawParameters() const noexcept {
        return HasFeat(BINE_VK_FEAT_SHADER_DRAW_PARAMETERS);
    }
    bool IsOcclusionQueryPrecise() const noexcept {
        return HasFeat(BINE_VK_FEAT_OCCLUSION_QUERY_PRECISE);
    }
    bool IsInheritedQueriesSupported() const noexcept {
        return HasFeat(BINE_VK_FEAT_INHERITED_QUERIES);
    }
    bool IsGeometryStageSupported() const noexcept {
        return HasFeat(BINE_VK_FEAT_GEOMETRY_SHADER);
    }
    bool IsTessellationSupported() const noexcept {
        return HasFeat(BINE_VK_FEAT_TESSELLATION_SHADER);
    }
    bool IsLogicOpSupported() const noexcept {
        return HasFeat(BINE_VK_FEAT_LOGIC_OP);
    }
    bool IsShaderFloat16Supported() const noexcept {
        return HasFeat(BINE_VK_FEAT_SHADER_FLOAT16);
    }
    bool HasLowLatency() const noexcept {
        return HasExt(BINE_VK_EXT_LOW_LATENCY2);
    }
    bool HasAntiLag() const noexcept {
        return HasExt(BINE_VK_EXT_ANTI_LAG);
    }
    bool HasBufferAddressReplay() const noexcept {
        return HasFeat(BINE_VK_FEAT_BUFFER_ADDRESS_REPLAY);
    }
    bool HasPresentId() const noexcept {
        return HasExt(BINE_VK_EXT_PRESENT_ID);
    }
    bool IsShaderFloat16Enabled() const noexcept {
        return HasFeat(BINE_VK_FEAT_SHADER_FLOAT16);
    }
    bool IsShaderInt8Supported() const noexcept {
        return HasFeat(BINE_VK_FEAT_SHADER_INT8);
    }
    bool IsBufferInt64AtomicsSupported() const noexcept {
        return HasFeat(BINE_VK_FEAT_BUFFER_INT64_ATOMICS);
    }
    bool IsSharedInt64AtomicsSupported() const noexcept {
        return HasFeat(BINE_VK_FEAT_SHARED_INT64_ATOMICS);
    }
    bool IsSubgroupSizeControlEnabled() const noexcept {
        return HasFeat(BINE_VK_FEAT_SUBGROUP_SIZE_CONTROL);
    }
    bool IsSubgroupSize32Supported(vk::ShaderStageFlagBits bine_stage) const noexcept {
        return SupportsForcedSubgroupLanes(32u, bine_stage);
    }
    bool IsSubgroupSize64Supported(vk::ShaderStageFlagBits bine_stage) const noexcept {
        return SupportsForcedSubgroupLanes(64u, bine_stage);
    }
    bool EmulatesNvidiaLimits() const noexcept {
        return HasFeat(BINE_VK_FEAT_EMULATES_NV_LIMITS);
    }
    std::string RequiredSubgroupStagesString() const;

    [[nodiscard]] bool IsRobustBufferAccess2Enabled() const noexcept {
        return HasFeat(BINE_VK_FEAT_ROBUST_BUFFER_ACCESS2);
    }
    [[nodiscard]] bool IsValidationEnabled() const noexcept {
        return HasFeat(BINE_VK_FEAT_VALIDATION_ENABLED);
    }
    [[nodiscard]] bool HasDynamicRenderingUnusedAttachments() const noexcept {
        return HasExt(BINE_VK_EXT_DYNAMIC_RENDERING_UNUSED_ATTACH);
    }

    // Extensions.
    bool IsMaintenance8Supported() const noexcept {
        return HasExt(BINE_VK_EXT_MAINTENANCE_8);
    }
    bool IsDeviceFaultSupported() const noexcept {
        return HasExt(BINE_VK_EXT_DEVICE_FAULT);
    }
    bool IsBufferMarkerSupported() const noexcept {
        return HasExt(BINE_VK_EXT_BUFFER_MARKER);
    }
    [[nodiscard]] bool IsBufferMarker2Supported() const noexcept {
        return HasFeat(BINE_VK_FEAT_BUFFER_MARKER_2);
    }
    bool IsAttachmentFeedbackLoopLayoutSupported() const noexcept {
        return HasExt(BINE_VK_EXT_FEEDBACK_LOOP);
    }
    bool IsCustomBorderColorSupported() const noexcept {
        return HasExt(BINE_VK_EXT_CUSTOM_BORDER_COLOR);
    }
    bool IsShaderStencilExportSupported() const noexcept {
        return HasExt(BINE_VK_EXT_STENCIL_EXPORT);
    }
    bool IsDepthClipControlSupported() const noexcept {
        return HasExt(BINE_VK_EXT_DEPTH_CLIP_CONTROL);
    }
    bool IsDepthClipEnableSupported() const noexcept {
        return HasExt(BINE_VK_EXT_DEPTH_CLIP_ENABLE);
    }
    bool IsDepthRangeUnrestrictedSupported() const noexcept {
        return HasExt(BINE_VK_EXT_DEPTH_RANGE_UNRESTRICTED);
    }
    bool IsExtendedDynamicState3Supported() const noexcept {
        return HasExt(BINE_VK_EXT_DYNAMIC_STATE_3);
    }
    bool IsDynamicColorWriteMaskSupported() const noexcept {
        return HasExt(BINE_VK_EXT_DYNAMIC_STATE_3) &&
               HasFeat(BINE_VK_FEAT_DYNAMIC_COLOR_WRITE_MASK);
    }
    bool IsDynamicDepthClipEnableSupported() const noexcept {
        return HasExt(BINE_VK_EXT_DYNAMIC_STATE_3) &&
               HasFeat(BINE_VK_FEAT_DYNAMIC_DEPTH_CLIP_ENABLE) &&
               HasExt(BINE_VK_EXT_DEPTH_CLIP_ENABLE);
    }
    bool IsDynamicDepthClipNegativeOneToOneSupported() const noexcept {
        return HasExt(BINE_VK_EXT_DYNAMIC_STATE_3) &&
               HasFeat(BINE_VK_FEAT_DYNAMIC_DEPTH_CLIP_NEG_ONE_ONE) &&
               HasExt(BINE_VK_EXT_DEPTH_CLIP_CONTROL);
    }
    bool IsDynamicDepthClampEnableSupported() const noexcept {
        return HasExt(BINE_VK_EXT_DYNAMIC_STATE_3) &&
               HasFeat(BINE_VK_FEAT_DYNAMIC_DEPTH_CLAMP_ENABLE);
    }
    bool IsDynamicPolygonModeSupported() const noexcept {
        return HasExt(BINE_VK_EXT_DYNAMIC_STATE_3) && HasFeat(BINE_VK_FEAT_DYNAMIC_POLYGON_MODE);
    }
    bool IsDynamicProvokingVertexModeSupported() const noexcept {
        return HasExt(BINE_VK_EXT_DYNAMIC_STATE_3) &&
               HasFeat(BINE_VK_FEAT_DYNAMIC_PROVOKING_VERTEX) &&
               HasExt(BINE_VK_EXT_PROVOKING_VERTEX);
    }
    bool IsGplEds3Supported() const noexcept {
        return IsDynamicPolygonModeSupported() && IsDynamicDepthClampEnableSupported() &&
               IsDynamicDepthClipEnableSupported() &&
               IsDynamicDepthClipNegativeOneToOneSupported() &&
               IsDynamicProvokingVertexModeSupported();
    }
    bool HasMaintenance7() const noexcept {
        return HasExt(BINE_VK_EXT_MAINTENANCE_7);
    }
    bool IsVertexInputDynamicState() const noexcept {
        return HasExt(BINE_VK_EXT_VERTEX_INPUT_DYNAMIC_STATE);
    }
    bool IsGraphicsPipelineLibrarySupported() const noexcept {
        return HasExt(BINE_VK_EXT_GRAPHICS_PIPELINE_LIBRARY);
    }
    bool IsGplFastLinkingSupported() const noexcept {
        return HasExt(BINE_VK_EXT_GRAPHICS_PIPELINE_LIBRARY) &&
               HasFeat(BINE_VK_FEAT_GPL_FAST_LINKING);
    }
    bool IsGplIndependentInterpolationSupported() const noexcept {
        return HasExt(BINE_VK_EXT_GRAPHICS_PIPELINE_LIBRARY) &&
               HasFeat(BINE_VK_FEAT_GPL_INDEPENDENT_INTERPOLATION);
    }
    bool IsMultiDrawSupported() const noexcept {
        return HasExt(BINE_VK_EXT_MULTI_DRAW);
    }
    u32 MaxMultiDrawCount() const noexcept {
        return caps_.max_multi_draw_count;
    }
    bool IsFragmentShaderBarycentricSupported() const noexcept {
        return HasExt(BINE_VK_EXT_BARYCENTRIC);
    }
    bool IsAmdShaderExplicitVertexParameterSupported() const noexcept {
        return HasExt(BINE_VK_EXT_EXPLICIT_VERTEX_PARAMETER);
    }
    bool IsListRestartSupported() const noexcept {
        return HasExt(BINE_VK_EXT_LIST_RESTART) && HasFeat(BINE_VK_FEAT_LIST_RESTART);
    }
    bool IsPatchListRestartSupported() const noexcept {
        return HasExt(BINE_VK_EXT_LIST_RESTART) && HasFeat(BINE_VK_FEAT_PATCH_LIST_RESTART);
    }
    bool IsProvokingVertexSupported() const noexcept {
        return HasExt(BINE_VK_EXT_PROVOKING_VERTEX);
    }
    bool IsImageLoadStoreLodSupported() const noexcept {
        return HasExt(BINE_VK_EXT_IMAGE_LOAD_STORE_LOD);
    }
    bool IsAmdGcnShaderSupported() const noexcept {
        return HasExt(BINE_VK_EXT_AMD_GCN_SHADER);
    }
    bool IsAmdShaderTrinaryMinMaxSupported() const noexcept {
        return HasExt(BINE_VK_EXT_TRINARY_MINMAX);
    }
    bool IsShaderAtomicFloatBuffer32MinMaxSupported() const noexcept {
        return HasExt(BINE_VK_EXT_ATOMIC_FLOAT2) &&
               HasFeat(BINE_VK_FEAT_ATOMIC_FLOAT_BUFFER_MINMAX);
    }
    bool IsShaderAtomicFloatImage32MinMaxSupported() const noexcept {
        return HasExt(BINE_VK_EXT_ATOMIC_FLOAT2) &&
               HasFeat(BINE_VK_FEAT_ATOMIC_FLOAT_IMAGE_MINMAX);
    }
    bool IsWorkgroupMemoryExplicitLayoutSupported() const noexcept {
        return HasExt(BINE_VK_EXT_WORKGROUP_LAYOUT) &&
               HasFeat(BINE_VK_FEAT_WORKGROUP_LAYOUT_16BIT);
    }
    bool IsMixedDepthSamplesSupported() const noexcept {
        return HasExt(BINE_VK_EXT_NV_MIXED_SAMPLES) || HasExt(BINE_VK_EXT_AMD_MIXED_SAMPLES);
    }
    bool IsMixedAnySamplesSupported() const noexcept {
        return HasExt(BINE_VK_EXT_AMD_MIXED_SAMPLES);
    }
    bool Is2dViewOf3dSupported() const noexcept {
        return HasExt(BINE_VK_EXT_VIEW_2D_OF_3D) && HasFeat(BINE_VK_FEAT_VIEW_2D_OF_3D);
    }
    bool IsImageViewMinLodSupported() const noexcept {
        return HasExt(BINE_VK_EXT_IMAGE_VIEW_MIN_LOD);
    }
    bool IsBlockTexelViewSupported() const noexcept {
        return HasFeat(BINE_VK_FEAT_BLOCK_TEXEL_VIEW);
    }
    bool IsShaderSubgroupClockSupported() const noexcept {
        return HasExt(BINE_VK_EXT_SHADER_CLOCK) && HasFeat(BINE_VK_FEAT_SUBGROUP_CLOCK);
    }
    bool IsGuestMemoryExportSupported() const noexcept {
        return HasExt(BINE_VK_EXT_MEMORY_FD) && HasExt(BINE_VK_EXT_DMA_BUF);
    }
    bool IsHostMemoryImportSupported() const noexcept {
        return HasExt(BINE_VK_EXT_MEMORY_HOST);
    }
    bool IsGuestUncached() const noexcept {
        return HasExt(BINE_VK_EXT_GUEST_UNCACHED);
    }

    // Upscalers.
    bool IsFsr4Int8Supported() const noexcept {
        constexpr u64 kReqFeats = BINE_VK_FEAT_SHADER_FLOAT16 | BINE_VK_FEAT_SHADER_INT8 |
                                  BINE_VK_FEAT_SHADER_INT16 |
                                  BINE_VK_FEAT_SHADER_INTEGER_DOT_PRODUCT |
                                  BINE_VK_FEAT_STORAGE_IMAGE_EXTENDED_FORMATS |
                                  BINE_VK_FEAT_DERIVATIVES_LINEAR;
        return (caps_.core_feature_flags & kReqFeats) == kReqFeats &&
               HasExt(BINE_VK_EXT_COMPUTE_DERIVATIVES);
    }
    bool IsFsr411Supported() const noexcept {
        return IsFsr4Int8Supported() && HasExt(BINE_VK_EXT_MIXED_FLOAT_DOT);
    }
    bool IsFsr411MatrixSupported() const noexcept {
        constexpr u64 kMatFeats = BINE_VK_FEAT_VULKAN_MEMORY_MODEL |
                                  BINE_VK_FEAT_SUBGROUP_SIZE_CONTROL |
                                  BINE_VK_FEAT_COMPUTE_FULL_SUBGROUPS |
                                  BINE_VK_FEAT_STORAGE_BUFFER_8BIT;
        return IsFsr411Supported() && HasExt(BINE_VK_EXT_COOPERATIVE_MATRIX) &&
               (caps_.core_feature_flags & kMatFeats) == kMatFeats;
    }
    bool IsFsr411Fp8Supported() const noexcept {
        return IsFsr411MatrixSupported() && HasExt(BINE_VK_EXT_FLOAT8);
    }
    bool IsFloat8MatrixSupported() const noexcept {
        return HasExt(BINE_VK_EXT_FLOAT8);
    }

    // Memory.
    bool CanReportMemoryUsage() const noexcept {
        return HasExt(BINE_VK_EXT_MEMORY_BUDGET);
    }
    [[nodiscard]] u64 GetDeviceMemoryUsage() const {
        return api_->instance_get_device_memory_usage(handle_);
    }
    [[nodiscard]] u64 GetDeviceMemoryBudgetNow() const {
        return api_->instance_get_device_memory_budget_now(handle_);
    }
    [[nodiscard]] u64 GetTotalMemoryBudget() const noexcept {
        return caps_.total_memory_budget;
    }

    // Formats.
    [[nodiscard]] vk::Format GetSupportedFormat(vk::Format bine_format,
                                                vk::FormatFeatureFlags2 bine_flags) const {
        if (IsFormatSupported(bine_format, bine_flags)) [[likely]] {
            return bine_format;
        }
        return static_cast<vk::Format>(api_->instance_get_supported_format(
            handle_, static_cast<uint32_t>(bine_format),
            static_cast<uint64_t>(static_cast<VkFormatFeatureFlags2>(bine_flags))));
    }
    [[nodiscard]] bool IsFormatSupported(vk::Format bine_format,
                                         vk::FormatFeatureFlags2 bine_flags) const {
        if (bine_format == vk::Format::eUndefined) {
            return true;
        }
        const u32 idx = static_cast<u32>(bine_format);
        if (idx < kFastFormatCount &&
            ((fast_format_valid_[idx >> 6] & (1ull << (idx & 63u))) != 0ull)) [[likely]] {
            const u64 req = static_cast<u64>(static_cast<VkFormatFeatureFlags2>(bine_flags));
            return (fast_format_features_[idx] & req) == req;
        }
        return api_->instance_is_format_supported(
                   handle_, idx,
                   static_cast<uint64_t>(static_cast<VkFormatFeatureFlags2>(bine_flags))) != 0;
    }
    [[nodiscard]] vk::ResultValue<vk::ImageFormatProperties2> GetImageFormatProperties(
        vk::Format bine_format, vk::ImageType bine_type, vk::ImageTiling bine_tiling,
        vk::ImageUsageFlags bine_usage, vk::ImageCreateFlags bine_flags) const;

private:
    static constexpr u32 kFastFormatCount = 256u;

    Instance(const Frontend::WindowSystemInfo& bine_windowInfo, s32 bine_deviceIndex,
             bool bine_validation);

    [[nodiscard]] bool HasFeat(u64 bit) const noexcept {
        return (caps_.core_feature_flags & bit) != 0ull;
    }
    [[nodiscard]] bool HasExt(u64 bit) const noexcept {
        return (caps_.ext_flags & bit) != 0ull;
    }
    [[nodiscard]] bool SupportsForcedSubgroupLanes(
        u32 lanes, vk::ShaderStageFlagBits stage) const noexcept {
        const u32 bit = static_cast<u32>(static_cast<VkShaderStageFlagBits>(stage));
        return HasFeat(BINE_VK_FEAT_SUBGROUP_SIZE_CONTROL) && caps_.min_subgroup_size <= lanes &&
               caps_.max_subgroup_size >= lanes &&
               (caps_.required_subgroup_size_stages & bit) != 0u;
    }

    const BineGpuVulkanApi* api_{nullptr};
    BineVkInstanceHandle handle_{nullptr};
    BineVkDeviceCaps caps_{};
    vk::PhysicalDeviceProperties properties_{};
    vk::PhysicalDeviceMemoryProperties memory_properties_{};
    vk::PhysicalDeviceVulkan12Properties vk12_props_{};
    std::array<u64, kFastFormatCount> fast_format_features_{};
    std::array<u64, kFastFormatCount / 64u> fast_format_valid_{};
    mutable AsyncComputeLock async_compute_lock_{};
};

void VmaDeviceUsage(u64& bine_blockBytes, u64& bine_allocationBytes);
void VmaDeviceBudget(u64& bine_usageBytes, u64& bine_budgetBytes);

} // namespace Vulkan
