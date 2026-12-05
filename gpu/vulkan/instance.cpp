// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "vulkan/instance.h"
#include "render/v2_ready.h"
#include "shim/bb_env.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <string_view>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <execinfo.h>

#include <fmt/ranges.h>
#include <vk_mem_alloc.h>

#include "bbport_toggles.h"
#include "render/gcn_to_vk.h"
#include "render/shader_stats.h"
#include "shader/abi_v2/bindless.h"
#include "sdl_window.h"
#include "upscale/vk_dlss.h"
#include "vulkan/nv_emulation.h"

namespace Vulkan {

namespace {

/// BB_VRAM_LIMIT_MB=N (tests): the driver's VRAM budget taken as at most N MiB, at startup and
/// while the game runs, so the texture collector and VRAM copies behave as on a smaller card
/// (a 6 GB GTX 1660 Ti reports ~5600). Allocations themselves are not limited.
u64 VramLimit() {
    static const u64 bine_limit = [] {
        const char* bine_env = bb_env("BB_VRAM_LIMIT_MB");
        const u64 bine_mib = bine_env && *bine_env ? std::strtoull(bine_env, nullptr, 10) : 0;
        if (bine_mib != 0) {
            std::printf("GPU: VRAM budget limited to %llu MiB (BB_VRAM_LIMIT_MB)\n",
                        (unsigned long long)bine_mib);
        }
        return bine_mib << 20;
    }();
    return bine_limit;
}

/// BB_IMITATE_NVIDIA=1 (tests on AMD): the port takes this GPU for NVIDIA's (a Pascal GTX 1060,
/// driver 5xx/6xx) wherever its code asks what the GPU can do: NVIDIA's driver ID (the shader
/// profile's NVIDIA paths), without the AMD extensions NVIDIA lacks and the barycentrics Pascal
/// lacks, NVIDIA's buffer offset alignments and format features, and unless set otherwise
/// BB_GUEST_UNCACHED=1 (the GPU reads the game's memory past its caches, as NVIDIA's imported
/// host memory), BB_VRAM_LIMIT_MB=5600 (a 6 GB card) and BB_BREADCRUMB_READS=1. The game's memory
/// stays in dma-bufs (NVIDIA imports host memory: on amdgpu its userptr revalidates every page at
/// each submission, ~0.4 FPS).
bool ImitateNvidia() {
    static const bool bine_on = [] {
        const char* bine_env = bb_env("BB_IMITATE_NVIDIA");
        if (!bine_env || bine_env[0] != '1') {
            return false;
        }
        setenv("BB_GUEST_UNCACHED", "1", 0);
        setenv("BB_VRAM_LIMIT_MB", "5600", 0);
        setenv("BB_BREADCRUMB_READS", "1", 0);
        std::printf("GPU: imitating NVIDIA (GTX 1060, Pascal): driver ID, extensions, alignments, "
                    "formats; guest memory uncached for the GPU (BB_IMITATE_NVIDIA)\n");
        return true;
    }();
    return bine_on;
}

/// Extensions NVIDIA's driver does not have (a GTX 1060/RTX 4050 log: "Extension ... unavailable"),
/// and the barycentrics Pascal has not.
constexpr std::array<std::string_view, 8> NvidiaMissingExtensions = {
    VK_AMD_SHADER_EXPLICIT_VERTEX_PARAMETER_EXTENSION_NAME, VK_EXT_SHADER_STENCIL_EXPORT_EXTENSION_NAME,
    VK_AMD_SHADER_IMAGE_LOAD_STORE_LOD_EXTENSION_NAME,      VK_AMD_GCN_SHADER_EXTENSION_NAME,
    VK_AMD_SHADER_TRINARY_MINMAX_EXTENSION_NAME,            VK_AMD_MIXED_ATTACHMENT_SAMPLES_EXTENSION_NAME,
    VK_EXT_SHADER_ATOMIC_FLOAT_2_EXTENSION_NAME,            VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME,
};

/// Format features NVIDIA's driver lacks (the same log's "lacks { ... }" warnings).
vk::FormatFeatureFlags2 NvidiaMissingFeatures(vk::Format bine_format) {
    using F = vk::FormatFeatureFlagBits2;
    const vk::FormatFeatureFlags2 bine_storage =
        F::eStorageImage | F::eStorageReadWithoutFormat | F::eStorageWriteWithoutFormat;
    const vk::FormatFeatureFlags2 bine_copy = F::eTransferSrc | F::eTransferDst;
    switch (bine_format) {
    case vk::Format::eR8Srgb:
        return F::eColorAttachment;
    case vk::Format::eR8G8Srgb:
        return F::eSampledImage | F::eColorAttachment | bine_copy;
    case vk::Format::eA2B10G10R10SnormPack32:
    case vk::Format::eA2B10G10R10SintPack32:
        return F::eSampledImage | bine_storage | F::eColorAttachment | bine_copy;
    case vk::Format::eR32G32B32Uint:
    case vk::Format::eR32G32B32Sint:
    case vk::Format::eR32G32B32Sfloat:
        return F::eSampledImage | bine_copy;
    case vk::Format::eR5G6B5UnormPack16:
    case vk::Format::eA1R5G5B5UnormPack16:
        return bine_storage;
    case vk::Format::eR5G5B5A1UnormPack16:
    case vk::Format::eB4G4R4A4UnormPack16:
        return bine_storage | F::eColorAttachment;
    case vk::Format::eD16UnormS8Uint:
        return F::eDepthStencilAttachment;
    default:
        return {};
    }
}

u64 LargestDeviceLocalHeap(const vk::PhysicalDeviceMemoryProperties& bine_memory) {
    u64 bine_largest = 0;
    for (u32 bine_i = 0; bine_i < bine_memory.memoryHeapCount; ++bine_i) {
        if (bine_memory.memoryHeaps[bine_i].flags & vk::MemoryHeapFlagBits::eDeviceLocal) {
            bine_largest = std::max<u64>(bine_largest, bine_memory.memoryHeaps[bine_i].size);
        }
    }
    return bine_largest;
}

/// How good a GPU is for the port: the API version first, then discrete over integrated, real
/// hardware over software renderers (they report system memory as device local), then VRAM.
std::tuple<bool, bool, bool, u64> Rank(vk::PhysicalDevice bine_device) {
    const auto bine_props = bine_device.getProperties();
    return {bine_props.apiVersion >= TargetVulkanApiVersion,
            bine_props.deviceType == vk::PhysicalDeviceType::eDiscreteGpu,
            bine_props.deviceType != vk::PhysicalDeviceType::eCpu,
            LargestDeviceLocalHeap(bine_device.getMemoryProperties())};
}

std::string VersionString(u32 bine_version) {
    return fmt::format("{}.{}.{}", VK_VERSION_MAJOR(bine_version), VK_VERSION_MINOR(bine_version),
                       VK_VERSION_PATCH(bine_version));
}

/// The driver version as its vendor writes it (NVIDIA and Intel's Windows driver pack it their
/// own way).
std::string DriverVersionString(vk::DriverId bine_driver, u32 bine_version) {
    if (bine_driver == vk::DriverId::eNvidiaProprietary) {
        return fmt::format("{}.{}.{}.{}", bine_version >> 22, (bine_version >> 14) & 0xff,
                           (bine_version >> 6) & 0xff, bine_version & 0x3f);
    }
    if (bine_driver == vk::DriverId::eIntelProprietaryWindows) {
        return fmt::format("{}.{}", bine_version >> 14, bine_version & 0x3fff);
    }
    return VersionString(bine_version);
}

/// Appends `features` to the pNext chain ending at `*tail`.
template <typename T>
void Link(void**& bine_tail, T& bine_features) {
    *bine_tail = &bine_features;
    bine_tail = &bine_features.pNext;
}

const Instance* stats_instance = nullptr;

} // namespace

Instance::Instance(Frontend::WindowSDL& bine_window, s32 bine_deviceIndex, bool bine_validation)
    : Instance(bine_window.GetWindowInfo(), bine_deviceIndex, bine_validation) {}

Instance::Instance(s32 bine_deviceIndex, bool bine_validation)
    : Instance(Frontend::WindowSystemInfo{}, bine_deviceIndex, bine_validation) {}

Instance::Instance(const Frontend::WindowSystemInfo& bine_windowInfo, s32 bine_deviceIndex,
                   bool bine_validation)
    : instance{CreateInstance(bine_windowInfo.type, bine_validation)},
      validation_enabled{bine_validation} {
    if (bine_validation) {
        debug_callback = CreateDebugCallback(*instance);
    }
    PickPhysicalDevice(bine_deviceIndex);
    ReadProperties();
    ASSERT_MSG(properties.apiVersion >= TargetVulkanApiVersion,
               "the GPU supports Vulkan {}.{}; the port needs {}.{}",
               VK_VERSION_MAJOR(properties.apiVersion), VK_VERSION_MINOR(properties.apiVersion),
               VK_VERSION_MAJOR(TargetVulkanApiVersion), VK_VERSION_MINOR(TargetVulkanApiVersion));
    CreateDevice();
    CreateAllocator();
    ComputeMemoryBudget();
    ReadFormats();
}

Instance::~Instance() {
    if (stats_instance == this) {
        stats_instance = nullptr;
    }
    vmaDestroyAllocator(allocator);
}

void Instance::PickPhysicalDevice(s32 bine_deviceIndex) {
    const auto bine_devices = Check<"enumerate GPUs">(instance->enumeratePhysicalDevices());
    ASSERT_MSG(!bine_devices.empty(), "no GPU with Vulkan found");
    // The launcher found the host's NVIDIA driver (bbport_vulkan.py), yet it gave no device: it
    // failed to load, and the game would quietly run on another GPU (#205).
    const char* bine_drivers = std::getenv("VK_DRIVER_FILES");
    if (bine_drivers && std::strstr(bine_drivers, "/vulkan/nvidia/") &&
        std::ranges::none_of(bine_devices, [](vk::PhysicalDevice bine_device) {
            return bine_device.getProperties().vendorID == 0x10de;
        })) {
        std::printf("GPU: WARNING: the host's NVIDIA Vulkan driver did not load, another GPU is "
                    "used (see the loader's errors above; --vulkan-info lists the NVIDIA "
                    "libraries it could not find)\n");
    }
    if (bine_deviceIndex >= 0) {
        ASSERT_MSG(u32(bine_deviceIndex) < bine_devices.size(), "GPU {} asked for; there are {}",
                   bine_deviceIndex, bine_devices.size());
        physical_device = bine_devices[bine_deviceIndex];
        return;
    }
    physical_device = *std::ranges::max_element(
        bine_devices, [](vk::PhysicalDevice bine_a, vk::PhysicalDevice bine_b) { return Rank(bine_a) < Rank(bine_b); });
}

void Instance::ReadProperties() {
    emulates_nv_limits = NvEmulation::Enabled();
    const auto bine_chain = physical_device.getProperties2<
        vk::PhysicalDeviceProperties2, vk::PhysicalDeviceVulkan11Properties,
        vk::PhysicalDeviceVulkan12Properties, vk::PhysicalDeviceVulkan13Properties,
        vk::PhysicalDevicePushDescriptorPropertiesKHR, vk::PhysicalDeviceMultiDrawPropertiesEXT,
        vk::PhysicalDeviceDriverProperties,
        vk::PhysicalDeviceGraphicsPipelineLibraryPropertiesEXT>();
    properties = bine_chain.get().properties;
    vk11_props = bine_chain.get<vk::PhysicalDeviceVulkan11Properties>();
    vk12_props = bine_chain.get<vk::PhysicalDeviceVulkan12Properties>();
    vk13_props = bine_chain.get<vk::PhysicalDeviceVulkan13Properties>();
    max_push_descriptors =
        bine_chain.get<vk::PhysicalDevicePushDescriptorPropertiesKHR>().maxPushDescriptors;
    max_multi_draw_count =
        bine_chain.get<vk::PhysicalDeviceMultiDrawPropertiesEXT>().maxMultiDrawCount;
    const auto& bine_driver = bine_chain.get<vk::PhysicalDeviceDriverProperties>();
    driver_id = bine_driver.driverID;
    const auto& bine_gplProps =
        bine_chain.get<vk::PhysicalDeviceGraphicsPipelineLibraryPropertiesEXT>();
    gpl_fast_linking = bine_gplProps.graphicsPipelineLibraryFastLinking;
    gpl_independent_interpolation =
        bine_gplProps.graphicsPipelineLibraryIndependentInterpolationDecoration;
    memory_properties = physical_device.getMemoryProperties();
    V2Ready::NoteDeviceIntegrated(IsIntegrated());

    const auto [result, extensions] = physical_device.enumerateDeviceExtensionProperties();
    Check<"list the GPU's extensions">(result);
    // BB_EMULATE_NV_LIMITS=turing stands for Turing and later, where the fragment barycentrics
    // extension exists (the Pascal list does not have it); everything else in the list stays
    // hidden in both modes.
    const bool bine_keep_barycentrics =
        emulates_nv_limits && NvEmulation::BarycentricsKept();
    available_extensions.reserve(extensions.size());
    for (const auto& bine_extension : extensions) {
        const std::string_view bine_name = bine_extension.extensionName.data();
        const bool bine_nv_missing =
            std::ranges::contains(NvidiaMissingExtensions, bine_name) &&
            !(bine_keep_barycentrics &&
              bine_name == VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME);
        // BB_IMITATE_NVIDIA alone keeps the base's list; hiding every VK_AMD_* (except
        // VK_AMD_device_coherent_memory) belongs to BB_EMULATE_NV_LIMITS, so the older flag's
        // behaviour does not change.
        if (ImitateNvidia() &&
            (bine_nv_missing ||
             (emulates_nv_limits && NvEmulation::ExtensionMissing(bine_name)))) {
            continue;
        }
        available_extensions.emplace_back(bine_name);
    }

    // In every log: reports of hangs and lost devices need it.
    std::printf("GPU: %s%s, %llu MiB VRAM; %s %s (%s), Vulkan %s\n",
                properties.deviceName.data(), IsIntegrated() ? " (integrated)" : "",
                (unsigned long long)(LargestDeviceLocalHeap(memory_properties) >> 20),
                bine_driver.driverName.data(),
                DriverVersionString(driver_id, properties.driverVersion).c_str(),
                bine_driver.driverInfo.data(), VersionString(properties.apiVersion).c_str());
    if (driver_id == vk::DriverId::eMesaRadv) {
        const u32 radv_major = VK_API_VERSION_MAJOR(properties.driverVersion);
        const u32 radv_minor = VK_API_VERSION_MINOR(properties.driverVersion);
        if (radv_major < 26u || (radv_major == 26u && radv_minor < 2u)) {
            LOG_WARNING(Render_Vulkan,
                        "Mesa RADV {}.{} is older than 26.2.0: known GPU hangs exist with GPL, "
                        "secondary command buffers, and NULL PS depth passes",
                        radv_major, radv_minor);
        }
    }
    if (ImitateNvidia()) {
        driver_id = vk::DriverId::eNvidiaProprietary;
        properties.limits.minStorageBufferOffsetAlignment =
            std::max<vk::DeviceSize>(properties.limits.minStorageBufferOffsetAlignment, 16);
        properties.limits.minUniformBufferOffsetAlignment =
            std::max<vk::DeviceSize>(properties.limits.minUniformBufferOffsetAlignment, 64);
    }
    subgroup_size = emulates_nv_limits ? 32u : vk11_props.subgroupSize;
    if (emulates_nv_limits) {
        std::printf("GPU: emulating NVIDIA limits (BB_EMULATE_NV_LIMITS%s): subgroup size %u "
                    "(required where the driver lists the stage: %s; the other stages keep its "
                    "default of %u), no VK_AMD_* device extensions except "
                    "VK_AMD_device_coherent_memory, %s\n",
                    NvEmulation::BarycentricsKept() ? "=turing" : "=1", subgroup_size,
                    RequiredSubgroupStagesString().c_str(), vk11_props.subgroupSize,
                    NvEmulation::BarycentricsKept()
                        ? "VK_KHR_fragment_shader_barycentric kept (Turing)"
                        : "no fragment shader barycentrics (Pascal)");
    }
    LOG_INFO(Render_Vulkan, "Subgroup size {}; extensions: {}", vk11_props.subgroupSize,
             fmt::join(available_extensions, ", "));
}

namespace {

/// BB_V2_WAVE64_COMPUTE=<hash,...>: the programs listed, parsed once. Each item is a program
/// hash in hex, with or without 0x; unparsable items are printed and ignored.
bool ListedComputeWave64(u64 program_hash) {
    static const std::vector<u64> bine_listed = [] {
        std::vector<u64> out;
        const char* bine_env = bb_env("BB_V2_WAVE64_COMPUTE");
        if (bine_env == nullptr || bine_env[0] == '\0') {
            return out;
        }
        std::string_view rest{bine_env};
        while (!rest.empty()) {
            const size_t comma = rest.find(',');
            std::string_view item = rest.substr(0, comma);
            rest = comma == std::string_view::npos ? std::string_view{} : rest.substr(comma + 1);
            if (item.starts_with("0x") || item.starts_with("0X")) {
                item.remove_prefix(2);
            }
            const std::string text{item};
            char* bine_end = nullptr;
            const unsigned long long hash = std::strtoull(text.c_str(), &bine_end, 16);
            if (bine_end == text.c_str() || *bine_end != '\0') {
                std::printf("GPU: BB_V2_WAVE64_COMPUTE: ignoring '%s' (expected a hex hash)\n",
                            std::string(item).c_str());
                continue;
            }
            out.push_back(u64(hash));
        }
        if (!out.empty()) {
            std::printf("GPU: BB_V2_WAVE64_COMPUTE=%s (diagnostic) forces a 64-lane subgroup for "
                        "%zu compute program(s)\n", bine_env, out.size());
        }
        return out;
    }();
    return std::ranges::contains(bine_listed, program_hash);
}

} // namespace

bool Instance::ForcesComputeWave64(u64 program_hash) const {
    return ListedComputeWave64(program_hash) &&
           IsSubgroupSize64Supported(vk::ShaderStageFlagBits::eCompute);
}

u32 Instance::ComputeSubgroupSize(u64 program_hash) const {
    if (ForcesComputeWave64(program_hash)) {
        return 64;
    }
    return SubgroupSize(vk::ShaderStageFlagBits::eCompute);
}

u32 Instance::ForcedWaveSize(vk::ShaderStageFlagBits stage) const {
    struct Forced {
        vk::ShaderStageFlagBits stage;
        u32 size;
    };
    static const std::vector<Forced> bine_forced = [] {
        std::vector<Forced> out;
        const char* bine_env = bb_env("BB_V2_WAVE");
        if (bine_env == nullptr || bine_env[0] == '\0') {
            return out;
        }
        // "32"/"64" for every stage, or `stage=size` items: vertex, tess_control, tess_eval,
        // geometry, fragment, compute.
        std::string_view rest{bine_env};
        while (!rest.empty()) {
            const size_t comma = rest.find(',');
            std::string_view item = rest.substr(0, comma);
            rest = comma == std::string_view::npos ? std::string_view{} : rest.substr(comma + 1);
            const size_t equals = item.find('=');
            const std::string_view name = equals == std::string_view::npos
                                              ? std::string_view{"*"}
                                              : item.substr(0, equals);
            const std::string_view number = equals == std::string_view::npos
                                                ? item
                                                : item.substr(equals + 1);
            const std::string text{number};
            char* bine_end = nullptr;
            const u32 size = u32(std::strtoul(text.c_str(), &bine_end, 10));
            if (bine_end == text.c_str() || *bine_end != '\0' || (size != 32 && size != 64)) {
                std::printf("GPU: BB_V2_WAVE: ignoring '%s' (expected 32 or 64)\n",
                            std::string(item).c_str());
                continue;
            }
            const auto add = [&out, size](vk::ShaderStageFlagBits forced_stage) {
                out.push_back({forced_stage, size});
            };
            if (name == "*") {
                for (const vk::ShaderStageFlagBits forced_stage :
                     {vk::ShaderStageFlagBits::eVertex,
                      vk::ShaderStageFlagBits::eTessellationControl,
                      vk::ShaderStageFlagBits::eTessellationEvaluation,
                      vk::ShaderStageFlagBits::eGeometry,
                      vk::ShaderStageFlagBits::eFragment,
                      vk::ShaderStageFlagBits::eCompute}) {
                    add(forced_stage);
                }
            } else if (name == "vertex") {
                add(vk::ShaderStageFlagBits::eVertex);
            } else if (name == "tess_control" || name == "tcs") {
                add(vk::ShaderStageFlagBits::eTessellationControl);
            } else if (name == "tess_eval" || name == "tes") {
                add(vk::ShaderStageFlagBits::eTessellationEvaluation);
            } else if (name == "geometry" || name == "gs") {
                add(vk::ShaderStageFlagBits::eGeometry);
            } else if (name == "fragment" || name == "fs") {
                add(vk::ShaderStageFlagBits::eFragment);
            } else if (name == "compute" || name == "cs") {
                add(vk::ShaderStageFlagBits::eCompute);
            }
        }
        if (!out.empty()) {
            std::printf("GPU: BB_V2_WAVE=%s (diagnostic) forces the subgroup size of the stages "
                        "whose driver accepts it\n",
                        bine_env);
        }
        return out;
    }();
    for (const Forced& bine_choice : bine_forced) {
        if (bine_choice.stage != stage) {
            continue;
        }
        if ((bine_choice.size == 32 && IsSubgroupSize32Supported(stage)) ||
            (bine_choice.size == 64 && IsSubgroupSize64Supported(stage))) {
            return bine_choice.size;
        }
    }
    return 0;
}

std::string Instance::RequiredSubgroupStagesString() const {
    std::string bine_names;
    const auto bine_add = [&](vk::ShaderStageFlagBits bine_stage, const char* bine_name) {
        if (!(vk13_props.requiredSubgroupSizeStages & bine_stage)) {
            return;
        }
        if (!bine_names.empty()) {
            bine_names += ", ";
        }
        bine_names += bine_name;
    };
    bine_add(vk::ShaderStageFlagBits::eVertex, "vertex");
    bine_add(vk::ShaderStageFlagBits::eTessellationControl, "tessellation control");
    bine_add(vk::ShaderStageFlagBits::eTessellationEvaluation, "tessellation evaluation");
    bine_add(vk::ShaderStageFlagBits::eGeometry, "geometry");
    bine_add(vk::ShaderStageFlagBits::eFragment, "fragment");
    bine_add(vk::ShaderStageFlagBits::eCompute, "compute");
    bine_add(vk::ShaderStageFlagBits::eTaskEXT, "task");
    bine_add(vk::ShaderStageFlagBits::eMeshEXT, "mesh");
    return bine_names.empty() ? "none" : bine_names;
}

void Instance::CreateDevice() {
    const auto bine_query = physical_device.getFeatures2<
        vk::PhysicalDeviceFeatures2, vk::PhysicalDeviceVulkan13Features,
        vk::PhysicalDeviceVulkan12Features, vk::PhysicalDeviceVulkan11Features,
        vk::PhysicalDeviceShaderClockFeaturesKHR,
        vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT,
        vk::PhysicalDevicePrimitiveTopologyListRestartFeaturesEXT,
        vk::PhysicalDeviceRobustness2FeaturesEXT,
        vk::PhysicalDeviceShaderAtomicFloat2FeaturesEXT,
        vk::PhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR,
        vk::PhysicalDeviceImage2DViewOf3DFeaturesEXT,
        vk::PhysicalDeviceComputeShaderDerivativesFeaturesKHR,
        vk::PhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE,
        vk::PhysicalDeviceCooperativeMatrixFeaturesKHR, vk::PhysicalDeviceShaderFloat8FeaturesEXT,
        vk::PhysicalDevicePresentIdFeaturesKHR, vk::PhysicalDeviceAntiLagFeaturesAMD,
        vk::PhysicalDeviceFaultFeaturesEXT, vk::PhysicalDeviceMultiDrawFeaturesEXT,
        vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR,
        vk::PhysicalDeviceMaintenance7FeaturesKHR,
        vk::PhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT,
        vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT>();
    features = bine_query.get().features;
    const auto& bine_vk11 = bine_query.get<vk::PhysicalDeviceVulkan11Features>();
    vk11_features = bine_vk11;
    vk12_features = bine_query.get<vk::PhysicalDeviceVulkan12Features>();
    vk13_features = bine_query.get<vk::PhysicalDeviceVulkan13Features>();

    std::vector<const char*> bine_enabled;
    const auto bine_has = [&](std::string_view bine_name) {
        return std::ranges::contains(available_extensions, bine_name);
    };
    const auto bine_enable = [&](const char* bine_name) {
        if (!bine_has(bine_name)) {
            LOG_INFO(Render_Vulkan, "Extension {} unavailable", bine_name);
            return false;
        }
        bine_enabled.push_back(bine_name);
        return true;
    };

    for (const char* bine_required :
         {VK_KHR_SWAPCHAIN_EXTENSION_NAME, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME,
          VK_EXT_VERTEX_ATTRIBUTE_DIVISOR_EXTENSION_NAME, VK_EXT_ROBUSTNESS_2_EXTENSION_NAME}) {
        ASSERT_MSG(bine_enable(bine_required), "the GPU lacks the Vulkan extension {}", bine_required);
    }
    // BB_SHADER_STATS: the driver's per-stage statistics (VK_KHR_pipeline_executable_properties),
    // enabled only for the statistics runs (docs/SHADER_ABI_V2.ru.md step 0).
    bool bine_pipelineStats = false;
    if (BbShaderStats::Enabled()) {
        bine_pipelineStats =
            bine_query.get<vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR>()
                .pipelineExecutableInfo &&
            bine_enable(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
        if (!bine_pipelineStats) {
            LOG_WARNING(Render_Vulkan,
                        "VK_KHR_pipeline_executable_properties unavailable: BB_SHADER_STATS writes "
                        "nothing");
        }
    }
    const auto& bine_robustness = bine_query.get<vk::PhysicalDeviceRobustness2FeaturesEXT>();
    ASSERT_MSG(bine_robustness.robustBufferAccess2 && bine_robustness.robustImageAccess2 &&
                   bine_robustness.nullDescriptor,
               "the GPU lacks robustBufferAccess2, robustImageAccess2 or nullDescriptor");

    ext.maintenance_5 = bine_enable(VK_KHR_MAINTENANCE_5_EXTENSION_NAME);
    // BB_GAME_VK_DIRECT: with maintenance7 a rendering instance may mix inline draws and
    // executeCommands (eContentsInlineKHR), so a recorded secondary no longer breaks its pass.
    ext.maintenance_7 = bine_query.get<vk::PhysicalDeviceMaintenance7FeaturesKHR>().maintenance7 &&
                        bine_enable(VK_KHR_MAINTENANCE_7_EXTENSION_NAME);
    ext.maintenance_8 = bine_enable(VK_KHR_MAINTENANCE_8_EXTENSION_NAME);
    ext.buffer_marker = bine_enable(VK_AMD_BUFFER_MARKER_EXTENSION_NAME); // GPU breadcrumbs
    if (ext.buffer_marker && vk13_features.synchronization2) {
        bine_enable(VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME);
    }
    // The feedback loop layout only with its dynamic state.
    ext.feedback_loop = bine_has(VK_EXT_ATTACHMENT_FEEDBACK_LOOP_LAYOUT_EXTENSION_NAME) &&
                        bine_has(VK_EXT_ATTACHMENT_FEEDBACK_LOOP_DYNAMIC_STATE_EXTENSION_NAME);
    if (ext.feedback_loop) {
        bine_enable(VK_EXT_ATTACHMENT_FEEDBACK_LOOP_LAYOUT_EXTENSION_NAME);
        bine_enable(VK_EXT_ATTACHMENT_FEEDBACK_LOOP_DYNAMIC_STATE_EXTENSION_NAME);
    }
    ext.depth_range_unrestricted = bine_enable(VK_EXT_DEPTH_RANGE_UNRESTRICTED_EXTENSION_NAME);
    ext.dynamic_state_3 = bine_enable(VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME);
    const auto& bine_dyn3_feats =
        bine_query.get<vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT>();
    dynamic_color_write_mask = bine_dyn3_feats.extendedDynamicState3ColorWriteMask;
    dynamic_depth_clip_enable = bine_dyn3_feats.extendedDynamicState3DepthClipEnable;
    dynamic_depth_clip_negative_one_to_one =
        bine_dyn3_feats.extendedDynamicState3DepthClipNegativeOneToOne;
    dynamic_depth_clamp_enable = bine_dyn3_feats.extendedDynamicState3DepthClampEnable;
    ext.dynamic_rendering_unused_attachments =
        bine_query.get<vk::PhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT>()
            .dynamicRenderingUnusedAttachments &&
        bine_enable(VK_EXT_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_EXTENSION_NAME);
    ext.custom_border_color = bine_enable(VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME);
    ext.depth_clip_control = bine_enable(VK_EXT_DEPTH_CLIP_CONTROL_EXTENSION_NAME);
    ext.depth_clip_enable = bine_enable(VK_EXT_DEPTH_CLIP_ENABLE_EXTENSION_NAME);
    ext.vertex_input_dynamic_state = bine_enable(VK_EXT_VERTEX_INPUT_DYNAMIC_STATE_EXTENSION_NAME);
    const bool bine_gplWanted = bb_gpl_precompile_enabled() != 0;
    const auto& bine_gplFeats =
        bine_query.get<vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT>();
    ext.graphics_pipeline_library =
        bine_gplWanted && bine_gplFeats.graphicsPipelineLibrary &&
        bine_has(VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME) &&
        bine_has(VK_EXT_GRAPHICS_PIPELINE_LIBRARY_EXTENSION_NAME);
    if (ext.graphics_pipeline_library) {
        bine_enable(VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME);
        bine_enable(VK_EXT_GRAPHICS_PIPELINE_LIBRARY_EXTENSION_NAME);
    }
    static const bool bine_multiDrawWanted = !bb_env_off("BB_MULTI_DRAW");
    ext.multi_draw = bine_multiDrawWanted && max_multi_draw_count >= 2 &&
                     bine_query.get<vk::PhysicalDeviceMultiDrawFeaturesEXT>().multiDraw &&
                     bine_enable(VK_EXT_MULTI_DRAW_EXTENSION_NAME);
    ext.list_restart = bine_enable(VK_EXT_PRIMITIVE_TOPOLOGY_LIST_RESTART_EXTENSION_NAME);
    const auto& bine_restart = bine_query.get<vk::PhysicalDevicePrimitiveTopologyListRestartFeaturesEXT>();
    list_restart = bine_restart.primitiveTopologyListRestart;
    patch_list_restart = bine_restart.primitiveTopologyPatchListRestart;
    // Barycentrics from AMD's explicit vertex parameters, else the KHR extension.
    ext.explicit_vertex_parameter = bine_enable(VK_AMD_SHADER_EXPLICIT_VERTEX_PARAMETER_EXTENSION_NAME);
    ext.barycentric = !ext.explicit_vertex_parameter &&
                      bine_enable(VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME);
    ext.provoking_vertex = bine_enable(VK_EXT_PROVOKING_VERTEX_EXTENSION_NAME);
    ext.stencil_export = bine_enable(VK_EXT_SHADER_STENCIL_EXPORT_EXTENSION_NAME);
    ext.image_load_store_lod = bine_enable(VK_AMD_SHADER_IMAGE_LOAD_STORE_LOD_EXTENSION_NAME);
    ext.amd_gcn_shader = bine_enable(VK_AMD_GCN_SHADER_EXTENSION_NAME);
    ext.trinary_minmax = bine_enable(VK_AMD_SHADER_TRINARY_MINMAX_EXTENSION_NAME);
    ext.nv_mixed_samples = bine_enable(VK_NV_FRAMEBUFFER_MIXED_SAMPLES_EXTENSION_NAME);
    ext.amd_mixed_samples = bine_enable(VK_AMD_MIXED_ATTACHMENT_SAMPLES_EXTENSION_NAME);
    ext.atomic_float = bine_enable(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
    ext.atomic_float2 = bine_enable(VK_EXT_SHADER_ATOMIC_FLOAT_2_EXTENSION_NAME);
    const auto& bine_atomics = bine_query.get<vk::PhysicalDeviceShaderAtomicFloat2FeaturesEXT>();
    atomic_float_buffer_minmax = bine_atomics.shaderBufferFloat32AtomicMinMax;
    atomic_float_image_minmax = bine_atomics.shaderImageFloat32AtomicMinMax;
    ext.workgroup_layout = bine_enable(VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME);
    const auto& bine_layout = bine_query.get<vk::PhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR>();
    workgroup_layout_16bit = bine_layout.workgroupMemoryExplicitLayout16BitAccess;
    ext.view_2d_of_3d = bine_enable(VK_EXT_IMAGE_2D_VIEW_OF_3D_EXTENSION_NAME);
    const auto& bine_views = bine_query.get<vk::PhysicalDeviceImage2DViewOf3DFeaturesEXT>();
    view_2d_of_3d = bine_views.image2DViewOf3D && bine_views.sampler2DViewOf3D;
    ext.image_view_min_lod = bine_enable(VK_EXT_IMAGE_VIEW_MIN_LOD_EXTENSION_NAME);
    ext.memory_budget = bine_enable(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    // What the driver knows of a GPU fault, printed at a device lost (breadcrumbs).
    ext.device_fault = bine_query.get<vk::PhysicalDeviceFaultFeaturesEXT>().deviceFault &&
                       bine_enable(VK_EXT_DEVICE_FAULT_EXTENSION_NAME);
    // Guest direct memory allocated here and mapped by the runtime (BbGuestMemory), or host
    // memory imported where dma-bufs do not fit (NVIDIA).
    ext.memory_fd = bine_enable(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
    ext.dma_buf = ext.memory_fd && bine_enable(VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME);
    ext.memory_host = bine_enable(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
    if (bb_env_on("BB_GUEST_UNCACHED")) {
        ext.guest_uncached = bine_enable(VK_AMD_DEVICE_COHERENT_MEMORY_EXTENSION_NAME);
    }
    // FSR 4: quad derivatives in compute shaders; FSR 4.1.1: mixed float dot products, and
    // FP8 cooperative matrices for its RDNA4 variant (FP16 ones run it emulated, for tests).
    ext.compute_derivatives = bine_enable(VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME);
    const auto& bine_derivatives = bine_query.get<vk::PhysicalDeviceComputeShaderDerivativesFeaturesKHR>();
    derivatives_linear = bine_derivatives.computeDerivativeGroupLinear;
    ext.mixed_float_dot = bine_query.get<vk::PhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE>()
                              .shaderMixedFloatDotProductFloat16AccFloat32 &&
                          bine_enable(VK_VALVE_SHADER_MIXED_FLOAT_DOT_PRODUCT_EXTENSION_NAME);
    ext.cooperative_matrix =
        bine_query.get<vk::PhysicalDeviceCooperativeMatrixFeaturesKHR>().cooperativeMatrix &&
        bine_enable(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    ext.float8 = ext.cooperative_matrix &&
                 bine_query.get<vk::PhysicalDeviceShaderFloat8FeaturesEXT>()
                     .shaderFloat8CooperativeMatrix &&
                 bine_enable(VK_EXT_SHADER_FLOAT8_EXTENSION_NAME);
    ext.shader_clock = bine_enable(VK_KHR_SHADER_CLOCK_EXTENSION_NAME);
    // Low latency (NVIDIA Reflex, render/vk_low_latency): the frame IDs of presents and the
    // driver's sleep and markers; NVIDIA's driver only.
    ext.present_id = bine_query.get<vk::PhysicalDevicePresentIdFeaturesKHR>().presentId &&
                     bine_enable(VK_KHR_PRESENT_ID_EXTENSION_NAME);
    ext.low_latency2 = ext.present_id && bine_enable(VK_NV_LOW_LATENCY_2_EXTENSION_NAME);
    // Without it, AMD Anti-Lag 2 (VK_AMD_anti_lag): AMD's own driver on Windows, Mesa's anti-lag
    // layer on Linux (any Mesa driver; the layer is switched on in CreateInstance). The layer
    // only steps in for a device created with the antiLag feature.
    const char* bine_antiLagEnv = bb_env("BB_ANTI_LAG");
#ifdef _WIN32
    const bool bine_antiLagWanted = !(bine_antiLagEnv && bine_antiLagEnv[0] == '0');
#else
    // Linux: only with BB_ANTI_LAG=1 (issue #289, vulkan/platform.cpp): Mesa's layer crashes when
    // a frame generation layer adds presents, also when the host enabled the layer itself.
    const bool bine_antiLagWanted = bine_antiLagEnv && bine_antiLagEnv[0] == '1';
#endif
    ext.anti_lag = !ext.low_latency2 && bine_antiLagWanted &&
                   bine_query.get<vk::PhysicalDeviceAntiLagFeaturesAMD>().antiLag &&
                   bine_enable(VK_AMD_ANTI_LAG_EXTENSION_NAME);
    subgroup_clock = bine_query.get<vk::PhysicalDeviceShaderClockFeaturesKHR>().shaderSubgroupClock;

    // Queues: the first graphics family; a compute family without graphics for readbacks.
    const auto bine_families = physical_device.getQueueFamilyProperties();
    const auto bine_graphics = std::ranges::find_if(bine_families, [](const auto& bine_family) {
        return bool(bine_family.queueFlags & vk::QueueFlagBits::eGraphics);
    });
    ASSERT_MSG(bine_graphics != bine_families.end(), "the GPU has no graphics queue");
    graphics_family = u32(bine_graphics - bine_families.begin());
    static constexpr float bine_priority = 1.0f;
    std::vector<vk::DeviceQueueCreateInfo> bine_queues{{
        .queueFamilyIndex = graphics_family,
        .queueCount = 1,
        .pQueuePriorities = &bine_priority,
    }};
    // The compute family: queue 0 for readbacks (BB_READBACK_QUEUE=0: none), the next one for
    // asynchronous compute (BB_FG_ASYNC=1; none by default).
    static constexpr std::array<float, 2> bine_computePriorities{1.0f, 1.0f};
    u32 bine_asyncIndex = NoFamily;
    {
        const auto bine_compute = std::ranges::find_if(bine_families, [](const auto& bine_family) {
            return !(bine_family.queueFlags & vk::QueueFlagBits::eGraphics) &&
                   (bine_family.queueFlags & vk::QueueFlagBits::eCompute) && bine_family.queueCount > 0;
        });
        if (bine_compute != bine_families.end()) {
            u32 bine_count = 0;
            if (const char* bine_env = bb_env("BB_READBACK_QUEUE"); !bine_env || bine_env[0] != '0') {
                readback_family = u32(bine_compute - bine_families.begin());
                ++bine_count;
            }
            if (const char* bine_env = bb_env("BB_FG_ASYNC");
                bine_env && bine_env[0] == '1' && bine_compute->queueCount > bine_count) {
                bine_asyncIndex = bine_count++;
            }
            if (bine_count > 0) {
                compute_family = u32(bine_compute - bine_families.begin());
                bine_queues.push_back({
                    .queueFamilyIndex = compute_family,
                    .queueCount = bine_count,
                    .pQueuePriorities = bine_computePriorities.data(),
                });
            }
        }
    }

    // BB_ROBUSTNESS=0 (an experiment: what the bounds checks cost the GPU): buffer and image
    // robustness off (null descriptors stay). Out-of-range reads are then undefined.
    static const bool bine_robustAccess = !bb_env_off("BB_ROBUSTNESS");
    // BB_V2_BINDLESS=1: the v2 fragment path reads sampled images and samplers from set-1
    // arrays (descriptor indexing, update-after-bind). Off: the device does not enable the
    // features at all and the translator never emits the arrays.
    static const bool bine_bindlessRequested = !bb_env_off("BB_V2_BINDLESS");
    // The features the port uses, of those the GPU has.
    const auto& bine_caps = features;
    const auto& bine_caps12 = vk12_features;
    const auto& bine_caps13 = vk13_features;
    vk::PhysicalDeviceFeatures2 bine_core{
        .features{
            .robustBufferAccess = bine_robustAccess && bine_caps.robustBufferAccess,
            .imageCubeArray = bine_caps.imageCubeArray,
            .independentBlend = bine_caps.independentBlend,
            .geometryShader = bine_caps.geometryShader,
            .tessellationShader = bine_caps.tessellationShader,
            .sampleRateShading = bine_caps.sampleRateShading,
            .dualSrcBlend = bine_caps.dualSrcBlend,
            .logicOp = bine_caps.logicOp,
            .multiDrawIndirect = bine_caps.multiDrawIndirect,
            .depthClamp = bine_caps.depthClamp,
            .depthBiasClamp = bine_caps.depthBiasClamp,
            .fillModeNonSolid = bine_caps.fillModeNonSolid,
            .depthBounds = bine_caps.depthBounds,
            .wideLines = bine_caps.wideLines,
            .multiViewport = bine_caps.multiViewport,
            .samplerAnisotropy = bine_caps.samplerAnisotropy,
            .occlusionQueryPrecise = bine_caps.occlusionQueryPrecise, // the game's queries
            .vertexPipelineStoresAndAtomics = bine_caps.vertexPipelineStoresAndAtomics,
            .fragmentStoresAndAtomics = bine_caps.fragmentStoresAndAtomics,
            .shaderImageGatherExtended = bine_caps.shaderImageGatherExtended,
            .shaderStorageImageExtendedFormats = bine_caps.shaderStorageImageExtendedFormats,
            .shaderStorageImageMultisample = bine_caps.shaderStorageImageMultisample,
            .shaderStorageImageWriteWithoutFormat =
                bine_caps.shaderStorageImageWriteWithoutFormat, // FSR 3
            .shaderSampledImageArrayDynamicIndexing =
                bine_bindlessRequested && bine_caps.shaderSampledImageArrayDynamicIndexing,
            .shaderClipDistance = bine_caps.shaderClipDistance,
            .shaderFloat64 = bine_caps.shaderFloat64,
            .shaderInt64 = bine_caps.shaderInt64,
            .shaderInt16 = bine_caps.shaderInt16,
            .sparseBinding = bine_caps.sparseBinding,
            .sparseResidencyBuffer = bine_caps.sparseResidencyBuffer,
            .inheritedQueries = bine_caps.inheritedQueries, // VUID 00097: secondaries in queries
        },
    };
    vk::PhysicalDeviceVulkan11Features bine_enable11{
        .storageBuffer16BitAccess = bine_vk11.storageBuffer16BitAccess,
        .shaderDrawParameters = bine_vk11.shaderDrawParameters,
    };
    // BB_V2_BINDLESS=1: the v2 fragment path reads sampled images and samplers from set-1
    // arrays (descriptor indexing, update-after-bind). Off: the device does not enable the
    // features at all and the translator never emits the arrays.
    vk::PhysicalDeviceVulkan12Features bine_enable12{
        .samplerMirrorClampToEdge = bine_caps12.samplerMirrorClampToEdge,
        .drawIndirectCount = bine_caps12.drawIndirectCount,
        .storageBuffer8BitAccess = bine_caps12.storageBuffer8BitAccess,
        .shaderBufferInt64Atomics = bine_caps12.shaderBufferInt64Atomics,
        .shaderSharedInt64Atomics = bine_caps12.shaderSharedInt64Atomics,
        .shaderFloat16 = bine_caps12.shaderFloat16,
        .shaderInt8 = bine_caps12.shaderInt8,
        .descriptorIndexing = bine_bindlessRequested && bine_caps12.descriptorIndexing,
        .shaderSampledImageArrayNonUniformIndexing =
            bine_bindlessRequested && bine_caps12.shaderSampledImageArrayNonUniformIndexing,
        .descriptorBindingSampledImageUpdateAfterBind =
            bine_bindlessRequested && bine_caps12.descriptorBindingSampledImageUpdateAfterBind,
        .descriptorBindingPartiallyBound =
            bine_bindlessRequested && bine_caps12.descriptorBindingPartiallyBound,
        .scalarBlockLayout = bine_caps12.scalarBlockLayout,
        .uniformBufferStandardLayout = bine_caps12.uniformBufferStandardLayout,
        .separateDepthStencilLayouts = bine_caps12.separateDepthStencilLayouts,
        .hostQueryReset = bine_caps12.hostQueryReset,
        .timelineSemaphore = bine_caps12.timelineSemaphore,
        .bufferDeviceAddress = bine_caps12.bufferDeviceAddress,
        .bufferDeviceAddressCaptureReplay = bine_caps12.bufferDeviceAddressCaptureReplay,
        .vulkanMemoryModel = bine_caps12.vulkanMemoryModel,
        .vulkanMemoryModelDeviceScope = bine_caps12.vulkanMemoryModelDeviceScope,
        .shaderOutputLayer = bine_caps12.shaderOutputLayer,
    };
    bine_enable12.shaderSubgroupExtendedTypes = bine_caps12.shaderSubgroupExtendedTypes;
    vk::PhysicalDeviceVulkan13Features bine_enable13{
        .robustImageAccess = bine_robustAccess && bine_caps13.robustImageAccess,
        .shaderDemoteToHelperInvocation = bine_caps13.shaderDemoteToHelperInvocation,
        .subgroupSizeControl = bine_caps13.subgroupSizeControl,
        .computeFullSubgroups = bine_caps13.computeFullSubgroups,
        .synchronization2 = bine_caps13.synchronization2,
        .dynamicRendering = bine_caps13.dynamicRendering,
        .shaderIntegerDotProduct = bine_caps13.shaderIntegerDotProduct,
        .maintenance4 = bine_caps13.maintenance4,
    };
    vk::PhysicalDeviceRobustness2FeaturesEXT bine_robust{
        .robustBufferAccess2 = bine_robustAccess, .robustImageAccess2 = bine_robustAccess,
        .nullDescriptor = true};
    robust_buffer_access2 = bine_robust.robustBufferAccess2 != 0 && bine_robust.nullDescriptor != 0;
    vk::PhysicalDeviceVertexAttributeDivisorFeatures bine_divisor{
        .vertexAttributeInstanceRateDivisor = true};
    vk::PhysicalDeviceCustomBorderColorFeaturesEXT bine_border{
        .customBorderColors = true, .customBorderColorWithoutFormat = true};
    vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT bine_dynamic3{
        .extendedDynamicState3DepthClampEnable = dynamic_depth_clamp_enable,
        .extendedDynamicState3ColorWriteMask = dynamic_color_write_mask,
        .extendedDynamicState3DepthClipEnable = dynamic_depth_clip_enable,
        .extendedDynamicState3DepthClipNegativeOneToOne = dynamic_depth_clip_negative_one_to_one};
    vk::PhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT bine_unusedAttachments{
        .dynamicRenderingUnusedAttachments = true};
    vk::PhysicalDeviceDepthClipControlFeaturesEXT bine_clipControl{.depthClipControl = true};
    vk::PhysicalDeviceDepthClipEnableFeaturesEXT bine_clipEnable{.depthClipEnable = true};
    vk::PhysicalDeviceVertexInputDynamicStateFeaturesEXT bine_vertexInput{
        .vertexInputDynamicState = true};
    vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT bine_gpl{
        .graphicsPipelineLibrary = true};
    vk::PhysicalDeviceMultiDrawFeaturesEXT bine_multiDraw{.multiDraw = true};
    vk::PhysicalDevicePrimitiveTopologyListRestartFeaturesEXT bine_listRestartEnable{
        .primitiveTopologyListRestart = list_restart,
        .primitiveTopologyPatchListRestart = patch_list_restart};
    vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR bine_barycentric{
        .fragmentShaderBarycentric = true};
    vk::PhysicalDeviceProvokingVertexFeaturesEXT bine_provoking{.provokingVertexLast = true};
    vk::PhysicalDeviceMaintenance5FeaturesKHR bine_maintenance5{.maintenance5 = true};
    vk::PhysicalDeviceMaintenance7FeaturesKHR bine_maintenance7{.maintenance7 = true};
    vk::PhysicalDeviceMaintenance8FeaturesKHR bine_maintenance8{.maintenance8 = true};
    vk::PhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT bine_feedbackLayout{
        .attachmentFeedbackLoopLayout = true};
    vk::PhysicalDeviceAttachmentFeedbackLoopDynamicStateFeaturesEXT bine_feedbackState{
        .attachmentFeedbackLoopDynamicState = true};
    vk::PhysicalDeviceShaderAtomicFloat2FeaturesEXT bine_atomic2{
        .shaderBufferFloat32AtomicMinMax = atomic_float_buffer_minmax,
        .shaderImageFloat32AtomicMinMax = atomic_float_image_minmax};
    vk::PhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR bine_workgroup{
        .workgroupMemoryExplicitLayout = bine_layout.workgroupMemoryExplicitLayout,
        .workgroupMemoryExplicitLayoutScalarBlockLayout =
            bine_layout.workgroupMemoryExplicitLayoutScalarBlockLayout,
        .workgroupMemoryExplicitLayout16BitAccess = workgroup_layout_16bit};
    vk::PhysicalDeviceImage2DViewOf3DFeaturesEXT bine_view3d{
        .image2DViewOf3D = bine_views.image2DViewOf3D, .sampler2DViewOf3D = bine_views.sampler2DViewOf3D};
    vk::PhysicalDeviceImageViewMinLodFeaturesEXT bine_minLod{.minLod = true};
    vk::PhysicalDeviceShaderClockFeaturesKHR bine_clock{.shaderSubgroupClock = subgroup_clock};
    vk::PhysicalDeviceComputeShaderDerivativesFeaturesKHR bine_derivativesEnable{
        .computeDerivativeGroupQuads = bine_derivatives.computeDerivativeGroupQuads,
        .computeDerivativeGroupLinear = derivatives_linear};
    vk::PhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE bine_mixedDot{
        .shaderMixedFloatDotProductFloat16AccFloat32 = true};
    vk::PhysicalDeviceCooperativeMatrixFeaturesKHR bine_matrix{.cooperativeMatrix = true};
    vk::PhysicalDeviceShaderFloat8FeaturesEXT bine_float8{.shaderFloat8 = true,
                                                      .shaderFloat8CooperativeMatrix = true};
    vk::PhysicalDeviceCoherentMemoryFeaturesAMD bine_coherent{.deviceCoherentMemory = true};
    vk::PhysicalDevicePresentIdFeaturesKHR bine_presentId{.presentId = true};
    vk::PhysicalDeviceAntiLagFeaturesAMD bine_antiLag{.antiLag = true};
    vk::PhysicalDeviceFaultFeaturesEXT bine_fault{.deviceFault = true};
    vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR bine_pipelineProperties{
        .pipelineExecutableInfo = true};

    vk::DeviceCreateInfo bine_createInfo{
        .queueCreateInfoCount = u32(bine_queues.size()),
        .pQueueCreateInfos = bine_queues.data(),
    };
    void** bine_tail = const_cast<void**>(&bine_createInfo.pNext);
    Link(bine_tail, bine_core);
    Link(bine_tail, bine_enable11);
    Link(bine_tail, bine_enable12);
    Link(bine_tail, bine_enable13);
    Link(bine_tail, bine_robust);
    Link(bine_tail, bine_divisor);
    const auto bine_linkIf = [&](bool bine_on, auto& bine_features) {
        if (bine_on) {
            Link(bine_tail, bine_features);
        }
    };
    bine_linkIf(ext.custom_border_color, bine_border);
    bine_linkIf(ext.dynamic_state_3, bine_dynamic3);
    bine_linkIf(ext.dynamic_rendering_unused_attachments, bine_unusedAttachments);
    bine_linkIf(ext.depth_clip_control, bine_clipControl);
    bine_linkIf(ext.depth_clip_enable, bine_clipEnable);
    bine_linkIf(ext.vertex_input_dynamic_state, bine_vertexInput);
    bine_linkIf(ext.graphics_pipeline_library, bine_gpl);
    bine_linkIf(ext.multi_draw, bine_multiDraw);
    bine_linkIf(ext.list_restart, bine_listRestartEnable);
    bine_linkIf(ext.barycentric, bine_barycentric);
    bine_linkIf(ext.provoking_vertex, bine_provoking);
    bine_linkIf(ext.maintenance_5, bine_maintenance5);
    bine_linkIf(ext.maintenance_7, bine_maintenance7);
    bine_linkIf(ext.maintenance_8, bine_maintenance8);
    bine_linkIf(ext.feedback_loop, bine_feedbackLayout);
    bine_linkIf(ext.feedback_loop, bine_feedbackState);
    bine_linkIf(ext.atomic_float2, bine_atomic2);
    bine_linkIf(ext.workgroup_layout, bine_workgroup);
    bine_linkIf(ext.view_2d_of_3d, bine_view3d);
    bine_linkIf(ext.image_view_min_lod, bine_minLod);
    bine_linkIf(ext.shader_clock, bine_clock);
    bine_linkIf(ext.compute_derivatives, bine_derivativesEnable);
    bine_linkIf(ext.mixed_float_dot, bine_mixedDot);
    bine_linkIf(ext.cooperative_matrix, bine_matrix);
    bine_linkIf(ext.float8, bine_float8);
    bine_linkIf(ext.guest_uncached, bine_coherent);
    bine_linkIf(ext.present_id, bine_presentId);
    bine_linkIf(ext.anti_lag, bine_antiLag);
    bine_linkIf(ext.device_fault, bine_fault);
    bine_linkIf(bine_pipelineStats, bine_pipelineProperties);

    // DLSS (optional bridge library) needs its own device extensions on NVIDIA GPUs.
    const size_t bine_ownExtensions = bine_enabled.size();
    Dlss* bine_dlss = Dlss::Get();
    if (bine_dlss) {
        std::vector<const char*> bine_dlssExtensions;
        bine_dlss->AppendDeviceExtensions(*instance, physical_device, bine_dlssExtensions);
        for (const char* bine_name : bine_dlssExtensions) {
            if (std::ranges::none_of(bine_enabled,
                                     [&](const char* bine_e) { return std::string_view{bine_e} == bine_name; })) {
                bine_enabled.push_back(bine_name);
            }
        }
    }
    const auto bine_create = [&] {
        bine_createInfo.enabledExtensionCount = u32(bine_enabled.size());
        bine_createInfo.ppEnabledExtensionNames = bine_enabled.data();
        return physical_device.createDeviceUnique(bine_createInfo);
    };
    auto bine_created = bine_create();
    if (bine_created.result != vk::Result::eSuccess && bine_enabled.size() > bine_ownExtensions) {
        // The driver advertises NGX's extensions, but they need what the system may lack
        // (libcuda.so.1 where the AppImage's loader looks, the NVIDIA UVM module):
        // ErrorInitializationFailed. DLSS is optional: again without them (#135, #147).
        LOG_WARNING(Render_Vulkan, "Device creation with the DLSS extensions failed ({}): "
                    "again without them", vk::to_string(bine_created.result));
        if (bine_dlss) {
            bine_dlss->Disable("the Vulkan device does not start with NGX's extensions: NVIDIA's "
                          "libcuda.so.1 or the nvidia-uvm module is missing");
        }
        bine_enabled.resize(bine_ownExtensions);
        bine_created = bine_create();
    }
    device = Check<"create the Vulkan device">(std::move(bine_created));
    VULKAN_HPP_DEFAULT_DISPATCHER.init(*device);
    bindless = bine_bindlessRequested && vk12_features.descriptorIndexing &&
               features.shaderSampledImageArrayDynamicIndexing &&
               vk12_features.shaderSampledImageArrayNonUniformIndexing &&
               vk12_features.descriptorBindingSampledImageUpdateAfterBind &&
               vk12_features.descriptorBindingPartiallyBound &&
               vk12_props.maxPerStageDescriptorUpdateAfterBindSampledImages >=
                   Shader::AbiV2::BindlessImageCapacityTotal &&
               vk12_props.maxDescriptorSetUpdateAfterBindSampledImages >=
                   Shader::AbiV2::BindlessImageCapacityTotal &&
               vk12_props.maxPerStageDescriptorUpdateAfterBindSamplers >=
                   Shader::AbiV2::BindlessSamplerCapacity &&
               vk12_props.maxDescriptorSetUpdateAfterBindSamplers >=
                   Shader::AbiV2::BindlessSamplerCapacity &&
               properties.limits.maxPushConstantsSize >=
                   Shader::AbiV2::BindlessPushOffset +
                       sizeof(Shader::AbiV2::BindlessPushData);
    if (bine_bindlessRequested) {
        std::printf("V2 bindless: %s\n", bindless ? "device support ok" : "unsupported");
    }
    // An extension the driver lists and enables but whose commands it does not resolve counts
    // as missing: calling them jumped to address 0 (NVIDIA 595, #161; Intel ANV, #177).
    const auto& bine_dispatch = VULKAN_HPP_DEFAULT_DISPATCHER;
    const auto bine_require = [](bool& bine_flag, const void* bine_command, const char* bine_name) {
        if (bine_flag && !bine_command) {
            LOG_WARNING(Render_Vulkan, "{} is enabled but its commands are not resolved: off",
                        bine_name);
            bine_flag = false;
        }
    };
    bine_require(bine_pipelineStats,
            reinterpret_cast<const void*>(bine_dispatch.vkGetPipelineExecutablePropertiesKHR),
            VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
    bine_require(bine_pipelineStats,
            reinterpret_cast<const void*>(bine_dispatch.vkGetPipelineExecutableStatisticsKHR),
            VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
    BbShaderStats::SetAvailable(bine_pipelineStats);
    bine_require(ext.buffer_marker, reinterpret_cast<const void*>(bine_dispatch.vkCmdWriteBufferMarkerAMD),
            VK_AMD_BUFFER_MARKER_EXTENSION_NAME);
    if (ext.buffer_marker && vk13_features.synchronization2 &&
        !bine_dispatch.vkCmdWriteBufferMarker2AMD && bine_dispatch.vkGetDeviceProcAddr) {
        VULKAN_HPP_DEFAULT_DISPATCHER.vkCmdWriteBufferMarker2AMD =
            reinterpret_cast<PFN_vkCmdWriteBufferMarker2AMD>(
                bine_dispatch.vkGetDeviceProcAddr(*device, "vkCmdWriteBufferMarker2AMD"));
    }
    buffer_marker_2 = ext.buffer_marker && vk13_features.synchronization2 &&
                      bine_dispatch.vkCmdWriteBufferMarker2AMD != nullptr;
    bine_require(ext.vertex_input_dynamic_state,
            reinterpret_cast<const void*>(bine_dispatch.vkCmdSetVertexInputEXT),
            VK_EXT_VERTEX_INPUT_DYNAMIC_STATE_EXTENSION_NAME);
    bine_require(ext.multi_draw,
            reinterpret_cast<const void*>(bine_dispatch.vkCmdDrawMultiEXT),
            VK_EXT_MULTI_DRAW_EXTENSION_NAME);
    bine_require(ext.multi_draw,
            reinterpret_cast<const void*>(bine_dispatch.vkCmdDrawMultiIndexedEXT),
            VK_EXT_MULTI_DRAW_EXTENSION_NAME);
    if (bine_multiDrawWanted) {
        std::printf("Multi-draw: %s (max %u)\n",
                    ext.multi_draw ? "device support ok" : "unsupported", max_multi_draw_count);
    }
    bine_require(ext.dynamic_state_3,
            reinterpret_cast<const void*>(bine_dispatch.vkCmdSetColorWriteMaskEXT),
            VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME);
    if (!ext.dynamic_state_3 || !bine_dispatch.vkCmdSetDepthClipEnableEXT) {
        dynamic_depth_clip_enable = false;
    }
    if (!ext.dynamic_state_3 || !bine_dispatch.vkCmdSetDepthClipNegativeOneToOneEXT) {
        dynamic_depth_clip_negative_one_to_one = false;
    }
    if (!ext.dynamic_state_3 || !bine_dispatch.vkCmdSetDepthClampEnableEXT) {
        dynamic_depth_clamp_enable = false;
    }
    bine_require(ext.memory_fd, reinterpret_cast<const void*>(bine_dispatch.vkGetMemoryFdKHR),
            VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
    ext.dma_buf = ext.dma_buf && ext.memory_fd;
    bine_require(ext.memory_host,
            reinterpret_cast<const void*>(bine_dispatch.vkGetMemoryHostPointerPropertiesEXT),
            VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
    ASSERT_MSG(bine_dispatch.vkCmdPushDescriptorSetKHR,
               "the driver does not resolve vkCmdPushDescriptorSetKHR (VK_KHR_push_descriptor)");
    if (bine_dlss) {
        bine_dlss->Initialize(*instance, physical_device, *device);
    }
    graphics_queue = device->getQueue(graphics_family, 0);
    if (readback_family != NoFamily) {
        readback_queue = device->getQueue(readback_family, 0);
        LOG_INFO(Render_Vulkan, "Readback queue: family {}", readback_family);
    }
    if (bine_asyncIndex != NoFamily) {
        async_compute_queue = device->getQueue(compute_family, bine_asyncIndex);
        LOG_INFO(Render_Vulkan, "Async compute queue: family {} queue {}", compute_family, bine_asyncIndex);
    }
}

void Instance::CreateAllocator() {
    const VmaVulkanFunctions bine_functions{
        .vkGetInstanceProcAddr = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetInstanceProcAddr,
        .vkGetDeviceProcAddr = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr,
    };
    // Device memory taken and given back per frame (BB_FRAME_LOG alloc_mb), and every 10 s by
    // kind: VMA blocks (block_size) and dedicated allocations (mirrors, big images), with counts.
    struct AllocKinds {
        std::atomic<u64> block_n, block_b, dedicated_n, dedicated_b, freed_n, freed_b;
        std::atomic<u32> printed;
    };
    static AllocKinds bine_kinds{};
    static VkDeviceSize bine_vmaBlockSize = 0;
    static const auto bine_note = [](VkDeviceSize bine_size, bool bine_alloc) {
        // BB_BIG_ALLOC_STACKS=1 (diagnostics): who allocates device memory of 64 MiB and more (the
        // first 60, with the call stack: module+offset).
        static const bool bine_stacks = bb_env_on("BB_BIG_ALLOC_STACKS");
        static std::atomic<u32> bine_stacksPrinted{0};
        if (bine_stacks && bine_alloc && bine_size >= (VkDeviceSize{64} << 20) && bine_size != bine_vmaBlockSize &&
            bine_stacksPrinted.fetch_add(1) < 60) {
            void* bine_frames[24];
            const int bine_depth = backtrace(bine_frames, 24);
            std::printf("Big allocation: %llu MiB, from:\n", (unsigned long long)(bine_size >> 20));
            std::fflush(stdout);
            backtrace_symbols_fd(bine_frames, bine_depth, 1);
        }
        if (bine_alloc) {
            (bine_size == bine_vmaBlockSize ? bine_kinds.block_n : bine_kinds.dedicated_n).fetch_add(1);
            (bine_size == bine_vmaBlockSize ? bine_kinds.block_b : bine_kinds.dedicated_b).fetch_add(bine_size);
        } else {
            bine_kinds.freed_n.fetch_add(1);
            bine_kinds.freed_b.fetch_add(bine_size);
        }
        const u32 bine_now = BbStats::coarse_second.load(std::memory_order_relaxed);
        if (bine_now - bine_kinds.printed.load(std::memory_order_relaxed) >= 10) {
            bine_kinds.printed.store(bine_now, std::memory_order_relaxed);
            std::printf("Device memory (10 s): %llu VMA blocks %llu MiB, %llu dedicated %llu MiB "
                        "allocated; %llu freed %llu MiB; new mirrors %llu MiB (promoted %llu, merged %llu, compacted %llu), new images %llu MiB\n",
                        (unsigned long long)bine_kinds.block_n.exchange(0),
                        (unsigned long long)(bine_kinds.block_b.exchange(0) >> 20),
                        (unsigned long long)bine_kinds.dedicated_n.exchange(0),
                        (unsigned long long)(bine_kinds.dedicated_b.exchange(0) >> 20),
                        (unsigned long long)bine_kinds.freed_n.exchange(0),
                        (unsigned long long)(bine_kinds.freed_b.exchange(0) >> 20),
                        (unsigned long long)(BbStats::mirror_new_bytes.exchange(0) >> 20),
                        (unsigned long long)(BbStats::mirror_new_by[0].exchange(0) >> 20),
                        (unsigned long long)(BbStats::mirror_new_by[1].exchange(0) >> 20),
                        (unsigned long long)(BbStats::mirror_new_by[2].exchange(0) >> 20),
                        (unsigned long long)(BbStats::image_new_bytes.exchange(0) >> 20));
        }
    };
    static const VmaDeviceMemoryCallbacks bine_callbacks{
        .pfnAllocate = [](VmaAllocator, uint32_t, VkDeviceMemory, VkDeviceSize bine_size, void*) {
            BbStats::device_alloc_bytes.fetch_add(bine_size, std::memory_order_relaxed);
            bine_note(bine_size, true);
        },
        .pfnFree = [](VmaAllocator, uint32_t, VkDeviceMemory, VkDeviceSize bine_size, void*) {
            BbStats::device_free_bytes.fetch_add(bine_size, std::memory_order_relaxed);
            bine_note(bine_size, false);
        },
    };
    // 64 MiB blocks (VMA's default is 256): a block goes back to the driver only once empty,
    // and images freed here and there (the texture collector) left big blocks mostly empty
    // and held. BB_VMA_BLOCK_MB=N.
    static const VkDeviceSize bine_blockSize = [] {
        const char* bine_env = bb_env("BB_VMA_BLOCK_MB");
        return VkDeviceSize(bine_env ? std::max(1ul, std::strtoul(bine_env, nullptr, 10)) : 64ul) << 20;
    }();
    bine_vmaBlockSize = bine_blockSize;
    const VmaAllocatorCreateInfo bine_info{
        .flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT,
        .physicalDevice = physical_device,
        .device = *device,
        .preferredLargeHeapBlockSize = bine_blockSize,
        .pDeviceMemoryCallbacks = &bine_callbacks,
        .pVulkanFunctions = &bine_functions,
        .instance = *instance,
        .vulkanApiVersion = TargetVulkanApiVersion,
    };
    Check<"create the memory allocator">(vk::Result(vmaCreateAllocator(&bine_info, &allocator)));
    stats_instance = this;
}

void VmaDeviceUsage(u64& bine_blockBytes, u64& bine_allocationBytes) {
    bine_blockBytes = bine_allocationBytes = 0;
    if (!stats_instance) {
        return;
    }
    const auto& bine_memory = stats_instance->GetMemoryProperties();
    std::array<VmaBudget, VK_MAX_MEMORY_HEAPS> bine_budgets{};
    vmaGetHeapBudgets(stats_instance->GetAllocator(), bine_budgets.data());
    for (u32 bine_heap = 0; bine_heap < bine_memory.memoryHeapCount; ++bine_heap) {
        if (bine_memory.memoryHeaps[bine_heap].flags & vk::MemoryHeapFlagBits::eDeviceLocal) {
            bine_blockBytes += bine_budgets[bine_heap].statistics.blockBytes;
            bine_allocationBytes += bine_budgets[bine_heap].statistics.allocationBytes;
        }
    }
}

void VmaDeviceBudget(u64& bine_usageBytes, u64& bine_budgetBytes) {
    bine_usageBytes = bine_budgetBytes = 0;
    if (!stats_instance) {
        return;
    }
    const auto& bine_memory = stats_instance->GetMemoryProperties();
    std::array<VmaBudget, VK_MAX_MEMORY_HEAPS> bine_budgets{};
    vmaGetHeapBudgets(stats_instance->GetAllocator(), bine_budgets.data());
    for (u32 bine_heap = 0; bine_heap < bine_memory.memoryHeapCount; ++bine_heap) {
        if (bine_memory.memoryHeaps[bine_heap].flags & vk::MemoryHeapFlagBits::eDeviceLocal) {
            bine_usageBytes += bine_budgets[bine_heap].usage;
            bine_budgetBytes += bine_budgets[bine_heap].budget;
        }
    }
}

void Instance::ComputeMemoryBudget() {
    vk::PhysicalDeviceMemoryBudgetPropertiesEXT bine_budget{};
    vk::PhysicalDeviceMemoryProperties2 bine_props{.pNext = ext.memory_budget ? &bine_budget : nullptr};
    physical_device.getMemoryProperties2(&bine_props);
    const auto& bine_heaps = bine_props.memoryProperties;
    u64 bine_initialUsage = 0;
    u64 bine_localMemory = 0;
    for (u32 bine_i = 0; bine_i < bine_heaps.memoryHeapCount; ++bine_i) {
        const bool bine_local = bool(bine_heaps.memoryHeaps[bine_i].flags & vk::MemoryHeapFlagBits::eDeviceLocal);
        if (!bine_local && !IsIntegrated()) {
            continue; // system memory of discrete GPUs does not count
        }
        counted_heaps.push_back(bine_i);
        bine_localMemory += bine_local ? bine_heaps.memoryHeaps[bine_i].size : 0;
        if (ext.memory_budget) {
            bine_initialUsage += bine_budget.heapUsage[bine_i];
            total_memory_budget += bine_budget.heapBudget[bine_i];
        } else {
            total_memory_budget += bine_heaps.memoryHeaps[bine_i].size;
        }
    }
    if (VramLimit() != 0) {
        total_memory_budget = std::min(total_memory_budget, VramLimit());
    }
    if (!IsIntegrated()) {
        // Some for the system.
        total_memory_budget -= std::min<u64>(total_memory_budget / 8, 1_GB);
        return;
    }
    // At least 8 GiB left for the system on integrated GPUs.
    const s64 bine_available = s64(total_memory_budget - bine_initialUsage);
    total_memory_budget = u64(std::max<s64>(bine_available - s64(8_GB), s64(bine_localMemory)));
}

u64 Instance::GetDeviceMemoryUsage() const {
    vk::PhysicalDeviceMemoryBudgetPropertiesEXT bine_budget{};
    vk::PhysicalDeviceMemoryProperties2 bine_props{.pNext = &bine_budget};
    physical_device.getMemoryProperties2(&bine_props);
    u64 bine_usage = 0;
    for (const u32 bine_heap : counted_heaps) {
        bine_usage += bine_budget.heapUsage[bine_heap];
    }
    return bine_usage;
}

u64 Instance::GetDeviceMemoryBudgetNow() const {
    vk::PhysicalDeviceMemoryBudgetPropertiesEXT bine_budget{};
    vk::PhysicalDeviceMemoryProperties2 bine_props{.pNext = &bine_budget};
    physical_device.getMemoryProperties2(&bine_props);
    u64 bine_total = 0;
    for (const u32 bine_heap : counted_heaps) {
        bine_total += bine_budget.heapBudget[bine_heap];
    }
    return VramLimit() != 0 ? std::min(bine_total, VramLimit()) : bine_total;
}

void Instance::ReadFormats() {
    const auto bine_read = [&](vk::Format bine_format) {
        if (!format_features.contains(bine_format)) {
            vk::FormatProperties3 bine_props3{};
            vk::FormatProperties2 bine_props2{.pNext = &bine_props3};
            physical_device.getFormatProperties2(bine_format, &bine_props2);
            vk::FormatFeatureFlags2 bine_features = bine_props3.optimalTilingFeatures | bine_props3.bufferFeatures;
            if (ImitateNvidia()) {
                bine_features &= ~NvidiaMissingFeatures(bine_format);
            }
            format_features.emplace(bine_format, bine_features);
        }
    };
    for (const auto& bine_format : GcnToVk::SurfaceFormats()) {
        bine_read(bine_format.vk_format);
    }
    for (const auto& bine_format : GcnToVk::DepthFormats()) {
        bine_read(bine_format.vk_format);
    }
    // Stand-ins and the presenter's formats.
    for (const auto bine_format : {vk::Format::eR8G8Unorm, vk::Format::eR8Unorm,
                              vk::Format::eD32SfloatS8Uint, vk::Format::eD24UnormS8Uint,
                              vk::Format::eB8G8R8A8Srgb, vk::Format::eB8G8R8A8Unorm,
                              vk::Format::eA2R10G10B10UnormPack32}) {
        bine_read(bine_format);
    }

    // Views of other formats on block compressed images.
    vk::PhysicalDeviceImageFormatInfo2 bine_viewInfo{};
    bine_viewInfo.format = vk::Format::eBc1RgbaUnormBlock;
    bine_viewInfo.type = vk::ImageType::e2D;
    bine_viewInfo.tiling = vk::ImageTiling::eOptimal;
    bine_viewInfo.usage = vk::ImageUsageFlagBits::eSampled;
    bine_viewInfo.flags = vk::ImageCreateFlagBits::eBlockTexelViewCompatible;
    const vk::ResultValue<vk::ImageFormatProperties2> bine_blockView =
        physical_device.getImageFormatProperties2(bine_viewInfo);
    block_texel_view = vk::Result::eSuccess == bine_blockView.result;

    for (const auto& bine_format : GcnToVk::SurfaceFormats()) {
        if (!IsFormatSupported(bine_format.vk_format, bine_format.flags)) {
            LOG_WARNING(Render_Vulkan, "Format {} (data {}, number {}) lacks {}",
                        vk::to_string(bine_format.vk_format), u32(bine_format.data_format),
                        u32(bine_format.number_format),
                        vk::to_string(bine_format.flags & ~FormatFeatures(bine_format.vk_format)));
        }
    }
    for (const auto& bine_format : GcnToVk::DepthFormats()) {
        if (!IsFormatSupported(bine_format.vk_format, bine_format.flags)) {
            LOG_WARNING(Render_Vulkan, "Depth format {} (z {}, stencil {}) lacks {}",
                        vk::to_string(bine_format.vk_format), u32(bine_format.z_format),
                        u32(bine_format.stencil_format),
                        vk::to_string(bine_format.flags & ~FormatFeatures(bine_format.vk_format)));
        }
    }
}

vk::ResultValue<vk::ImageFormatProperties2> Instance::GetImageFormatProperties(
    vk::Format bine_format, vk::ImageType bine_type, vk::ImageTiling bine_tiling, vk::ImageUsageFlags bine_usage,
    vk::ImageCreateFlags bine_flags) const {
    const ImageFormatKey bine_key{bine_format, bine_type, bine_tiling, bine_usage, bine_flags};
    {
        std::scoped_lock bine_lock{image_format_mutex};
        if (const auto bine_it = image_format_cache.find(bine_key); bine_it != image_format_cache.end()) {
            vk::ImageFormatProperties2 bine_properties{};
            bine_properties.imageFormatProperties = bine_it->second.properties;
            return {bine_it->second.result, std::move(bine_properties)};
        }
    }
    auto bine_answer = physical_device.getImageFormatProperties2(vk::PhysicalDeviceImageFormatInfo2{
        .format = bine_format,
        .type = bine_type,
        .tiling = bine_tiling,
        .usage = bine_usage,
        .flags = bine_flags,
    });
    // A refusal is as stable as the answer; running out of memory or a lost device is not.
    if (bine_answer.result == vk::Result::eSuccess ||
        bine_answer.result == vk::Result::eErrorFormatNotSupported) {
        const ImageFormatValue bine_value{.result = bine_answer.result,
                                     .properties = bine_answer.value.imageFormatProperties};
        std::scoped_lock bine_lock{image_format_mutex};
        image_format_cache.try_emplace(bine_key, bine_value);
    }
    return bine_answer;
}

vk::FormatFeatureFlags2 Instance::FormatFeatures(vk::Format bine_format) const {
    if (const auto bine_it = format_features.find(bine_format); bine_it != format_features.end()) {
        return bine_it->second;
    }
    // Not among the GCN formats: asked of the driver (rare; not cached, the table is shared).
    vk::FormatProperties3 bine_props3{};
    vk::FormatProperties2 bine_props2{.pNext = &bine_props3};
    physical_device.getFormatProperties2(bine_format, &bine_props2);
    return bine_props3.optimalTilingFeatures | bine_props3.bufferFeatures;
}

bool Instance::IsFormatSupported(vk::Format bine_format, vk::FormatFeatureFlags2 bine_flags) const {
    return bine_format == vk::Format::eUndefined || (FormatFeatures(bine_format) & bine_flags) == bine_flags;
}

vk::Format Instance::GetSupportedFormat(vk::Format bine_format, vk::FormatFeatureFlags2 bine_flags) const {
    if (IsFormatSupported(bine_format, bine_flags)) [[likely]] {
        return bine_format;
    }
    const auto bine_firstSupported = [&](std::initializer_list<vk::Format> bine_candidates) {
        for (const auto bine_candidate : bine_candidates) {
            if (IsFormatSupported(bine_candidate, bine_flags)) {
                return bine_candidate;
            }
        }
        return bine_format;
    };
    switch (bine_format) {
    case vk::Format::eD16UnormS8Uint:
        return bine_firstSupported({vk::Format::eD24UnormS8Uint, vk::Format::eD32SfloatS8Uint});
    case vk::Format::eR8Srgb:
        return bine_firstSupported({vk::Format::eR8Unorm});
    case vk::Format::eR8G8Srgb:
        return bine_firstSupported({vk::Format::eR8G8Unorm});
    default:
        return bine_format;
    }
}

} // namespace Vulkan
