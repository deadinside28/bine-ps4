// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport textures: thin C++ adapter translating PS4 GCN S# descriptors into
// `bine-sdk/include/bine/gpu_resources_abi.h` `BineGpuSamplerConfig`.
#include "textures/sampler.h"

#include <array>

#include "common/assert.h"
#include "render/gcn_to_vk.h"
#include "vulkan/instance.h"

namespace VideoCore {

namespace {

[[nodiscard]] const BineGpuResourcesApi* RequireResourcesApi() {
    const BineGpuResourcesApi* api = bine_gpu_resources_get_api();
    ASSERT_MSG(bine_gpu_resources_api_usable(api) != 0,
               "BineCore GPU Resources C99 ABI unavailable or version mismatch");
    return api;
}

} // namespace

Sampler::Sampler(const Vulkan::Instance& instance, const Gcn::Sampler& sampler,
                 Gcn::BorderColorBuffer border_color_base, bool is_depth, float extra_lod_bias)
    : api_{RequireResourcesApi()} {
    namespace ToVk = Vulkan::GcnToVk;
    const bool anisotropic = Gcn::IsAnisoFilter(sampler.xy_mag_filter) ||
                             Gcn::IsAnisoFilter(sampler.xy_min_filter);
    const vk::BorderColor border = ToVk::BorderColor(sampler.border_color_type);

    BineGpuSamplerConfig cfg{};
    bine_gpu_sampler_config_init(&cfg);
    cfg.mag_filter = static_cast<uint32_t>(ToVk::Filter(sampler.xy_mag_filter));
    cfg.min_filter = static_cast<uint32_t>(ToVk::Filter(sampler.xy_min_filter));
    cfg.mipmap_mode = static_cast<uint32_t>(ToVk::MipFilter(sampler.mip_filter));
    cfg.address_mode_u = static_cast<uint32_t>(ToVk::ClampMode(sampler.clamp_x));
    cfg.address_mode_v = static_cast<uint32_t>(ToVk::ClampMode(sampler.clamp_y));
    cfg.address_mode_w = static_cast<uint32_t>(ToVk::ClampMode(sampler.clamp_z));
    cfg.mip_lod_bias = sampler.LodBias() + extra_lod_bias;
    cfg.anisotropy_enable = anisotropic ? 1u : 0u;
    cfg.max_anisotropy = sampler.MaxAniso();
    cfg.compare_enable = is_depth ? 1u : 0u;
    cfg.compare_op = static_cast<uint32_t>(ToVk::DepthCompare(sampler.depth_compare_func));
    cfg.min_lod = sampler.MinLod();
    cfg.max_lod = sampler.MaxLod();
    cfg.border_color = static_cast<uint32_t>(border);
    if (border == vk::BorderColor::eFloatCustomEXT) {
        const auto* table = border_color_base.Address<const std::array<float, 4>*>();
        const auto& rgba = table[sampler.border_color_ptr];
        cfg.custom_border_rgba[0] = rgba[0];
        cfg.custom_border_rgba[1] = rgba[1];
        cfg.custom_border_rgba[2] = rgba[2];
        cfg.custom_border_rgba[3] = rgba[3];
    }

    BineGpuVkSampler raw_samp = nullptr;
    const int32_t rc =
        api_->sampler_create(instance.AbiHandle(), &cfg, &abi_handle_, &raw_samp);
    ASSERT_MSG(rc == 0 && abi_handle_ != nullptr && raw_samp != nullptr,
               "sampler_create failed ({})", rc);
    raw_handle_ = vk::Sampler{static_cast<VkSampler>(raw_samp)};
}

Sampler::Sampler(Sampler&& other) noexcept
    : lru_id{other.lru_id},
      api_{other.api_},
      abi_handle_{std::exchange(other.abi_handle_, nullptr)},
      raw_handle_{std::exchange(other.raw_handle_, vk::Sampler{})} {}

Sampler& Sampler::operator=(Sampler&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    if (api_ != nullptr && abi_handle_ != nullptr) {
        api_->sampler_destroy(abi_handle_);
    }
    lru_id = other.lru_id;
    api_ = other.api_;
    abi_handle_ = std::exchange(other.abi_handle_, nullptr);
    raw_handle_ = std::exchange(other.raw_handle_, vk::Sampler{});
    return *this;
}

Sampler::~Sampler() {
    if (api_ != nullptr && abi_handle_ != nullptr) {
        api_->sampler_destroy(abi_handle_);
        abi_handle_ = nullptr;
    }
    raw_handle_ = vk::Sampler{};
}

} // namespace VideoCore
