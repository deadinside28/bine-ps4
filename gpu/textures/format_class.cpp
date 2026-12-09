// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport textures: thin C++ adapter delegating format compatibility checks to
// `bine-sdk/include/bine/gpu_resources_abi.h`.
#include "textures/format_class.h"

#include <bine/gpu_resources_abi.h>

namespace VideoCore {

bool IsVulkanFormatCompatible(vk::Format base, vk::Format view) {
    const BineGpuResourcesApi* api = bine_gpu_resources_get_api();
    if (bine_gpu_resources_api_usable(api) == 0) {
        return base == view || view == vk::Format::eUndefined;
    }
    return api->is_format_compatible(static_cast<uint32_t>(base), static_cast<uint32_t>(view)) != 0;
}

} // namespace VideoCore
