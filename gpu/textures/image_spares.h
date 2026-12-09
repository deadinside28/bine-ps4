// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport textures: thin C++ adapter over `bine-sdk/include/bine/gpu_resources_abi.h` for
// background WDDM/VMA `ImageSpares`.
#pragma once

#include "common/types.h"
#include "vulkan/vk_common.h"

VK_DEFINE_HANDLE(VmaAllocator)

namespace VideoCore::ImageSpares {

void Start(vk::Device device, VmaAllocator allocator, u64 budget);
void Stop();
void Trim(vk::DeviceSize keep_bytes);

} // namespace VideoCore::ImageSpares
