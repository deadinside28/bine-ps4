/* SPDX-FileCopyrightText: Copyright 2026 bine contributors
 * SPDX-License-Identifier: 0BSD
 *
 * bine-sdk: one include for contributors, mod authors, and platform frontends.
 *
 *   base.h                C99 ABI macros, logging sink, and environment interface
 *   mod_api.h             the mods SDK's API version (BINE_MOD_API_VERSION, docs/MODDING.md)
 *   dev_inspector.h       bine-dev-sdk: what the v2 translator knows about a draw call
 *   dev_module.h          bine-dev-sdk: export HLE functions from a module in a few lines
 *   frontend.h            platform/CPU frontend <-> core ABI (BineFrontendModule)
 *   shader_frontend_abi.h external shader frontend ABI (RegisterModel, IShaderFrontend vtable)
 *   gpu_vulkan_abi.h      platform-neutral Vulkan core backend ABI (BineGpuVulkanApi)
 *   gpu_resources_abi.h   platform-neutral GPU buffers, textures, and memory ABI (BineGpuResourcesApi)
 *   gpu_upscale_abi.h     platform-neutral upscaling, frame-gen, post & capture ABI (BineGpuUpscaleApi)
 *   gpu_render_abi.h      platform-neutral render submission, bindless, GPL & scheduler ABI (BineGpuRenderApi)
 *
 * See docs/DEV_SDK.md. */
#ifndef BINE_SDK_H
#define BINE_SDK_H

#include "base.h"
#include "mod_api.h"
#include "dev_inspector.h"
#include "dev_module.h"
#include "frontend.h"
#include "shader_frontend_abi.h"
#include "gpu_vulkan_abi.h"
#include "gpu_resources_abi.h"
#include "gpu_upscale_abi.h"
#include "gpu_render_abi.h"

#endif /* BINE_SDK_H */
