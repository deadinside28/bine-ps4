// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: zero-allocation C99 ABI table loader for `bine-sdk/include/bine/gpu_render_abi.h`.
// Uses direct weak-symbol resolution when `libbine_core.so` is linked into the process, with
// `dlsym` / `dlopen` fallback for standalone unit-test binaries.
#pragma once

#include <atomic>
#include <cstdio>
#include <cstdlib>

#include <bine/gpu_render_abi.h>

#if !defined(_WIN32)
#include <dlfcn.h>
#if defined(__GNUC__) || defined(__clang__)
#pragma weak bine_gpu_render_get_api
#endif
#else
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace Vulkan::RenderAbi {

[[nodiscard]] inline const BineGpuRenderApi* ResolveRenderApiSlow() noexcept {
    BineGpuRenderGetApiFn getter = &bine_gpu_render_get_api;
#if !defined(_WIN32)
    if (getter == nullptr) {
        getter = reinterpret_cast<BineGpuRenderGetApiFn>(
            ::dlsym(RTLD_DEFAULT, BINE_GPU_RENDER_ENTRY_SYMBOL));
    }
    if (getter == nullptr) {
        const char* env_path = std::getenv("BINE_CORE_LIB_PATH");
        void* handle = ::dlopen(
            (env_path != nullptr && env_path[0] != '\0') ? env_path : "libbine_core.so",
            RTLD_NOW | RTLD_LOCAL);
        if (handle != nullptr) {
            getter = reinterpret_cast<BineGpuRenderGetApiFn>(
                ::dlsym(handle, BINE_GPU_RENDER_ENTRY_SYMBOL));
        }
    }
#else
    if (getter == nullptr) {
        HMODULE mod = ::GetModuleHandleA("bine_core.dll");
        if (mod == nullptr) {
            const char* env_path = std::getenv("BINE_CORE_LIB_PATH");
            mod = ::LoadLibraryA(
                (env_path != nullptr && env_path[0] != '\0') ? env_path : "bine_core.dll");
        }
        if (mod != nullptr) {
            getter = reinterpret_cast<BineGpuRenderGetApiFn>(
                reinterpret_cast<void*>(::GetProcAddress(mod, BINE_GPU_RENDER_ENTRY_SYMBOL)));
        }
    }
#endif
    const BineGpuRenderApi* api = (getter != nullptr) ? getter() : nullptr;
    if (!bine_gpu_render_api_usable(api)) {
        std::fprintf(stderr,
                     "Fatal: BineCore GPU Render C99 ABI (%s v%u) unavailable or incompatible\n",
                     BINE_GPU_RENDER_ENTRY_SYMBOL, BINE_GPU_RENDER_ABI_VERSION);
        std::abort();
    }
    return api;
}

[[nodiscard]] inline const BineGpuRenderApi* RequireRenderApi() noexcept {
    static std::atomic<const BineGpuRenderApi*> cached{nullptr};
    const BineGpuRenderApi* api = cached.load(std::memory_order_acquire);
    if (api != nullptr) [[likely]] {
        return api;
    }
    api = ResolveRenderApiSlow();
    cached.store(api, std::memory_order_release);
    return api;
}

} // namespace Vulkan::RenderAbi
