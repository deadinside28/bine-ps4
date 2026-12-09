// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_PASS_TRACE: thin C++ adapter delegating view tombstone registry operations to `BineCore`
// via `bine-sdk/include/bine/gpu_resources_abi.h`.
#include "textures/texture_view_trace.h"

#include <mutex>

#include <bine/gpu_resources_abi.h>

#include "common/assert.h"
#include "shim/bb_env.h"

namespace VideoCore::TextureViewTrace {

namespace {

[[nodiscard]] const BineGpuResourcesApi* EnsureTraceApi() noexcept {
    static std::once_flag once;
    static const BineGpuResourcesApi* cached_api = nullptr;
    static bool cached_on = false;
    std::call_once(once, [] {
        cached_on = bb_env_on("BB_PASS_TRACE") != 0;
        const BineGpuResourcesApi* api = bine_gpu_resources_get_api();
        ASSERT_MSG(bine_gpu_resources_api_usable(api) != 0,
                   "BineCore GPU Resources C99 ABI unavailable or version mismatch");
        cached_api = api;
        cached_api->view_trace_set_enabled(cached_on ? 1 : 0);
    });
    return cached_api;
}

} // namespace

bool Enabled() noexcept {
    static const bool on = [] {
        const BineGpuResourcesApi* api = EnsureTraceApi();
        return api->view_trace_is_enabled() != 0;
    }();
    return on;
}

u32 CurrentPass() noexcept {
    return EnsureTraceApi()->view_trace_current_pass();
}

void NextPass() noexcept {
    if (Enabled()) {
        EnsureTraceApi()->view_trace_next_pass();
    }
}

void RegisterView(const ViewInfo& bine_info) noexcept {
    if (!Enabled() || bine_info.view == 0) {
        return;
    }
    BineGpuViewTraceInfo abi_info{};
    bine_gpu_view_trace_info_init(&abi_info);
    abi_info.view = bine_info.view;
    abi_info.image_uid = bine_info.image_uid;
    abi_info.address = bine_info.address;
    abi_info.htile = bine_info.htile;
    abi_info.cmask = bine_info.cmask;
    abi_info.fmask = bine_info.fmask;
    abi_info.guest_size = bine_info.guest_size;
    abi_info.format = bine_info.format;
    abi_info.width = bine_info.width;
    abi_info.height = bine_info.height;
    abi_info.depth = bine_info.depth;
    abi_info.usage = bine_info.usage;
    abi_info.samples = bine_info.samples;
    abi_info.created_pass = bine_info.created_pass;
    EnsureTraceApi()->view_trace_register(&abi_info);
}

void UnregisterView(u64 bine_view) noexcept {
    if (!Enabled() || bine_view == 0) {
        return;
    }
    EnsureTraceApi()->view_trace_unregister(bine_view);
}

Lookup LookupView(u64 bine_view) noexcept {
    Lookup out{};
    if (!Enabled() || bine_view == 0) {
        return out;
    }
    BineGpuViewTraceLookup abi_lk{};
    bine_gpu_view_trace_lookup_init(&abi_lk);
    if (EnsureTraceApi()->view_trace_lookup(bine_view, &abi_lk) != 0 || abi_lk.known == 0u) {
        return out;
    }
    out.info.view = abi_lk.info.view;
    out.info.image_uid = abi_lk.info.image_uid;
    out.info.address = abi_lk.info.address;
    out.info.htile = abi_lk.info.htile;
    out.info.cmask = abi_lk.info.cmask;
    out.info.fmask = abi_lk.info.fmask;
    out.info.guest_size = abi_lk.info.guest_size;
    out.info.format = abi_lk.info.format;
    out.info.width = abi_lk.info.width;
    out.info.height = abi_lk.info.height;
    out.info.depth = abi_lk.info.depth;
    out.info.usage = abi_lk.info.usage;
    out.info.samples = abi_lk.info.samples;
    out.info.created_pass = abi_lk.info.created_pass;
    out.known = abi_lk.known != 0u;
    out.freed = abi_lk.freed != 0u;
    out.reused = abi_lk.reused != 0u;
    out.age = abi_lk.age;
    out.freed_age = abi_lk.freed_age;
    out.previous_freed_age = abi_lk.previous_freed_age;
    return out;
}

} // namespace VideoCore::TextureViewTrace
