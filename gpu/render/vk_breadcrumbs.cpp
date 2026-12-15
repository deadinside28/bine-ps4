// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: thin C++ adapter over `bine-sdk/include/bine/gpu_render_abi.h` for `Breadcrumbs`
// (`VK_AMD_buffer_marker` + `VK_EXT_device_fault`), reading hot-path flags inline in ~0 ns.

#include "render/vk_breadcrumbs.h"

#include <atomic>
#include <cstring>
#include <mutex>

#include "render/render_abi_loader.h"
#include "shim/bb_env.h"
#include "shim/bine_host_bridge.h"
#include "textures/texture_view_trace.h"
#include "vulkan/instance.h"

namespace Vulkan::Breadcrumbs {

namespace {

int32_t VmaInfoTrampoline(void* /*user_data*/, uint64_t address, int32_t* out_prot,
                          int32_t* out_type, uint64_t* out_end) noexcept {
    try {
        int prot = 0;
        int type = 0;
        uintptr_t end = 0;
        if (!BineHost::VmaInfo(address, &prot, &type, &end)) {
            return 0;
        }
        if (out_prot != nullptr) {
            *out_prot = static_cast<int32_t>(prot);
        }
        if (out_type != nullptr) {
            *out_type = static_cast<int32_t>(type);
        }
        if (out_end != nullptr) {
            *out_end = static_cast<uint64_t>(end);
        }
        return 1;
    } catch (...) {
        return 0;
    }
}

int32_t LookupViewTrampoline(void* /*user_data*/, uint64_t view_handle,
                             BineGpuBreadcrumbsViewLookup* out_lookup) noexcept {
    try {
        if (out_lookup == nullptr || !VideoCore::TextureViewTrace::Enabled()) {
            return 0;
        }
        const auto lk = VideoCore::TextureViewTrace::LookupView(view_handle);
        bine_gpu_breadcrumbs_view_lookup_init(out_lookup);
        out_lookup->image_uid = lk.info.image_uid;
        out_lookup->address = lk.info.address;
        out_lookup->created_pass = lk.info.created_pass;
        out_lookup->freed_age = lk.freed_age;
        out_lookup->known = lk.known ? 1u : 0u;
        out_lookup->freed = lk.freed ? 1u : 0u;
        return lk.known ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

void EnsureBreadcrumbsConfigured() {
    static std::once_flag once;
    std::call_once(once, [] {
        BineGpuBreadcrumbsConfig cfg{};
        bine_gpu_breadcrumbs_config_init(&cfg);
        cfg.enabled = bb_env_off("BB_BREADCRUMBS") ? 0u : 1u;
        cfg.internal_crumbs_enabled = bb_env_on("BB_INTERNAL_CRUMBS") ? 1u : 0u;
        const char* bc_env = bb_env("BB_BREADCRUMBS");
        const bool draw_on =
            bb_env_on("BB_DRAW_BREADCRUMBS") ||
            (bc_env != nullptr &&
             (std::strcmp(bc_env, "draws") == 0 || std::strcmp(bc_env, "all") == 0));
        cfg.draw_crumbs_enabled = draw_on ? 1u : 0u;
        cfg.vma_info_fn = &VmaInfoTrampoline;
        cfg.lookup_view_fn = &LookupViewTrampoline;
        cfg.user_data = nullptr;
        RenderAbi::RequireRenderApi()->breadcrumbs_configure(&cfg);
    });
}

// The state is the core's shared memory, written there; it reaches us through a const pointer.
// Loads go through std::atomic_ref<T> over a const_cast: Apple's libc++ has no atomic_ref<const T>.
[[nodiscard]] const BineGpuBreadcrumbsSharedState* SharedState() noexcept {
    static const BineGpuBreadcrumbsSharedState* const st =
        RenderAbi::RequireRenderApi()->breadcrumbs_shared_state();
    return st;
}

void CopyPassAttachmentToAbi(const PassAttachmentTrace& src,
                             BineGpuPassAttachmentTrace& dst) noexcept {
    dst.view = src.view;
    dst.address = src.address;
    dst.image_uid = src.image_uid;
    dst.htile = src.htile;
    dst.cmask = src.cmask;
    dst.fmask = src.fmask;
    dst.guest_size = src.guest_size;
    dst.format = src.format;
    dst.width = src.width;
    dst.height = src.height;
    dst.depth = src.depth;
    dst.usage = src.usage;
    dst.layout = src.layout;
    dst.created_pass = src.created_pass;
    dst.freed_pass = src.freed_pass;
    dst.samples = src.samples;
    dst.load = src.load;
    dst.store = src.store;
    dst.stencil_load = src.stencil_load;
    dst.known = src.known;
    dst.freed = src.freed;
    dst.reused = src.reused;
    dst.reserved0 = 0u;
}

} // namespace

u32 NewStream(const Instance& instance, const char* name) {
    EnsureBreadcrumbsConfigured();
    return RenderAbi::RequireRenderApi()->breadcrumbs_new_stream(instance.AbiHandle(), name);
}

bool Enabled() noexcept {
    const BineGpuBreadcrumbsSharedState* st = SharedState();
    return st != nullptr &&
           std::atomic_ref<uint32_t>(const_cast<uint32_t&>(st->enabled)).load(std::memory_order_acquire) != 0u;
}

bool DrawCrumbsEnabled() noexcept {
    const BineGpuBreadcrumbsSharedState* st = SharedState();
    return st != nullptr && std::atomic_ref<uint32_t>(const_cast<uint32_t&>(st->draw_crumbs_enabled))
                                    .load(std::memory_order_acquire) != 0u;
}

bool InternalCrumbsEnabled() noexcept {
    const BineGpuBreadcrumbsSharedState* st = SharedState();
    return st != nullptr && std::atomic_ref<uint32_t>(const_cast<uint32_t&>(st->internal_crumbs_enabled))
                                    .load(std::memory_order_acquire) != 0u;
}

u32 Note(u32 stream, const Crumb& crumb) {
    if (!Enabled()) {
        return 0u;
    }
    BineGpuCrumb abi{};
    bine_gpu_crumb_init(&abi);
    abi.kind = static_cast<uint32_t>(crumb.kind);
    abi.args_slot = crumb.args_slot;
    abi.pass_info = crumb.pass_info;
    abi.count[0] = crumb.count[0];
    abi.count[1] = crumb.count[1];
    abi.count[2] = crumb.count[2];
    abi.name = crumb.name;
    abi.hash[0] = crumb.hash[0];
    abi.hash[1] = crumb.hash[1];
    abi.program[0] = crumb.program[0];
    abi.program[1] = crumb.program[1];
    abi.address = crumb.address;
    abi.bytes = crumb.bytes;
    for (u32 i = 0; i < Crumb::MaxReads; ++i) {
        abi.reads[i] = crumb.reads[i];
        abi.read_sizes[i] = crumb.read_sizes[i];
        abi.read_kinds[i] = crumb.read_kinds[i];
    }
    return RenderAbi::RequireRenderApi()->breadcrumbs_note(stream, &abi);
}

u32 NotePass(const PassTrace& pass) {
    if (!Enabled()) {
        return ~0u;
    }
    BineGpuPassTrace abi{};
    bine_gpu_pass_trace_init(&abi);
    for (u32 i = 0; i < BINE_GPU_RENDER_MAX_COLOR_ATTACHMENTS; ++i) {
        CopyPassAttachmentToAbi(pass.colors[i], abi.colors[i]);
    }
    CopyPassAttachmentToAbi(pass.depth, abi.depth);
    abi.width = pass.width;
    abi.height = pass.height;
    abi.layers = pass.layers;
    abi.pass_tick = pass.pass_tick;
    abi.num_colors = pass.num_colors;
    abi.resumed = pass.resumed;
    abi.mixed = pass.mixed;
    abi.secondary_contents = pass.secondary_contents;
    return RenderAbi::RequireRenderApi()->breadcrumbs_note_pass(&abi);
}

void Mark(vk::CommandBuffer cmdbuf, u32 stream, u32 id, bool after) {
    if (!Enabled() || id == 0u || !cmdbuf) {
        return;
    }
    RenderAbi::RequireRenderApi()->breadcrumbs_mark(
        reinterpret_cast<BineGpuVkCommandBuffer>(static_cast<VkCommandBuffer>(cmdbuf)), stream, id,
        after ? 1 : 0);
}

u32 ArgsSlot() {
    if (!Enabled()) {
        return ~0u;
    }
    return RenderAbi::RequireRenderApi()->breadcrumbs_args_slot();
}

void CopyArgs(vk::CommandBuffer cmdbuf, vk::Buffer args, u64 offset, u32 slot) {
    if (!Enabled() || slot == ~0u || !cmdbuf || !args) {
        return;
    }
    RenderAbi::RequireRenderApi()->breadcrumbs_copy_args(
        reinterpret_cast<BineGpuVkCommandBuffer>(static_cast<VkCommandBuffer>(cmdbuf)),
        reinterpret_cast<BineGpuVkBuffer>(static_cast<VkBuffer>(args)), offset, slot);
}

void ReportDeviceLost(const char* where) {
    EnsureBreadcrumbsConfigured();
    RenderAbi::RequireRenderApi()->breadcrumbs_report_device_lost(where);
}

void ReportStuck(const char* where) {
    EnsureBreadcrumbsConfigured();
    RenderAbi::RequireRenderApi()->breadcrumbs_report_stuck(where);
}

void ReportUnfinished(const char* where) {
    EnsureBreadcrumbsConfigured();
    RenderAbi::RequireRenderApi()->breadcrumbs_report_unfinished(where);
}

void PrintProgress() {
    if (!Enabled()) {
        return;
    }
    RenderAbi::RequireRenderApi()->breadcrumbs_print_progress();
}

} // namespace Vulkan::Breadcrumbs
