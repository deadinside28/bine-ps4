// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Wave 5 Task 3: Parallel primary WorkerCommandStream implementation, SUSPENDING/RESUMING stitching,
// heap-backed WorkerPrimaryPool, and direct compute in stream for the bine-ps4 translation layer.

#include "render/worker_command_stream.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

#include "memory/chunk_epoch.h"
#include "shim/bb_env.h"

namespace Vulkan::GameVkDirect {

namespace {

std::atomic<u32> g_env_epoch{1};
std::atomic<u8> g_cached_primary_streams{0xFFu};
std::atomic<u8> g_cached_primary_compute{0xFFu};

bool ReadPrimaryStreamsEnvUncached() noexcept {
    return bb_env_on("BB_PRIMARY_WORKER_STREAMS") != 0;
}

bool ReadPrimaryComputeEnvUncached() noexcept {
    return bb_env_on("BB_PRIMARY_STREAM_COMPUTE") != 0;
}

std::mutex g_hooks_mutex;
PrimaryStreamHooks g_hooks{};

// Lock-free seqlock directory of recently resolved guest RT pass signatures so standalone Task 3
// resolves PrimaryPassSignature on worker threads even before Task 2's TargetViewDirectory is wired.
constexpr std::size_t kPassDirSlots = 64;

struct PassSignatureDirSlot {
    std::atomic<u64> seq{0}; // odd = writer active, even > 0 = valid
    u64 key_hash = 0;
    PrimaryPassSignature sig{};
};

std::array<PassSignatureDirSlot, kPassDirSlots> g_pass_dir{};

[[nodiscard]] u64 HashRegsTargetKey(const Gcn::Regs& regs, const float target_scale[2]) noexcept {
    const bool color_off = regs.color_control.mode == Gcn::ColorControl::OperationMode::Disable;
    u64 h = 0xcbf29ce484222325ull;
    const auto mix = [&](u64 v) noexcept {
        h ^= v;
        h *= 0x100000001b3ull;
    };
    u32 any_target = 0;
    if (!color_off) {
        for (u32 cb = 0; cb < Gcn::NUM_COLOR_BUFFERS; ++cb) {
            if (regs.color_target_mask.GetMask(cb) == 0 || !regs.color_buffers[cb]) {
                mix(0);
                continue;
            }
            any_target = 1;
            const auto& c = regs.color_buffers[cb];
            mix(c.Address());
            mix((u64(c.Pitch()) << 32) | u64(c.Height()));
            mix((u64(c.info.format) << 16) | (u64(c.info.number_type) << 8) |
                u64(c.view.slice_start));
            mix((u64(c.view.slice_max) << 16) | u64(c.attrib.num_samples_log2));
        }
    } else {
        mix(0xC010FF00ull);
    }
    const bool has_z = regs.depth_control.depth_enable && regs.depth_buffer.DepthValid();
    const bool has_s = regs.depth_control.stencil_enable && regs.depth_buffer.StencilValid();
    if (has_z || has_s) {
        any_target = 1;
        mix(has_z ? regs.depth_buffer.DepthAddress() : 0ull);
        mix(has_s ? regs.depth_buffer.StencilAddress() : 0ull);
        mix((u64(regs.depth_buffer.Pitch()) << 32) | u64(regs.depth_buffer.Height()));
        mix((u64(regs.depth_buffer.z_info.format) << 16) |
            (u64(regs.depth_buffer.stencil_info.format) << 8) |
            u64(regs.depth_buffer.z_info.num_samples));
        mix((u64(regs.depth_view.slice_start) << 16) | u64(regs.depth_view.slice_max));
        // Writable vs read-only depth/stencil layout affects PrimaryAttachmentDesc::layout.
        const bool dw = regs.depth_control.depth_enable && regs.depth_control.depth_write_enable &&
                        !regs.depth_render_control.depth_clear_enable;
        mix(dw ? 1ull : 0ull);
    } else {
        mix(0xDB0FF00ull);
    }
    if (any_target == 0) {
        return 0;
    }
    const u32 sx = target_scale != nullptr ? std::bit_cast<u32>(target_scale[0]) : 0x3F800000u;
    const u32 sy = target_scale != nullptr ? std::bit_cast<u32>(target_scale[1]) : 0x3F800000u;
    mix((u64(sx) << 32) | u64(sy));
    return h != 0 ? h : 1ull;
}

[[nodiscard]] bool AttachmentSlotActive(const PrimaryAttachmentDesc& att) noexcept {
    return bool(att.image_view) || att.format != vk::Format::eUndefined || att.width != 0 ||
           att.height != 0 || att.base_mip_level != 0;
}

[[nodiscard]] bool AttachmentsCompatible(const PrimaryAttachmentDesc& a,
                                         const PrimaryAttachmentDesc& b) noexcept {
    const bool a_active = AttachmentSlotActive(a);
    const bool b_active = AttachmentSlotActive(b);
    if (a_active != b_active) {
        return false;
    }
    if (!a_active) {
        return true;
    }
    if (!a.image_view || !b.image_view) {
        return false;
    }
    return a.image_view == b.image_view && a.format == b.format && a.layout == b.layout &&
           a.width == b.width && a.height == b.height && a.num_samples == b.num_samples &&
           a.base_mip_level == b.base_mip_level && a.layer_count == b.layer_count &&
           a.is_depth == b.is_depth && a.has_stencil == b.has_stencil;
}

struct BuiltRenderingInfo {
    std::array<vk::RenderingAttachmentInfo, 8> colors{};
    vk::RenderingAttachmentInfo depth{};
    vk::RenderingAttachmentInfo stencil{};
    vk::RenderingInfo info{};
    bool has_depth_att = false;
    bool has_stencil_att = false;

    void Build(const PrimaryPassSignature& sig, vk::RenderingFlags flags) noexcept {
        const u32 count = std::min<u32>(sig.color_count, u32(colors.size()));
        u32 layers = 1;
        u32 fallback_w = 0;
        u32 fallback_h = 0;
        for (u32 i = 0; i < count; ++i) {
            const PrimaryAttachmentDesc& c = sig.colors[i];
            if (c.image_view) {
                colors[i] = vk::RenderingAttachmentInfo{
                    .imageView = c.image_view,
                    .imageLayout = c.layout,
                    .loadOp = vk::AttachmentLoadOp::eLoad,
                    .storeOp = vk::AttachmentStoreOp::eStore,
                };
                if (c.layer_count > 0) {
                    layers = c.layer_count;
                }
                if (fallback_w == 0 && c.width > 0) {
                    fallback_w = c.width;
                    fallback_h = c.height;
                }
            } else {
                colors[i] = vk::RenderingAttachmentInfo{};
            }
        }
        has_depth_att = false;
        has_stencil_att = false;
        if (sig.has_depth && sig.depth.image_view) {
            const vk::ImageLayout d_layout =
                sig.depth.layout != vk::ImageLayout::eUndefined &&
                        sig.depth.layout != vk::ImageLayout::eColorAttachmentOptimal
                    ? sig.depth.layout
                    : vk::ImageLayout::eDepthStencilAttachmentOptimal;
            depth = vk::RenderingAttachmentInfo{
                .imageView = sig.depth.image_view,
                .imageLayout = d_layout,
                .loadOp = vk::AttachmentLoadOp::eLoad,
                .storeOp = vk::AttachmentStoreOp::eStore,
            };
            stencil = depth;
            has_depth_att = sig.depth.is_depth || !sig.depth.has_stencil;
            has_stencil_att = sig.depth.has_stencil;
            if (sig.depth.layer_count > 0 && count == 0) {
                layers = sig.depth.layer_count;
            }
            if (fallback_w == 0 && sig.depth.width > 0) {
                fallback_w = sig.depth.width;
                fallback_h = sig.depth.height;
            }
        }
        vk::Rect2D area = sig.render_area;
        if (area.extent.width == 0 && area.extent.height == 0 && fallback_w > 0 && fallback_h > 0) {
            area = vk::Rect2D{.offset = {0, 0}, .extent = {fallback_w, fallback_h}};
        }
        info = vk::RenderingInfo{
            .flags = flags,
            .renderArea = area,
            .layerCount = std::max<u32>(1u, layers),
            .colorAttachmentCount = count,
            .pColorAttachments = count > 0 ? colors.data() : nullptr,
            .pDepthAttachment = has_depth_att ? &depth : nullptr,
            .pStencilAttachment = has_stencil_att ? &stencil : nullptr,
        };
    }

    void EmitBegin(vk::CommandBuffer cb) noexcept {
        info.pColorAttachments = info.colorAttachmentCount > 0 ? colors.data() : nullptr;
        info.pDepthAttachment = has_depth_att ? &depth : nullptr;
        info.pStencilAttachment = has_stencil_att ? &stencil : nullptr;
        cb.beginRendering(info);
    }
};

struct PrimaryTelemetry {
    std::atomic<u64> submitted_streams{0};
    std::atomic<u64> merged_boundaries{0};
    std::atomic<u64> fixups_elided{0};
    std::atomic<u64> fixups_used{0};
    std::atomic<u64> compute_dispatches{0};
};

PrimaryTelemetry g_telemetry{};

} // namespace

void RefreshPrimaryStreamEnvForTest() noexcept {
    bb_env_invalidate_cache();
    g_cached_primary_streams.store(ReadPrimaryStreamsEnvUncached() ? 1u : 0u,
                                   std::memory_order_release);
    g_cached_primary_compute.store(ReadPrimaryComputeEnvUncached() ? 1u : 0u,
                                   std::memory_order_release);
    g_env_epoch.fetch_add(1u, std::memory_order_acq_rel);
}

bool PrimaryWorkerStreamsEnabled() noexcept {
    u8 v = g_cached_primary_streams.load(std::memory_order_acquire);
    if (v == 0xFFu) [[unlikely]] {
        v = ReadPrimaryStreamsEnvUncached() ? 1u : 0u;
        g_cached_primary_streams.store(v, std::memory_order_release);
    }
    return v != 0u;
}

bool PrimaryStreamComputeEnabled() noexcept {
    u8 v = g_cached_primary_compute.load(std::memory_order_acquire);
    if (v == 0xFFu) [[unlikely]] {
        v = ReadPrimaryComputeEnvUncached() ? 1u : 0u;
        g_cached_primary_compute.store(v, std::memory_order_release);
    }
    return v != 0u;
}

bool PrimaryPassSignature::CompatibleForSuspendResume(
    const PrimaryPassSignature& other) const noexcept {
    if (color_count != other.color_count || color_count > colors.size() ||
        has_depth != other.has_depth) {
        return false;
    }
    if (color_count == 0 && !has_depth) {
        return false;
    }
    if (render_area.offset.x != other.render_area.offset.x ||
        render_area.offset.y != other.render_area.offset.y ||
        render_area.extent.width != other.render_area.extent.width ||
        render_area.extent.height != other.render_area.extent.height) {
        return false;
    }
    bool any_active = false;
    for (u32 i = 0; i < color_count; ++i) {
        if (!AttachmentsCompatible(colors[i], other.colors[i])) {
            return false;
        }
        if (colors[i].image_view) {
            any_active = true;
        }
    }
    if (has_depth) {
        if (!depth.image_view || !other.depth.image_view ||
            !AttachmentsCompatible(depth, other.depth)) {
            return false;
        }
        any_active = true;
    }
    return any_active;
}

bool PrimaryPassSignature::RadvFastMergeEligible() const noexcept {
    if (color_count > colors.size() || (color_count == 0 && !has_depth)) {
        return false;
    }
    bool any_active = false;
    for (u32 i = 0; i < color_count; ++i) {
        const PrimaryAttachmentDesc& c = colors[i];
        if (!AttachmentSlotActive(c)) {
            continue;
        }
        if (!c.image_view || c.base_mip_level != 0) {
            return false;
        }
        any_active = true;
    }
    if (has_depth) {
        if (!depth.image_view || depth.base_mip_level != 0) {
            return false;
        }
        any_active = true;
    }
    return any_active;
}

PrimarySubmitPlan StitchPrimaryStreams(std::span<const WorkerCommandStream* const> streams,
                                       const PrimaryInitialPassState& initial_pass) {
    PrimarySubmitPlan plan{};
    if (streams.empty() && !initial_pass.active) {
        return plan;
    }
    plan.submit_order.reserve(streams.size() * 2u + 2u);

    std::vector<u8> hoisted_prologues(streams.size(), 0u);

    bool chain_open = initial_pass.active && bool(initial_pass.suspend_fixup_cb);
    PrimaryPassSignature active_sig = initial_pass.sig;
    vk::CommandBuffer pending_suspend_fixup =
        chain_open ? initial_pass.suspend_fixup_cb : vk::CommandBuffer{};

    const auto close_open_chain = [&]() {
        if (!chain_open) {
            return;
        }
        if (pending_suspend_fixup) {
            plan.submit_order.push_back(pending_suspend_fixup);
            ++plan.fixup_cbs_used;
        }
        chain_open = false;
        pending_suspend_fixup = vk::CommandBuffer{};
    };

    for (std::size_t i = 0; i < streams.size(); ++i) {
        const WorkerCommandStream* const cur = streams[i];
        if (cur == nullptr) {
            continue;
        }
        const bool cur_has_unhoisted_prologue =
            cur->has_prologue && !hoisted_prologues[i] && bool(cur->prologue_cb);

        // Stream carrying only a prologue CB (no graphics main_cb): close any open pass first.
        if (!cur->main_cb) {
            if (cur_has_unhoisted_prologue) {
                close_open_chain();
                plan.submit_order.push_back(cur->prologue_cb);
                hoisted_prologues[i] = 1u;
            }
            continue;
        }

        const bool cur_can_resume = cur->starts_resuming && bool(cur->resume_fixup_cb);
        const bool cur_can_suspend = cur->ends_suspending && bool(cur->suspend_fixup_cb);

        const bool can_merge = chain_open && cur_can_resume && !cur_has_unhoisted_prologue &&
                               active_sig.CompatibleForSuspendResume(cur->open_sig) &&
                               active_sig.RadvFastMergeEligible() &&
                               cur->open_sig.RadvFastMergeEligible();

        if (can_merge) {
            // Both prev->suspend_fixup_cb and cur->resume_fixup_cb are elided: Mesa RADV merges
            // prev->main_cb and cur->main_cb into one hardware render pass with zero CB/DB flush.
            ++plan.merged_boundaries;
            plan.fixup_cbs_elided += 2u;
            plan.submit_order.push_back(cur->main_cb);
        } else {
            // Close any previously suspended pass before prologue commands or a new pass begins.
            close_open_chain();

            if (cur_has_unhoisted_prologue) {
                plan.submit_order.push_back(cur->prologue_cb);
                hoisted_prologues[i] = 1u;
            }

            // Lookahead hoist (vkd3d-proton command.c:24188-24230): hoist subsequent explicitly
            // hazard-free `prologue_cb`s belonging to streams that will merge into this chain
            // ahead of `cur->resume_fixup_cb` so they do not split the hardware render pass.
            if (cur_can_suspend && cur->close_sig.RadvFastMergeEligible()) {
                PrimaryPassSignature lookahead_sig = cur->close_sig;
                for (std::size_t j = i + 1; j < streams.size(); ++j) {
                    const WorkerCommandStream* const next = streams[j];
                    if (next == nullptr) {
                        continue;
                    }
                    if (!next->main_cb || !next->starts_resuming || !next->resume_fixup_cb) {
                        break;
                    }
                    if (next->has_prologue && next->prologue_cb && !next->prologue_hoistable) {
                        break;
                    }
                    if (!lookahead_sig.CompatibleForSuspendResume(next->open_sig) ||
                        !lookahead_sig.RadvFastMergeEligible() ||
                        !next->open_sig.RadvFastMergeEligible()) {
                        break;
                    }
                    if (next->has_prologue && next->prologue_hoistable && next->prologue_cb &&
                        !hoisted_prologues[j]) {
                        plan.submit_order.push_back(next->prologue_cb);
                        hoisted_prologues[j] = 1u;
                    }
                    if (!next->ends_suspending || !next->suspend_fixup_cb ||
                        !next->close_sig.RadvFastMergeEligible()) {
                        break;
                    }
                    lookahead_sig = next->close_sig;
                }
            }

            if (cur_can_resume) {
                plan.submit_order.push_back(cur->resume_fixup_cb);
                ++plan.fixup_cbs_used;
            }
            plan.submit_order.push_back(cur->main_cb);
        }

        if (cur_can_suspend) {
            chain_open = true;
            active_sig = cur->close_sig;
            pending_suspend_fixup = cur->suspend_fixup_cb;
        } else {
            chain_open = false;
            pending_suspend_fixup = vk::CommandBuffer{};
        }
    }

    // Strict Vulkan 1.3 VUID guarantee: never leave a render pass suspended across vkQueueSubmit.
    close_open_chain();
    return plan;
}

bool ValidatePrimarySubmitPlanVuid(std::span<const WorkerCommandStream* const> streams,
                                   const PrimarySubmitPlan& plan,
                                   const PrimaryInitialPassState& initial_pass) noexcept {
    bool suspended = initial_pass.active && bool(initial_pass.suspend_fixup_cb);
    PrimaryPassSignature suspended_sig = initial_pass.sig;

    for (const vk::CommandBuffer cb : plan.submit_order) {
        if (!cb) {
            return false;
        }
        bool matched = false;
        if (initial_pass.active && cb == initial_pass.suspend_fixup_cb) {
            if (!suspended || !suspended_sig.CompatibleForSuspendResume(initial_pass.sig)) {
                return false;
            }
            suspended = false;
            matched = true;
        }
        for (std::size_t i = 0; !matched && i < streams.size(); ++i) {
            const WorkerCommandStream* const s = streams[i];
            if (s == nullptr) {
                continue;
            }
            if (s->has_prologue && cb == s->prologue_cb) {
                // Prologue commands (DMA / barriers / compute) must never run inside a suspended pass.
                if (suspended) {
                    return false;
                }
                matched = true;
            } else if (cb == s->resume_fixup_cb) {
                if (suspended) {
                    return false;
                }
                suspended = true;
                suspended_sig = s->open_sig;
                matched = true;
            } else if (cb == s->main_cb) {
                if (s->starts_resuming) {
                    if (!suspended || !suspended_sig.CompatibleForSuspendResume(s->open_sig)) {
                        return false;
                    }
                } else if (suspended) {
                    return false;
                }
                suspended = s->ends_suspending;
                if (suspended) {
                    suspended_sig = s->close_sig;
                }
                matched = true;
            } else if (cb == s->suspend_fixup_cb) {
                if (!suspended || !suspended_sig.CompatibleForSuspendResume(s->close_sig)) {
                    return false;
                }
                suspended = false;
                matched = true;
            }
        }
        if (!matched) {
            return false;
        }
    }
    return !suspended;
}

bool RecordResumeFixup(vk::CommandBuffer cb, const PrimaryPassSignature& sig,
                       bool begin_and_end_cb) noexcept {
    if (!cb) {
        return false;
    }
    if (begin_and_end_cb) {
        const vk::CommandBufferBeginInfo begin_info{
            .flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit,
        };
        if (cb.begin(begin_info) != vk::Result::eSuccess) {
            return false;
        }
    }
    BuiltRenderingInfo rendering{};
    rendering.Build(sig, vk::RenderingFlagBits::eSuspending);
    rendering.EmitBegin(cb);
    cb.endRendering();
    if (begin_and_end_cb) {
        return cb.end() == vk::Result::eSuccess;
    }
    return true;
}

bool RecordSuspendFixup(vk::CommandBuffer cb, const PrimaryPassSignature& sig,
                        bool begin_and_end_cb) noexcept {
    if (!cb) {
        return false;
    }
    if (begin_and_end_cb) {
        const vk::CommandBufferBeginInfo begin_info{
            .flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit,
        };
        if (cb.begin(begin_info) != vk::Result::eSuccess) {
            return false;
        }
    }
    BuiltRenderingInfo rendering{};
    rendering.Build(sig, vk::RenderingFlagBits::eResuming);
    rendering.EmitBegin(cb);
    cb.endRendering();
    if (begin_and_end_cb) {
        return cb.end() == vk::Result::eSuccess;
    }
    return true;
}

bool BeginPrimaryStreamRendering(WorkerCommandStream& stream,
                                 const PrimaryPassSignature& sig) noexcept {
    if (!stream.main_cb) {
        return false;
    }
    const PrimaryStreamHooks hooks = GetPrimaryStreamHooks();
    if (hooks.emit_prologue_ops != nullptr && stream.prologue_cb && !stream.prologue_recording) {
        const vk::CommandBufferBeginInfo pbegin{
            .flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit,
        };
        if (stream.prologue_cb.begin(pbegin) == vk::Result::eSuccess) {
            bool hoistable = false;
            if (hooks.emit_prologue_ops(stream, stream.prologue_cb, hoistable, hooks.user_data)) {
                stream.has_prologue = true;
                stream.prologue_hoistable = hoistable;
                stream.prologue_recording = true;
            } else {
                (void)stream.prologue_cb.end();
            }
        }
    }

    const vk::CommandBufferBeginInfo begin_info{
        .flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit,
    };
    if (stream.main_cb.begin(begin_info) != vk::Result::eSuccess) {
        return false;
    }
    stream.open_sig = sig;
    stream.close_sig = sig;

    // RADV cb_mip guard (radv_cmd_buffer.c:11363): if any active attachment targets base_mip_level > 0
    // or lacks a valid image_view, do NOT mark RESUMING / SUSPENDING; record a self-contained pass.
    const bool merge_eligible = sig.RadvFastMergeEligible() && bool(stream.resume_fixup_cb) &&
                                bool(stream.suspend_fixup_cb);
    stream.starts_resuming = merge_eligible;
    stream.ends_suspending = merge_eligible;

    const vk::RenderingFlags pass_flags =
        merge_eligible
            ? (vk::RenderingFlagBits::eResuming | vk::RenderingFlagBits::eSuspending)
            : vk::RenderingFlags{};
    BuiltRenderingInfo rendering{};
    rendering.Build(sig, pass_flags);
    rendering.EmitBegin(stream.main_cb);
    stream.main_rendering_active = true;
    return true;
}

bool SealPrimaryStreamPassAndFixups(WorkerCommandStream& stream) noexcept {
    if (!stream.main_cb) {
        return false;
    }
    if (stream.main_rendering_active) {
        stream.main_cb.endRendering();
        stream.main_rendering_active = false;
    }
    if (stream.prologue_recording && stream.prologue_cb) {
        stream.prologue_recording = false;
        if (stream.prologue_cb.end() != vk::Result::eSuccess) {
            return false;
        }
    }
    if (stream.starts_resuming) {
        if (!RecordResumeFixup(stream.resume_fixup_cb, stream.open_sig, true)) {
            return false;
        }
    }
    if (stream.ends_suspending) {
        if (!RecordSuspendFixup(stream.suspend_fixup_cb, stream.close_sig, true)) {
            return false;
        }
    }
    return true;
}

void SetPrimaryStreamHooks(const PrimaryStreamHooks& hooks) noexcept {
    std::scoped_lock lk{g_hooks_mutex};
    g_hooks = hooks;
}

PrimaryStreamHooks GetPrimaryStreamHooks() noexcept {
    std::scoped_lock lk{g_hooks_mutex};
    return g_hooks;
}

void PublishLivePrimaryPassSignature(const Gcn::Regs& regs, const float target_scale[2],
                                     const PrimaryPassSignature& sig) noexcept {
    const u64 key = HashRegsTargetKey(regs, target_scale);
    if (key == 0) {
        return;
    }
    PassSignatureDirSlot& slot = g_pass_dir[std::size_t(key ^ (key >> 32)) & (kPassDirSlots - 1u)];
    const u64 s0 = slot.seq.load(std::memory_order_relaxed);
    slot.seq.store((s0 & ~1ull) + 1ull, std::memory_order_release);
    slot.key_hash = key;
    slot.sig = sig;
    slot.seq.store((s0 & ~1ull) + 2ull, std::memory_order_release);
}

bool ResolvePrimaryPassSignature(const Gcn::Regs& regs, const float target_scale[2],
                                 PrimaryPassSignature& out_sig) noexcept {
    const PrimaryStreamHooks hooks = GetPrimaryStreamHooks();
    if (hooks.resolve_pass_signature != nullptr) {
        return hooks.resolve_pass_signature(regs, target_scale, out_sig, hooks.user_data);
    }
    if (hooks.lookup_color_attachment != nullptr || hooks.lookup_depth_attachment != nullptr) {
        PrimaryPassSignature built{};
        const bool color_off = regs.color_control.mode == Gcn::ColorControl::OperationMode::Disable;
        u32 max_color = 0;
        u32 min_w = ~0u;
        u32 min_h = ~0u;
        if (!color_off) {
            for (u32 cb = 0; cb < Gcn::NUM_COLOR_BUFFERS; ++cb) {
                if (regs.color_target_mask.GetMask(cb) == 0 || !regs.color_buffers[cb]) {
                    continue;
                }
                if (hooks.lookup_color_attachment == nullptr ||
                    !hooks.lookup_color_attachment(regs.color_buffers[cb], target_scale,
                                                   built.colors[cb], hooks.user_data)) {
                    return false;
                }
                max_color = cb + 1u;
                if (built.colors[cb].width > 0 && built.colors[cb].height > 0) {
                    min_w = std::min(min_w, built.colors[cb].width);
                    min_h = std::min(min_h, built.colors[cb].height);
                }
            }
        }
        built.color_count = max_color;
        const bool want_z = regs.depth_control.depth_enable && regs.depth_buffer.DepthValid();
        const bool want_s = regs.depth_control.stencil_enable && regs.depth_buffer.StencilValid();
        if (want_z || want_s) {
            if (hooks.lookup_depth_attachment == nullptr ||
                !hooks.lookup_depth_attachment(regs.depth_buffer, regs.depth_view,
                                               regs.depth_control, target_scale, built.depth,
                                               hooks.user_data)) {
                return false;
            }
            built.has_depth = true;
            if (built.depth.width > 0 && built.depth.height > 0) {
                min_w = std::min(min_w, built.depth.width);
                min_h = std::min(min_h, built.depth.height);
            }
        }
        if ((built.color_count == 0 && !built.has_depth) || min_w == ~0u || min_h == ~0u) {
            return false;
        }
        built.render_area = vk::Rect2D{.offset = {0, 0}, .extent = {min_w, min_h}};
        out_sig = built;
        return true;
    }

    const u64 key = HashRegsTargetKey(regs, target_scale);
    if (key == 0) {
        return false;
    }
    const PassSignatureDirSlot& slot =
        g_pass_dir[std::size_t(key ^ (key >> 32)) & (kPassDirSlots - 1u)];
    for (u32 spin = 0; spin < 4u; ++spin) {
        const u64 s1 = slot.seq.load(std::memory_order_acquire);
        if (s1 == 0 || (s1 & 1ull) != 0ull) {
            return false;
        }
        const u64 slot_key = slot.key_hash;
        const PrimaryPassSignature snap = slot.sig;
        const u64 s2 = slot.seq.load(std::memory_order_acquire);
        if (s1 == s2) {
            if (slot_key != key) {
                return false;
            }
            out_sig = snap;
            return true;
        }
    }
    return false;
}

void ClearPrimaryPassSignatureDirectory() noexcept {
    for (PassSignatureDirSlot& slot : g_pass_dir) {
        slot.seq.store(0, std::memory_order_release);
        slot.key_hash = 0;
        slot.sig = PrimaryPassSignature{};
    }
}

bool HasComputeHazardWithPass(
    const DirectCompute::ComputeDispatchCache::Entry& entry,
    const PrimaryPassSignature& pass_sig,
    std::span<const std::pair<u64, u64>> pass_rt_guest_ranges) noexcept {
    for (u32 i = 0; i < entry.image_info_count; ++i) {
        const vk::ImageView view{std::bit_cast<VkImageView>(entry.image_infos[i].vk_image_view)};
        if (!view) {
            continue;
        }
        for (u32 c = 0; c < pass_sig.color_count && c < pass_sig.colors.size(); ++c) {
            if (pass_sig.colors[c].image_view == view) {
                return true;
            }
        }
        if (pass_sig.has_depth && pass_sig.depth.image_view == view) {
            return true;
        }
    }
    if (!pass_rt_guest_ranges.empty()) {
        for (u32 i = 0; i < entry.bound_buffer_count; ++i) {
            const auto& b = entry.bound_buffers[i];
            if (b.guest_addr == 0 || b.size == 0) {
                continue;
            }
            const u64 b_end = b.guest_addr + b.size;
            for (const auto& [rt_addr, rt_bytes] : pass_rt_guest_ranges) {
                if (rt_addr == 0 || rt_bytes == 0) {
                    continue;
                }
                if (b.guest_addr < rt_addr + rt_bytes && rt_addr < b_end) {
                    return true;
                }
            }
        }
    }
    return false;
}

namespace {

void EmitCachedComputeCommands(vk::CommandBuffer cb, const PrimaryComputeContext& comp_ctx,
                               const DirectCompute::ComputeDispatchCache::Entry& entry,
                               u32 dim_x, u32 dim_y, u32 dim_z) noexcept {
    if (entry.push_size > 0 && entry.push_size <= entry.push_bytes.size()) {
        cb.pushConstants(comp_ctx.layout, vk::ShaderStageFlagBits::eCompute, 0u, entry.push_size,
                         entry.push_bytes.data());
    }
    if (entry.write_count > 0 && comp_ctx.uses_push_descriptors) {
        std::array<vk::DescriptorImageInfo, DirectCompute::ComputeDispatchCache::kMaxCachedWrites>
            imgs{};
        for (u32 i = 0; i < entry.image_info_count; ++i) {
            const auto& ii = entry.image_infos[i];
            imgs[i] = vk::DescriptorImageInfo{
                .sampler = vk::Sampler{std::bit_cast<VkSampler>(ii.vk_sampler)},
                .imageView = vk::ImageView{std::bit_cast<VkImageView>(ii.vk_image_view)},
                .imageLayout = static_cast<vk::ImageLayout>(ii.vk_image_layout),
            };
        }
        std::array<vk::DescriptorBufferInfo, DirectCompute::ComputeDispatchCache::kMaxCachedWrites>
            bufs{};
        for (u32 i = 0; i < entry.buffer_info_count; ++i) {
            const auto& bi = entry.buffer_infos[i];
            bufs[i] = vk::DescriptorBufferInfo{
                .buffer = vk::Buffer{std::bit_cast<VkBuffer>(bi.vk_buffer)},
                .offset = bi.offset,
                .range = bi.range,
            };
        }
        std::array<vk::WriteDescriptorSet, DirectCompute::ComputeDispatchCache::kMaxCachedWrites>
            writes{};
        for (u32 i = 0; i < entry.write_count; ++i) {
            const auto& cw = entry.writes[i];
            writes[i] = vk::WriteDescriptorSet{
                .dstBinding = cw.dst_binding,
                .dstArrayElement = cw.dst_array_element,
                .descriptorCount = cw.descriptor_count,
                .descriptorType = static_cast<vk::DescriptorType>(cw.vk_descriptor_type),
                .pImageInfo = cw.is_image != 0 ? (imgs.data() + cw.info_index) : nullptr,
                .pBufferInfo = cw.is_image == 0 ? (bufs.data() + cw.info_index) : nullptr,
            };
        }
        cb.pushDescriptorSetKHR(
            vk::PipelineBindPoint::eCompute, comp_ctx.layout, 0u,
            std::span<const vk::WriteDescriptorSet>{writes.data(), entry.write_count});
    }
    cb.bindPipeline(vk::PipelineBindPoint::eCompute, comp_ctx.pipeline);
    cb.dispatch(dim_x, dim_y, dim_z);

    const vk::MemoryBarrier2 post_barrier{
        .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
        .srcAccessMask = vk::AccessFlagBits2::eShaderWrite,
        .dstStageMask = vk::PipelineStageFlagBits2::eAllGraphics |
                        vk::PipelineStageFlagBits2::eComputeShader |
                        vk::PipelineStageFlagBits2::eDrawIndirect,
        .dstAccessMask = vk::AccessFlagBits2::eShaderRead |
                         vk::AccessFlagBits2::eVertexAttributeRead |
                         vk::AccessFlagBits2::eIndexRead |
                         vk::AccessFlagBits2::eIndirectCommandRead |
                         vk::AccessFlagBits2::eShaderWrite,
    };
    cb.pipelineBarrier2({.memoryBarrierCount = 1u, .pMemoryBarriers = &post_barrier});
}

} // namespace

bool TryRecordStreamComputeDispatch(
    WorkerCommandStream& stream, const PrimaryComputeContext& comp_ctx,
    const std::array<u32, 16>& cs_user_data, u32 dim_x, u32 dim_y, u32 dim_z,
    std::span<const std::pair<u64, u64>> pass_rt_guest_ranges) noexcept {
    if (!PrimaryStreamComputeEnabled()) {
        return false;
    }
    if (comp_ctx.cache == nullptr || comp_ctx.pipeline_key == nullptr || !comp_ctx.pipeline ||
        !comp_ctx.layout || dim_x == 0 || dim_y == 0 || dim_z == 0) {
        return false;
    }
    const DirectCompute::ComputeDispatchCache::Entry* const hit = comp_ctx.cache->Lookup(
        comp_ctx.pipeline_key, cs_user_data, comp_ctx.buffer_binding_gen,
        comp_ctx.texture_registry_gen, comp_ctx.texture_sampler_epoch);
    if (hit == nullptr || !hit->valid || hit->has_flat_ssbo ||
        hit->write_count > DirectCompute::ComputeDispatchCache::kMaxCachedWrites ||
        (hit->write_count > 0 &&
         (!comp_ctx.uses_push_descriptors || hit->write_count >= comp_ctx.max_push_descriptors))) {
        return false;
    }
    for (u32 i = 0; i < hit->srt_root_count; ++i) {
        const auto& r = hit->srt_roots[i];
        if (!BbMem::ChunkEpoch::StampHolds(r.epoch_stamp, r.address, r.bytes)) {
            return false;
        }
    }
    for (u32 i = 0; i < hit->bound_buffer_count; ++i) {
        const auto& b = hit->bound_buffers[i];
        if (!b.is_paged && b.buffer_ptr != nullptr && !b.is_written && b.guest_addr != 0 &&
            b.size != 0 && !BbMem::ChunkEpoch::StampHolds(b.epoch_stamp, b.guest_addr, b.size)) {
            return false;
        }
    }

    // Apply per-dispatch inline scalar UD updates on a thread-local stack copy so concurrent
    // worker threads never mutate shared cache-entry bytes.
    DirectCompute::ComputeDispatchCache::Entry local_entry = *hit;
    DirectCompute::ComputeDispatchCache::ApplyScalarPushUpdates(local_entry, cs_user_data, 0xFFFFu);

    const bool pass_open_with_draws = stream.main_rendering_active && stream.draw_count > 0;
    const bool has_pass_hazard =
        pass_open_with_draws &&
        HasComputeHazardWithPass(local_entry, stream.close_sig, pass_rt_guest_ranges);

    if (!has_pass_hazard) {
        if (!stream.prologue_cb) {
            return false;
        }
        if (!stream.prologue_recording) {
            const vk::CommandBufferBeginInfo begin_info{
                .flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit,
            };
            if (stream.prologue_cb.begin(begin_info) != vk::Result::eSuccess) {
                return false;
            }
            stream.prologue_recording = true;
        }
        EmitCachedComputeCommands(stream.prologue_cb, comp_ctx, local_entry, dim_x, dim_y, dim_z);
        stream.has_prologue = true;
        ++stream.compute_count;
        return true;
    }

    // RAW/WAW hazard with the open render pass on `main_cb`: close the current rendering instance
    // cleanly, emit a graphics->compute barrier, record the cached compute dispatch, and reopen
    // `main_cb`'s rendering instance if `main_cb` was keeping the pass open.
    if (!stream.main_cb) {
        return false;
    }
    // Note: if `main_cb` was originally opened with `eSuspending`, Vulkan 1.3 requires a matching
    // `eResuming` before ending the pass on the queue. Because `main_cb` itself reopens the same
    // pass right after the barrier, first close the suspended sub-instance via an inline resuming
    // fixup on `main_cb` if `ends_suspending` was set on the initial beginRendering, then emit the
    // barrier + compute dispatch, and reopen `main_cb` with `eSuspending` (not `eResuming`) so the
    // downstream stream boundary remains 100% VUID-compliant!
    stream.main_cb.endRendering();
    stream.main_rendering_active = false;
    if (stream.ends_suspending) {
        BuiltRenderingInfo close_subpass{};
        close_subpass.Build(stream.close_sig, vk::RenderingFlagBits::eResuming);
        close_subpass.EmitBegin(stream.main_cb);
        stream.main_cb.endRendering();
    }

    const vk::MemoryBarrier2 pre_compute_barrier{
        .srcStageMask = vk::PipelineStageFlagBits2::eColorAttachmentOutput |
                        vk::PipelineStageFlagBits2::eEarlyFragmentTests |
                        vk::PipelineStageFlagBits2::eLateFragmentTests,
        .srcAccessMask = vk::AccessFlagBits2::eColorAttachmentWrite |
                         vk::AccessFlagBits2::eDepthStencilAttachmentWrite,
        .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
        .dstAccessMask = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite,
    };
    stream.main_cb.pipelineBarrier2(
        {.memoryBarrierCount = 1u, .pMemoryBarriers = &pre_compute_barrier});

    EmitCachedComputeCommands(stream.main_cb, comp_ctx, local_entry, dim_x, dim_y, dim_z);

    const bool can_suspend_tail =
        stream.close_sig.RadvFastMergeEligible() && bool(stream.suspend_fixup_cb);
    stream.ends_suspending = can_suspend_tail;
    const vk::RenderingFlags reopen_flags =
        can_suspend_tail ? vk::RenderingFlags{vk::RenderingFlagBits::eSuspending}
                         : vk::RenderingFlags{};
    BuiltRenderingInfo reopen{};
    reopen.Build(stream.close_sig, reopen_flags);
    reopen.EmitBegin(stream.main_cb);
    stream.main_rendering_active = true;
    ++stream.compute_count;
    return true;
}

// ---------------------------------------------------------------------------
// WorkerPrimaryPool
// ---------------------------------------------------------------------------

WorkerPrimaryPool::WorkerPrimaryPool(vk::Device device, u32 queue_family_index) noexcept
    : device_{device},
      queue_family_index_{queue_family_index},
      synthetic_handles_{!bool(device)} {}

WorkerPrimaryPool::~WorkerPrimaryPool() {
    Shutdown();
}

void WorkerPrimaryPool::ResetSlotForAcquire(Slot& slot) noexcept {
    if (slot.needs_pool_reset) {
        if (!synthetic_handles_ && device_ && slot.stream.pool) {
            (void)device_.resetCommandPool(slot.stream.pool, {});
        }
        pool_reset_count_.fetch_add(1u, std::memory_order_relaxed);
        slot.needs_pool_reset = false;
    }
    WorkerCommandStream& s = slot.stream;
    s.has_prologue = false;
    s.starts_resuming = false;
    s.ends_suspending = false;
    s.open_sig = PrimaryPassSignature{};
    s.close_sig = PrimaryPassSignature{};
    s.draw_count = 0;
    s.compute_count = 0;
    s.submit_stamp = 0;
    s.retire_tick = 0;
    s.prologue_hoistable = false;
    s.prologue_recording = false;
    s.main_rendering_active = false;
    slot.pending_retire_tick = 0;
}

void WorkerPrimaryPool::DrainRetired(const IsTickFreeFn& is_tick_free) noexcept {
    {
        std::scoped_lock lk{return_mutex_};
        if (!returned_.empty()) {
            in_flight_.insert(in_flight_.end(), returned_.begin(), returned_.end());
            returned_.clear();
        }
    }
    std::size_t write_idx = 0;
    for (std::size_t i = 0; i < in_flight_.size(); ++i) {
        const ReturnedEntry entry = in_flight_[i];
        const bool free_now =
            entry.retire_tick == 0 || !is_tick_free || is_tick_free(entry.retire_tick);
        if (free_now) {
            entry.slot->pending_retire_tick = 0;
            entry.slot->stream.retire_tick = 0;
            entry.slot->needs_pool_reset = true;
            free_slots_.push_back(entry.slot);
        } else {
            in_flight_[write_idx++] = entry;
        }
    }
    in_flight_.resize(write_idx);
}

WorkerCommandStream* WorkerPrimaryPool::AcquireStream(const IsTickFreeFn& is_tick_free) noexcept {
    if (!free_slots_.empty()) {
        Slot* const slot = free_slots_.back();
        free_slots_.pop_back();
        ResetSlotForAcquire(*slot);
        return &slot->stream;
    }

    DrainRetired(is_tick_free);
    if (!free_slots_.empty()) {
        Slot* const slot = free_slots_.back();
        free_slots_.pop_back();
        ResetSlotForAcquire(*slot);
        return &slot->stream;
    }

    auto slot = std::make_unique<Slot>();
    if (synthetic_handles_) {
        const auto next_cb = [&]() noexcept -> vk::CommandBuffer {
            const std::uintptr_t raw =
                0x573500000000ull + ((next_synthetic_id_++) * 0x100ull);
            return vk::CommandBuffer{reinterpret_cast<VkCommandBuffer>(raw)};
        };
        const std::uintptr_t raw_pool = 0x573580000000ull + ((next_synthetic_id_++) * 0x100ull);
        slot->stream.pool = vk::CommandPool{std::bit_cast<VkCommandPool>(raw_pool)};
        slot->stream.prologue_cb = next_cb();
        slot->stream.resume_fixup_cb = next_cb();
        slot->stream.main_cb = next_cb();
        slot->stream.suspend_fixup_cb = next_cb();
    } else {
        const vk::CommandPoolCreateInfo pool_ci{
            .flags = vk::CommandPoolCreateFlagBits::eTransient,
            .queueFamilyIndex = queue_family_index_,
        };
        auto created_pool = device_.createCommandPoolUnique(pool_ci);
        if (created_pool.result != vk::Result::eSuccess || !created_pool.value) {
            return nullptr;
        }
        const vk::CommandBufferAllocateInfo alloc_ci{
            .commandPool = *created_pool.value,
            .level = vk::CommandBufferLevel::ePrimary,
            .commandBufferCount = 4u,
        };
        auto cbs = device_.allocateCommandBuffers(alloc_ci);
        if (cbs.result != vk::Result::eSuccess || cbs.value.size() != 4u) {
            return nullptr;
        }
        slot->owned_pool = std::move(created_pool.value);
        slot->stream.pool = *slot->owned_pool;
        slot->stream.prologue_cb = cbs.value[0];
        slot->stream.resume_fixup_cb = cbs.value[1];
        slot->stream.main_cb = cbs.value[2];
        slot->stream.suspend_fixup_cb = cbs.value[3];
    }

    Slot* const raw_slot = slot.get();
    {
        std::scoped_lock lk{slots_mutex_};
        slots_.push_back(std::move(slot));
    }
    ResetSlotForAcquire(*raw_slot);
    return &raw_slot->stream;
}

void WorkerPrimaryPool::RecycleStream(WorkerCommandStream* stream, u64 retire_tick) noexcept {
    if (stream == nullptr) {
        return;
    }
    Slot* found = nullptr;
    {
        std::scoped_lock lk{slots_mutex_};
        for (const auto& s : slots_) {
            if (&s->stream == stream) {
                found = s.get();
                break;
            }
        }
    }
    if (found == nullptr) {
        return;
    }
    found->stream.retire_tick = retire_tick;
    found->pending_retire_tick = retire_tick;
    std::scoped_lock lk{return_mutex_};
    returned_.push_back(ReturnedEntry{.slot = found, .retire_tick = retire_tick});
}

bool WorkerPrimaryPool::TryRecycleByMainCb(vk::CommandBuffer main_cb, u64 retire_tick) noexcept {
    if (!main_cb) {
        return false;
    }
    Slot* found = nullptr;
    {
        std::scoped_lock lk{slots_mutex_};
        for (const auto& s : slots_) {
            if (s->stream.main_cb == main_cb) {
                found = s.get();
                break;
            }
        }
    }
    if (found == nullptr) {
        return false;
    }
    found->stream.retire_tick = retire_tick;
    found->pending_retire_tick = retire_tick;
    std::scoped_lock lk{return_mutex_};
    returned_.push_back(ReturnedEntry{.slot = found, .retire_tick = retire_tick});
    return true;
}

WorkerCommandStream* WorkerPrimaryPool::FindStreamByMainCb(vk::CommandBuffer main_cb) const noexcept {
    if (!main_cb) {
        return nullptr;
    }
    std::scoped_lock lk{slots_mutex_};
    for (const auto& s : slots_) {
        if (s->stream.main_cb == main_cb) {
            return &s->stream;
        }
    }
    return nullptr;
}

void WorkerPrimaryPool::Shutdown() noexcept {
    {
        std::scoped_lock lk{return_mutex_};
        returned_.clear();
    }
    free_slots_.clear();
    in_flight_.clear();
    std::scoped_lock lk{slots_mutex_};
    slots_.clear();
}

std::size_t WorkerPrimaryPool::TotalAllocatedStreams() const noexcept {
    std::scoped_lock lk{slots_mutex_};
    return slots_.size();
}

void NotePrimaryStreamsSubmitted(u32 streams, u32 merged_boundaries, u32 fixups_elided,
                                 u32 fixups_used, u32 compute_dispatches) noexcept {
    g_telemetry.submitted_streams.fetch_add(streams, std::memory_order_relaxed);
    g_telemetry.merged_boundaries.fetch_add(merged_boundaries, std::memory_order_relaxed);
    g_telemetry.fixups_elided.fetch_add(fixups_elided, std::memory_order_relaxed);
    g_telemetry.fixups_used.fetch_add(fixups_used, std::memory_order_relaxed);
    g_telemetry.compute_dispatches.fetch_add(compute_dispatches, std::memory_order_relaxed);
}

PrimaryStreamStatsSnapshot TakePrimaryStreamStatsSnapshot(bool reset) noexcept {
    if (reset) {
        return PrimaryStreamStatsSnapshot{
            .submitted_streams = g_telemetry.submitted_streams.exchange(0, std::memory_order_relaxed),
            .merged_boundaries = g_telemetry.merged_boundaries.exchange(0, std::memory_order_relaxed),
            .fixups_elided = g_telemetry.fixups_elided.exchange(0, std::memory_order_relaxed),
            .fixups_used = g_telemetry.fixups_used.exchange(0, std::memory_order_relaxed),
            .compute_dispatches =
                g_telemetry.compute_dispatches.exchange(0, std::memory_order_relaxed),
        };
    }
    return PrimaryStreamStatsSnapshot{
        .submitted_streams = g_telemetry.submitted_streams.load(std::memory_order_relaxed),
        .merged_boundaries = g_telemetry.merged_boundaries.load(std::memory_order_relaxed),
        .fixups_elided = g_telemetry.fixups_elided.load(std::memory_order_relaxed),
        .fixups_used = g_telemetry.fixups_used.load(std::memory_order_relaxed),
        .compute_dispatches = g_telemetry.compute_dispatches.load(std::memory_order_relaxed),
    };
}

void PrintPrimaryStreamReportIfAny() noexcept {
    if (!PrimaryWorkerStreamsEnabled() || bb_env_on("BB_GAME_VK_DIRECT_REPORT") == 0) {
        return;
    }
    const PrimaryStreamStatsSnapshot snap = TakePrimaryStreamStatsSnapshot(true);
    if (snap.submitted_streams == 0 && snap.merged_boundaries == 0 && snap.fixups_elided == 0) {
        return;
    }
    std::printf("Primary streams: %llu submitted, %llu merged boundaries, %llu fixups elided\n",
                static_cast<unsigned long long>(snap.submitted_streams),
                static_cast<unsigned long long>(snap.merged_boundaries),
                static_cast<unsigned long long>(snap.fixups_elided));
}

} // namespace Vulkan::GameVkDirect
