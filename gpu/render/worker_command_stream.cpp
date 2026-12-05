// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Wave 5 Task 3 + Wave 6 Task 1: Zero-overhead parallel primary WorkerCommandStream implementation,
// lazy PrimaryFixupPool, batched epoch VkCommandPool pages, lock-free O(1) stream retirement, and
// TargetViewDirectory / WorkerInlineOps integration for the bine-ps4 translation layer.

#include "render/worker_command_stream.h"
#include "render/game_vk_recorder_internal.h"

#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstring>
#include <type_traits>

#include "memory/chunk_epoch.h"
#include "shim/bb_env.h"

namespace Vulkan::GameVkDirect {

struct PrimaryFixupPoolPage {
    vk::UniqueCommandPool owned_pool{};
    vk::CommandPool pool{};
    std::array<vk::CommandBuffer, PrimaryFixupPool::kFixupsPerPage> cbs{};
    u32 cursor = 0;
    bool dirty = false;
    std::atomic<u32> pending_submissions{0};
    std::atomic<u64> max_retire_tick{0};
};

static_assert(sizeof(PrimaryFixupBatchToken) <= 48 &&
                  std::is_nothrow_move_constructible_v<PrimaryFixupBatchToken>,
              "PrimaryFixupBatchToken must fit in Scheduler::DeferToSubmission 48B SBO");

namespace {

std::atomic<u32> g_env_epoch{1};
std::atomic<u8> g_cached_primary_streams{0xFFu};
std::atomic<u8> g_cached_primary_compute{0xFFu};
std::atomic<u8> g_cached_primary_pool_batched{0xFFu};
std::atomic<u64> g_cached_vk_readonly_store_none{0};
std::atomic<u64> g_cached_vk_narrow_barriers{0};
std::atomic<u64> g_cached_vk_preserve_dcc{0};
std::atomic<u64> g_cached_present_dump_triggers{0};

bool ReadPrimaryStreamsEnvUncached() noexcept {
    return bb_env_on("BB_PRIMARY_WORKER_STREAMS") != 0;
}

bool ReadPrimaryComputeEnvUncached() noexcept {
    return bb_env_on("BB_PRIMARY_STREAM_COMPUTE") != 0;
}

bool ReadPrimaryPoolBatchedEnvUncached() noexcept {
#if defined(BINE_PRIMARY_STREAM_STANDALONE_TEST)
    return bb_env_on("BB_PRIMARY_POOL_BATCHED") != 0;
#else
    return !bb_env_off("BB_PRIMARY_POOL_BATCHED");
#endif
}

bool ReadVkReadonlyStoreNoneEnvUncached() noexcept {
    return bb_env_on("BB_VK_READONLY_STORE_NONE") != 0;
}

bool ReadVkNarrowBarriersEnvUncached() noexcept {
    return bb_env_on("BB_VK_NARROW_BARRIERS") != 0;
}

bool ReadVkPreserveDccEnvUncached() noexcept {
    return bb_env_on("BB_VK_PRESERVE_DCC") != 0;
}

bool ReadPresentDumpTriggersUncached() noexcept {
    return bb_env("BB_FINAL_DUMP_TRIGGER") != nullptr ||
           bb_env("BB_SEQUENCE_DUMP_TRIGGER") != nullptr;
}

template <typename ReadFn>
[[nodiscard]] bool ReadEpochCachedBool(std::atomic<u64>& slot, ReadFn&& read_fn) noexcept {
    const u64 want_tag = (static_cast<u64>(bb_env_cache_epoch()) + 1ull) << 8;
    const u64 cur = slot.load(std::memory_order_acquire);
    if ((cur & ~0xFFull) == want_tag) [[likely]] {
        return (cur & 1ull) != 0ull;
    }
    const bool val = read_fn();
    slot.store(want_tag | (val ? 1ull : 0ull), std::memory_order_release);
    return val;
}

struct SpinBitGuard {
    std::atomic<u8>& flag;
    explicit SpinBitGuard(std::atomic<u8>& f) noexcept : flag{f} {
        while (flag.exchange(1u, std::memory_order_acquire) != 0u) {
            while (flag.load(std::memory_order_relaxed) != 0u) {
#if defined(__x86_64__) || defined(_M_X64)
                __builtin_ia32_pause();
#endif
            }
        }
    }
    ~SpinBitGuard() noexcept {
        flag.store(0u, std::memory_order_release);
    }
    SpinBitGuard(const SpinBitGuard&) = delete;
    SpinBitGuard& operator=(const SpinBitGuard&) = delete;
};

[[nodiscard]] std::size_t HashImageUidSet(u64 image_uid) noexcept {
    u64 h = image_uid * 0x9E3779B97F4A7C15ull;
    h ^= h >> 32;
    return static_cast<std::size_t>(h) & (AttachmentContentsTracker::kNumSets - 1u);
}

[[nodiscard]] std::size_t HashImageViewSet(VkImageView view) noexcept {
    u64 h = reinterpret_cast<std::uintptr_t>(view) * 0xBF58476D1CE4E5B9ull;
    h ^= h >> 32;
    return static_cast<std::size_t>(h) & (AttachmentContentsTracker::kNumSets - 1u);
}

// Lock-free seqlock for PrimaryStreamHooks (0 mutexes on GXWorker hot path).
std::atomic<u64> g_hooks_seq{0}; // even = stable, odd = writer active
PrimaryStreamHooks g_hooks{};

// Self-contained GCN -> Vulkan target format tables matching GcnToVk::TrySurfaceFormat /
// GcnToVk::TryDepthFormat so worker lookups never depend on TextureCache locks.
struct GcnSurfaceFmtPair {
    Gcn::DataFormat data;
    Gcn::NumberFormat num;
    vk::Format vk_fmt;
};

constexpr auto kGcnColorTargetFormatIndex = [] {
    using D = Gcn::DataFormat;
    using N = Gcn::NumberFormat;
    using F = vk::Format;

    std::array<std::array<vk::Format, 16>, 64> idx{};
    for (auto& row : idx) {
        row.fill(F::eUndefined);
    }
    const auto add = [&](D d, N n, F f) {
        idx[static_cast<u32>(d) & 63u][static_cast<u32>(n) & 15u] = f;
    };

    add(D::Format8, N::Unorm, F::eR8Unorm);
    add(D::Format8, N::Snorm, F::eR8Snorm);
    add(D::Format8, N::Uint, F::eR8Uint);
    add(D::Format8, N::Sint, F::eR8Sint);
    add(D::Format8, N::Srgb, F::eR8Srgb);

    add(D::Format16, N::Unorm, F::eR16Unorm);
    add(D::Format16, N::Snorm, F::eR16Snorm);
    add(D::Format16, N::Uint, F::eR16Uint);
    add(D::Format16, N::Sint, F::eR16Sint);
    add(D::Format16, N::Float, F::eR16Sfloat);

    add(D::Format8_8, N::Unorm, F::eR8G8Unorm);
    add(D::Format8_8, N::Snorm, F::eR8G8Snorm);
    add(D::Format8_8, N::Uint, F::eR8G8Uint);
    add(D::Format8_8, N::Sint, F::eR8G8Sint);
    add(D::Format8_8, N::Srgb, F::eR8G8Srgb);

    add(D::Format32, N::Uint, F::eR32Uint);
    add(D::Format32, N::Sint, F::eR32Sint);
    add(D::Format32, N::Float, F::eR32Sfloat);

    add(D::Format16_16, N::Unorm, F::eR16G16Unorm);
    add(D::Format16_16, N::Snorm, F::eR16G16Snorm);
    add(D::Format16_16, N::Uint, F::eR16G16Uint);
    add(D::Format16_16, N::Sint, F::eR16G16Sint);
    add(D::Format16_16, N::Float, F::eR16G16Sfloat);

    add(D::Format10_11_11, N::Float, F::eB10G11R11UfloatPack32);

    add(D::Format2_10_10_10, N::Unorm, F::eA2B10G10R10UnormPack32);
    add(D::Format2_10_10_10, N::Snorm, F::eA2B10G10R10SnormPack32);
    add(D::Format2_10_10_10, N::Uint, F::eA2B10G10R10UintPack32);
    add(D::Format2_10_10_10, N::Sint, F::eA2B10G10R10SintPack32);

    add(D::Format8_8_8_8, N::Unorm, F::eR8G8B8A8Unorm);
    add(D::Format8_8_8_8, N::Snorm, F::eR8G8B8A8Snorm);
    add(D::Format8_8_8_8, N::Uint, F::eR8G8B8A8Uint);
    add(D::Format8_8_8_8, N::Sint, F::eR8G8B8A8Sint);
    add(D::Format8_8_8_8, N::Srgb, F::eR8G8B8A8Srgb);

    add(D::Format32_32, N::Uint, F::eR32G32Uint);
    add(D::Format32_32, N::Sint, F::eR32G32Sint);
    add(D::Format32_32, N::Float, F::eR32G32Sfloat);

    add(D::Format16_16_16_16, N::Unorm, F::eR16G16B16A16Unorm);
    add(D::Format16_16_16_16, N::Snorm, F::eR16G16B16A16Snorm);
    add(D::Format16_16_16_16, N::Uint, F::eR16G16B16A16Uint);
    add(D::Format16_16_16_16, N::Sint, F::eR16G16B16A16Sint);
    add(D::Format16_16_16_16, N::SnormNz, F::eR16G16B16A16Snorm);
    add(D::Format16_16_16_16, N::Float, F::eR16G16B16A16Sfloat);

    add(D::Format32_32_32, N::Uint, F::eR32G32B32Uint);
    add(D::Format32_32_32, N::Sint, F::eR32G32B32Sint);
    add(D::Format32_32_32, N::Float, F::eR32G32B32Sfloat);

    add(D::Format32_32_32_32, N::Uint, F::eR32G32B32A32Uint);
    add(D::Format32_32_32_32, N::Sint, F::eR32G32B32A32Sint);
    add(D::Format32_32_32_32, N::Float, F::eR32G32B32A32Sfloat);

    add(D::Format5_6_5, N::Unorm, F::eR5G6B5UnormPack16);
    add(D::Format1_5_5_5, N::Unorm, F::eA1R5G5B5UnormPack16);
    add(D::Format5_5_5_1, N::Unorm, F::eR5G5B5A1UnormPack16);
    add(D::Format4_4_4_4, N::Unorm, F::eB4G4R4A4UnormPack16);
    add(D::Format5_9_9_9, N::Float, F::eE5B9G9R9UfloatPack32);

    return idx;
}();

// Lock-free seqlock directory of recently resolved guest RT pass signatures used as fallback
// when BB_TARGET_VIEW_DIR=0, targets are scaled/redirected, or TargetViewDirectory misses.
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
        const bool ro_store_none = VkReadonlyStoreNoneEnabled();
        const bool is_resuming = bool(flags & vk::RenderingFlagBits::eResuming);
        auto& contents_tracker = GlobalAttachmentContentsTracker();
        const u32 count = std::min<u32>(sig.color_count, u32(colors.size()));
        u32 layers = 1;
        u32 fallback_w = 0;
        u32 fallback_h = 0;
        for (u32 i = 0; i < count; ++i) {
            const PrimaryAttachmentDesc& c = sig.colors[i];
            if (c.image_view) {
                const bool writable = IsColorAttachmentWritableInLayout(c.layout);
                const bool has_defined =
                    is_resuming ? true
                                : contents_tracker.ConsumeViewDefinedContents(c.image_view,
                                                                              writable);
                colors[i] = vk::RenderingAttachmentInfo{
                    .imageView = c.image_view,
                    .imageLayout = c.layout,
                    .loadOp = SelectAttachmentLoadOp(/*is_clear=*/false, is_resuming, has_defined,
                                                     writable, ro_store_none),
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
            has_depth_att = sig.depth.is_depth || !sig.depth.has_stencil;
            has_stencil_att = sig.depth.has_stencil;
            const bool d_writable = has_depth_att && IsDepthAspectWritableInLayout(d_layout);
            const bool s_writable = has_stencil_att && IsStencilAspectWritableInLayout(d_layout);
            const bool ds_has_defined =
                is_resuming ? true
                            : contents_tracker.ConsumeViewDefinedContents(
                                  sig.depth.image_view, d_writable || s_writable);
            const DepthStencilStoreOps store_ops =
                SelectDepthStencilStoreOps(d_layout, ro_store_none);
            depth = vk::RenderingAttachmentInfo{
                .imageView = sig.depth.image_view,
                .imageLayout = d_layout,
                .loadOp = SelectAttachmentLoadOp(/*is_clear=*/false, is_resuming, ds_has_defined,
                                                 d_writable, ro_store_none),
                .storeOp = store_ops.depth,
            };
            stencil = depth;
            stencil.loadOp = SelectAttachmentLoadOp(/*is_clear=*/false, is_resuming, ds_has_defined,
                                                    s_writable, ro_store_none);
            stencil.storeOp = store_ops.stencil;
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
std::atomic<u64> g_synthetic_fixup_seq{1};

[[nodiscard]] vk::CommandBuffer NextSyntheticFixupHandle() noexcept {
    const u64 seq = g_synthetic_fixup_seq.fetch_add(1u, std::memory_order_relaxed);
    const std::uintptr_t raw = 0x5736F1000000ull + (seq * 0x100ull);
    return vk::CommandBuffer{reinterpret_cast<VkCommandBuffer>(raw)};
}

[[nodiscard]] u32 HashCbHandle(VkCommandBuffer cb) noexcept {
    u64 h = reinterpret_cast<std::uintptr_t>(cb) * 0x9E3779B97F4A7C15ull;
    h ^= h >> 32;
    return static_cast<u32>(h);
}

[[nodiscard]] PrimarySubmitPlan StitchPrimaryStreamsImpl(
    std::span<const WorkerCommandStream* const> streams,
    const PrimaryInitialPassState& initial_pass, PrimaryFixupPool* fixup_pool,
    const PrimaryFixupPool::IsTickFreeFn* is_tick_free,
    PrimaryFixupBatchToken* out_batch_token) {
    PrimarySubmitPlan plan{};
    if (streams.empty() && !initial_pass.active) {
        return plan;
    }
    plan.submit_order.reserve(streams.size() * 2u + 2u);

    std::vector<u8> hoisted_prologues(streams.size(), 0u);

    bool chain_open = initial_pass.active &&
                      (bool(initial_pass.suspend_fixup_cb) || fixup_pool != nullptr);
    bool chain_from_initial = chain_open;
    PrimaryPassSignature active_sig = initial_pass.sig;
    const WorkerCommandStream* pending_suspend_stream = nullptr;

    const auto emit_resume_fixup = [&](const WorkerCommandStream& cur) {
        if (fixup_pool != nullptr) {
            const vk::CommandBuffer cb =
                fixup_pool->AcquireFixupCb(is_tick_free ? *is_tick_free : PrimaryFixupPool::IsTickFreeFn{},
                                           out_batch_token);
            if (cb && RecordResumeFixup(cb, cur.open_sig, true)) {
                fixup_pool->NoteLazyFixupRecorded();
                plan.lazy_fixups.push_back(
                    PrimaryFixupEntry{.cb = cb, .is_resume = true, .sig = cur.open_sig});
                plan.submit_order.push_back(cb);
                ++plan.fixup_cbs_used;
            }
            return;
        }
        if (cur.resume_fixup_cb) {
            plan.submit_order.push_back(cur.resume_fixup_cb);
            ++plan.fixup_cbs_used;
            return;
        }
        const vk::CommandBuffer synth = NextSyntheticFixupHandle();
        plan.lazy_fixups.push_back(
            PrimaryFixupEntry{.cb = synth, .is_resume = true, .sig = cur.open_sig});
        plan.submit_order.push_back(synth);
        ++plan.fixup_cbs_used;
    };

    const auto close_open_chain = [&]() {
        if (!chain_open) {
            return;
        }
        if (chain_from_initial && initial_pass.suspend_fixup_cb) {
            plan.submit_order.push_back(initial_pass.suspend_fixup_cb);
            ++plan.fixup_cbs_used;
        } else if (fixup_pool != nullptr) {
            const vk::CommandBuffer cb =
                fixup_pool->AcquireFixupCb(is_tick_free ? *is_tick_free : PrimaryFixupPool::IsTickFreeFn{},
                                           out_batch_token);
            if (cb && RecordSuspendFixup(cb, active_sig, true)) {
                fixup_pool->NoteLazyFixupRecorded();
                plan.lazy_fixups.push_back(
                    PrimaryFixupEntry{.cb = cb, .is_resume = false, .sig = active_sig});
                plan.submit_order.push_back(cb);
                ++plan.fixup_cbs_used;
            }
        } else if (pending_suspend_stream != nullptr &&
                   pending_suspend_stream->suspend_fixup_cb) {
            plan.submit_order.push_back(pending_suspend_stream->suspend_fixup_cb);
            ++plan.fixup_cbs_used;
        } else {
            const vk::CommandBuffer synth = NextSyntheticFixupHandle();
            plan.lazy_fixups.push_back(
                PrimaryFixupEntry{.cb = synth, .is_resume = false, .sig = active_sig});
            plan.submit_order.push_back(synth);
            ++plan.fixup_cbs_used;
        }
        chain_open = false;
        chain_from_initial = false;
        pending_suspend_stream = nullptr;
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

        const bool cur_can_resume = cur->starts_resuming;
        const bool cur_can_suspend = cur->ends_suspending;

        const bool can_merge = chain_open && cur_can_resume && !cur_has_unhoisted_prologue &&
                               active_sig.CompatibleForSuspendResume(cur->open_sig) &&
                               active_sig.RadvFastMergeEligible() &&
                               cur->open_sig.RadvFastMergeEligible();

        if (can_merge) {
            // Both prev's suspend fixup and cur's resume fixup are elided without ever recording
            // them: Mesa RADV merges prev->main_cb and cur->main_cb into one hardware render pass.
            ++plan.merged_boundaries;
            plan.fixup_cbs_elided += 2u;
            plan.submit_order.push_back(cur->main_cb);
        } else {
            close_open_chain();

            if (cur_has_unhoisted_prologue) {
                plan.submit_order.push_back(cur->prologue_cb);
                hoisted_prologues[i] = 1u;
            }

            // Lookahead hoist (vkd3d-proton command.c:24188-24230): hoist subsequent explicitly
            // hazard-free `prologue_cb`s belonging to streams that will merge into this chain
            // ahead of the opening resume fixup so they do not split the hardware render pass.
            if (cur_can_suspend && cur->close_sig.RadvFastMergeEligible()) {
                PrimaryPassSignature lookahead_sig = cur->close_sig;
                for (std::size_t j = i + 1; j < streams.size(); ++j) {
                    const WorkerCommandStream* const next = streams[j];
                    if (next == nullptr) {
                        continue;
                    }
                    if (!next->main_cb || !next->starts_resuming) {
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
                    if (!next->ends_suspending || !next->close_sig.RadvFastMergeEligible()) {
                        break;
                    }
                    lookahead_sig = next->close_sig;
                }
            }

            if (cur_can_resume) {
                emit_resume_fixup(*cur);
            }
            plan.submit_order.push_back(cur->main_cb);
        }

        if (cur_can_suspend) {
            chain_open = true;
            chain_from_initial = false;
            active_sig = cur->close_sig;
            pending_suspend_stream = cur;
        } else {
            chain_open = false;
            chain_from_initial = false;
            pending_suspend_stream = nullptr;
        }
    }

    // Strict Vulkan 1.3 VUID guarantee: never leave a render pass suspended across vkQueueSubmit.
    close_open_chain();
    return plan;
}

} // namespace

void RefreshPrimaryStreamEnvForTest() noexcept {
    bb_env_invalidate_cache();
    g_cached_primary_streams.store(ReadPrimaryStreamsEnvUncached() ? 1u : 0u,
                                   std::memory_order_release);
    g_cached_primary_compute.store(ReadPrimaryComputeEnvUncached() ? 1u : 0u,
                                   std::memory_order_release);
    g_cached_primary_pool_batched.store(ReadPrimaryPoolBatchedEnvUncached() ? 1u : 0u,
                                        std::memory_order_release);
    g_cached_vk_readonly_store_none.store(0ull, std::memory_order_release);
    g_cached_vk_narrow_barriers.store(0ull, std::memory_order_release);
    g_cached_vk_preserve_dcc.store(0ull, std::memory_order_release);
    g_cached_present_dump_triggers.store(0ull, std::memory_order_release);
    g_env_epoch.fetch_add(1u, std::memory_order_acq_rel);
}

bool DgpuRenderPassOptDefault() noexcept {
    if (Detail::g_instance == nullptr) {
        return bb_env_on("BB_DGPU_RENDER_PASS_OPT");
    }
    return VideoCore::DeviceClassEnvOn("BB_DGPU_RENDER_PASS_OPT",
                                       Detail::g_instance->IsIntegrated());
}

bool VkReadonlyStoreNoneEnabled() noexcept {
    if (const char* v = bb_env("BB_VK_READONLY_STORE_NONE"); v != nullptr && v[0] != 0) {
        return !bb_env_off("BB_VK_READONLY_STORE_NONE");
    }
    return DgpuRenderPassOptDefault();
}

bool VkNarrowBarriersEnabled() noexcept {
    if (const char* v = bb_env("BB_VK_NARROW_BARRIERS"); v != nullptr && v[0] != 0) {
        return !bb_env_off("BB_VK_NARROW_BARRIERS");
    }
    return DgpuRenderPassOptDefault();
}

bool VkPreserveDccEnabled() noexcept {
    return ReadEpochCachedBool(g_cached_vk_preserve_dcc, ReadVkPreserveDccEnvUncached);
}

bool PresentFrameDumpOrUavActive(bool mod_uav_access) noexcept {
    if (mod_uav_access) {
        return true;
    }
    return ReadEpochCachedBool(g_cached_present_dump_triggers, ReadPresentDumpTriggersUncached);
}

void AttachmentContentsTracker::RegisterImageCreated(u64 image_uid, u64 guest_addr,
                                                     u64 guest_size) noexcept {
    SetImageDefinedContents(image_uid, guest_addr, guest_size, false);
}

void AttachmentContentsTracker::SetImageDefinedContents(u64 image_uid, u64 guest_addr,
                                                        u64 guest_size,
                                                        bool has_defined_contents) noexcept {
    if (image_uid == 0) {
        return;
    }
    const u64 stamp = clock_.fetch_add(1u, std::memory_order_relaxed);
    ImageSet& set = img_sets_[HashImageUidSet(image_uid)];
    SpinBitGuard guard{set.lock};
    std::size_t victim = 0;
    u64 oldest = ~0ull;
    for (std::size_t i = 0; i < kWays; ++i) {
        auto& slot = set.ways[i];
        if (slot.image_uid == image_uid) {
            slot.guest_addr = guest_addr;
            slot.guest_size = guest_size;
            slot.stamp = stamp;
            slot.has_defined_contents = has_defined_contents;
            return;
        }
        if (slot.image_uid == 0) {
            victim = i;
            oldest = 0;
        } else if (slot.stamp < oldest) {
            oldest = slot.stamp;
            victim = i;
        }
    }
    set.ways[victim] = ImageSlot{
        .image_uid = image_uid,
        .guest_addr = guest_addr,
        .guest_size = guest_size,
        .stamp = stamp,
        .has_defined_contents = has_defined_contents,
    };
}

void AttachmentContentsTracker::BindTargetView(vk::ImageView view, u64 image_uid, u64 guest_addr,
                                               u64 guest_size) noexcept {
    const VkImageView raw_view = static_cast<VkImageView>(view);
    if (raw_view == nullptr || image_uid == 0) {
        return;
    }
    {
        ImageSet& iset = img_sets_[HashImageUidSet(image_uid)];
        SpinBitGuard iguard{iset.lock};
        bool found = false;
        std::size_t ivictim = 0;
        u64 ioldest = ~0ull;
        for (std::size_t i = 0; i < kWays; ++i) {
            auto& slot = iset.ways[i];
            if (slot.image_uid == image_uid) {
                if (guest_addr != 0) {
                    slot.guest_addr = guest_addr;
                }
                if (guest_size != 0) {
                    slot.guest_size = guest_size;
                }
                slot.stamp = clock_.fetch_add(1u, std::memory_order_relaxed);
                found = true;
                break;
            }
            if (slot.image_uid == 0) {
                ivictim = i;
                ioldest = 0;
            } else if (slot.stamp < ioldest) {
                ioldest = slot.stamp;
                ivictim = i;
            }
        }
        if (!found) {
            iset.ways[ivictim] = ImageSlot{
                .image_uid = image_uid,
                .guest_addr = guest_addr,
                .guest_size = guest_size,
                .stamp = clock_.fetch_add(1u, std::memory_order_relaxed),
                .has_defined_contents = true,
            };
        }
    }
    const u64 stamp = clock_.fetch_add(1u, std::memory_order_relaxed);
    ViewSet& vset = view_sets_[HashImageViewSet(raw_view)];
    SpinBitGuard vguard{vset.lock};
    std::size_t victim = 0;
    u64 oldest = ~0ull;
    for (std::size_t i = 0; i < kWays; ++i) {
        auto& slot = vset.ways[i];
        if (slot.view == raw_view) {
            slot.image_uid = image_uid;
            slot.stamp = stamp;
            return;
        }
        if (slot.view == nullptr) {
            victim = i;
            oldest = 0;
        } else if (slot.stamp < oldest) {
            oldest = slot.stamp;
            victim = i;
        }
    }
    vset.ways[victim] = ViewSlot{
        .view = raw_view,
        .image_uid = image_uid,
        .stamp = stamp,
    };
}

void AttachmentContentsTracker::BindTargetViewWithState(vk::ImageView view, u64 image_uid,
                                                        u64 guest_addr, u64 guest_size,
                                                        bool has_defined_contents) noexcept {
    SetImageDefinedContents(image_uid, guest_addr, guest_size, has_defined_contents);
    BindTargetView(view, image_uid, guest_addr, guest_size);
}

void AttachmentContentsTracker::InvalidateFullRange(u64 addr, u64 size) noexcept {
    if (addr == 0 || size == 0) {
        return;
    }
    const u64 range_end = (size > ~u64{0} - addr) ? ~u64{0} : (addr + size);
    for (auto& set : img_sets_) {
        SpinBitGuard guard{set.lock};
        for (auto& slot : set.ways) {
            if (slot.image_uid == 0 || slot.guest_addr == 0 || slot.guest_size == 0) {
                continue;
            }
            const u64 img_end = (slot.guest_size > ~u64{0} - slot.guest_addr)
                                    ? ~u64{0}
                                    : (slot.guest_addr + slot.guest_size);
            if (addr <= slot.guest_addr && img_end <= range_end) {
                slot.has_defined_contents = false;
            }
        }
    }
}

void AttachmentContentsTracker::EvictImage(u64 image_uid) noexcept {
    if (image_uid == 0) {
        return;
    }
    ImageSet& set = img_sets_[HashImageUidSet(image_uid)];
    SpinBitGuard guard{set.lock};
    for (auto& slot : set.ways) {
        if (slot.image_uid == image_uid) {
            slot = ImageSlot{};
        }
    }
}

void AttachmentContentsTracker::Clear() noexcept {
    for (auto& set : img_sets_) {
        SpinBitGuard guard{set.lock};
        set.ways.fill(ImageSlot{});
    }
    for (auto& set : view_sets_) {
        SpinBitGuard guard{set.lock};
        set.ways.fill(ViewSlot{});
    }
}

bool AttachmentContentsTracker::HasImageDefinedContents(u64 image_uid) const noexcept {
    if (image_uid == 0) {
        return true;
    }
    const ImageSet& set = img_sets_[HashImageUidSet(image_uid)];
    SpinBitGuard guard{set.lock};
    for (const auto& slot : set.ways) {
        if (slot.image_uid == image_uid) {
            return slot.has_defined_contents;
        }
    }
    return true;
}

bool AttachmentContentsTracker::HasViewDefinedContents(vk::ImageView view) const noexcept {
    const VkImageView raw_view = static_cast<VkImageView>(view);
    if (raw_view == nullptr) {
        return true;
    }
    u64 image_uid = 0;
    {
        const ViewSet& vset = view_sets_[HashImageViewSet(raw_view)];
        SpinBitGuard vguard{vset.lock};
        for (const auto& slot : vset.ways) {
            if (slot.view == raw_view) {
                image_uid = slot.image_uid;
                break;
            }
        }
    }
    return HasImageDefinedContents(image_uid);
}

bool AttachmentContentsTracker::ConsumeViewDefinedContents(vk::ImageView view,
                                                           bool mark_defined_after) noexcept {
    const VkImageView raw_view = static_cast<VkImageView>(view);
    if (raw_view == nullptr) {
        return true;
    }
    u64 image_uid = 0;
    {
        const ViewSet& vset = view_sets_[HashImageViewSet(raw_view)];
        SpinBitGuard vguard{vset.lock};
        for (const auto& slot : vset.ways) {
            if (slot.view == raw_view) {
                image_uid = slot.image_uid;
                break;
            }
        }
    }
    if (image_uid == 0) {
        return true;
    }
    ImageSet& iset = img_sets_[HashImageUidSet(image_uid)];
    SpinBitGuard iguard{iset.lock};
    for (auto& slot : iset.ways) {
        if (slot.image_uid == image_uid) {
            const bool prior = slot.has_defined_contents;
            if (mark_defined_after) {
                slot.has_defined_contents = true;
            }
            return prior;
        }
    }
    return true;
}

AttachmentContentsTracker& GlobalAttachmentContentsTracker() noexcept {
    static AttachmentContentsTracker tracker{};
    return tracker;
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

bool PrimaryPoolBatchedEnabled() noexcept {
    u8 v = g_cached_primary_pool_batched.load(std::memory_order_acquire);
    if (v == 0xFFu) [[unlikely]] {
        v = ReadPrimaryPoolBatchedEnvUncached() ? 1u : 0u;
        g_cached_primary_pool_batched.store(v, std::memory_order_release);
    }
    return v != 0u;
}

vk::Format TryGcnColorTargetFormat(Gcn::DataFormat data_format,
                                   Gcn::NumberFormat num_format) noexcept {
    return kGcnColorTargetFormatIndex[static_cast<u32>(data_format) & 63u]
                                     [static_cast<u32>(num_format) & 15u];
}

vk::Format TryGcnDepthTargetFormat(Gcn::DepthBuffer::ZFormat z_format,
                                   Gcn::DepthBuffer::StencilFormat stencil_format) noexcept {
    using Z = Gcn::DepthBuffer::ZFormat;
    using S = Gcn::DepthBuffer::StencilFormat;
    if (z_format == Z::Invalid && stencil_format == S::Stencil8) {
        return vk::Format::eD32SfloatS8Uint;
    }
    if (z_format == Z::Z16 && stencil_format == S::Invalid) {
        return vk::Format::eD16Unorm;
    }
    if (z_format == Z::Z16 && stencil_format == S::Stencil8) {
        return vk::Format::eD16UnormS8Uint;
    }
    if (z_format == Z::Z32Float && stencil_format == S::Invalid) {
        return vk::Format::eD32Sfloat;
    }
    if (z_format == Z::Z32Float && stencil_format == S::Stencil8) {
        return vk::Format::eD32SfloatS8Uint;
    }
    return vk::Format::eUndefined;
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

// ---------------------------------------------------------------------------
// PrimaryFixupBatchToken & PrimaryFixupPool
// ---------------------------------------------------------------------------

void PrimaryFixupBatchToken::AddPage(const std::shared_ptr<PrimaryFixupPoolPage>& page) noexcept {
    if (!page) {
        return;
    }
    for (const auto& wp : inline_pages_) {
        if (wp.lock().get() == page.get()) {
            return;
        }
    }
    if (overflow_pages_) {
        for (const auto& wp : *overflow_pages_) {
            if (wp.lock().get() == page.get()) {
                return;
            }
        }
    }
    page->pending_submissions.fetch_add(1u, std::memory_order_acq_rel);
    for (auto& wp : inline_pages_) {
        if (wp.expired()) {
            wp = page;
            return;
        }
    }
    if (!overflow_pages_) {
        overflow_pages_ = std::make_unique<std::vector<std::weak_ptr<PrimaryFixupPoolPage>>>();
    }
    overflow_pages_->push_back(page);
}

void PrimaryFixupBatchToken::CompleteWithTick(u64 retire_tick) noexcept {
    const auto finish_page = [&](std::weak_ptr<PrimaryFixupPoolPage>& wp) noexcept {
        if (const std::shared_ptr<PrimaryFixupPoolPage> p = wp.lock()) {
            u64 prev = p->max_retire_tick.load(std::memory_order_relaxed);
            while (retire_tick > prev &&
                   !p->max_retire_tick.compare_exchange_weak(
                       prev, retire_tick, std::memory_order_release, std::memory_order_relaxed)) {}
            p->pending_submissions.fetch_sub(1u, std::memory_order_acq_rel);
        }
        wp.reset();
    };
    finish_page(inline_pages_[0]);
    finish_page(inline_pages_[1]);
    if (overflow_pages_) {
        for (auto& wp : *overflow_pages_) {
            finish_page(wp);
        }
        overflow_pages_.reset();
    }
}

PrimaryFixupPool::PrimaryFixupPool(vk::Device device, u32 queue_family_index) noexcept
    : device_{device},
      queue_family_index_{queue_family_index},
      synthetic_handles_{!bool(device)} {}

PrimaryFixupPool::~PrimaryFixupPool() {
    Shutdown();
}

bool PrimaryFixupPool::AllocateNewPage() noexcept {
    auto page = std::make_shared<PrimaryFixupPoolPage>();
    if (synthetic_handles_) {
        const std::uintptr_t raw_pool = 0x573680000000ull + ((next_synthetic_id_++) * 0x100ull);
        page->pool = vk::CommandPool{std::bit_cast<VkCommandPool>(raw_pool)};
        for (u32 i = 0; i < kFixupsPerPage; ++i) {
            const std::uintptr_t raw_cb = 0x573600000000ull + ((next_synthetic_id_++) * 0x100ull);
            page->cbs[i] = vk::CommandBuffer{reinterpret_cast<VkCommandBuffer>(raw_cb)};
        }
    } else {
        const vk::CommandPoolCreateInfo pool_ci{
            .flags = vk::CommandPoolCreateFlagBits::eTransient,
            .queueFamilyIndex = queue_family_index_,
        };
        auto created_pool = device_.createCommandPoolUnique(pool_ci);
        if (created_pool.result != vk::Result::eSuccess || !created_pool.value) {
            return false;
        }
        const vk::CommandBufferAllocateInfo alloc_ci{
            .commandPool = *created_pool.value,
            .level = vk::CommandBufferLevel::ePrimary,
            .commandBufferCount = kFixupsPerPage,
        };
        auto cbs = device_.allocateCommandBuffers(alloc_ci);
        if (cbs.result != vk::Result::eSuccess || cbs.value.size() != kFixupsPerPage) {
            return false;
        }
        page->owned_pool = std::move(created_pool.value);
        page->pool = *page->owned_pool;
        for (u32 i = 0; i < kFixupsPerPage; ++i) {
            page->cbs[i] = cbs.value[i];
        }
    }
    all_pages_.push_back(page);
    active_page_ = std::move(page);
    return true;
}

void PrimaryFixupPool::DrainRetired(const IsTickFreeFn& is_tick_free) noexcept {
    std::size_t write_idx = 0;
    for (std::size_t i = 0; i < in_flight_pages_.size(); ++i) {
        std::shared_ptr<PrimaryFixupPoolPage>& page = in_flight_pages_[i];
        if (page->pending_submissions.load(std::memory_order_acquire) != 0u) {
            if (write_idx != i) {
                in_flight_pages_[write_idx] = std::move(page);
            }
            ++write_idx;
            continue;
        }
        const u64 max_tick = page->max_retire_tick.load(std::memory_order_acquire);
        const bool free_now = max_tick == 0 || !is_tick_free || is_tick_free(max_tick);
        if (free_now) {
            if (page->dirty) {
                if (!synthetic_handles_ && device_ && page->pool) {
                    (void)device_.resetCommandPool(page->pool, {});
                }
                ++pool_reset_count_;
                page->dirty = false;
            }
            page->cursor = 0;
            page->max_retire_tick.store(0, std::memory_order_relaxed);
            free_pages_.push_back(std::move(page));
        } else {
            if (write_idx != i) {
                in_flight_pages_[write_idx] = std::move(page);
            }
            ++write_idx;
        }
    }
    in_flight_pages_.resize(write_idx);
}

vk::CommandBuffer PrimaryFixupPool::AcquireFixupCb(const IsTickFreeFn& is_tick_free,
                                                   PrimaryFixupBatchToken* batch_token) noexcept {
    if (!active_page_ || active_page_->cursor >= kFixupsPerPage) {
        if (active_page_) {
            in_flight_pages_.push_back(std::move(active_page_));
        }
        if (free_pages_.empty()) {
            DrainRetired(is_tick_free);
        }
        if (!free_pages_.empty()) {
            active_page_ = std::move(free_pages_.back());
            free_pages_.pop_back();
        } else if (!AllocateNewPage()) {
            return vk::CommandBuffer{};
        }
    }
    active_page_->dirty = true;
    if (batch_token != nullptr) {
        batch_token->AddPage(active_page_);
    }
    const vk::CommandBuffer cb = active_page_->cbs[active_page_->cursor++];
    if (active_page_->cursor >= kFixupsPerPage) {
        in_flight_pages_.push_back(std::move(active_page_));
    }
    return cb;
}

void PrimaryFixupPool::Shutdown() noexcept {
    active_page_.reset();
    free_pages_.clear();
    in_flight_pages_.clear();
    all_pages_.clear();
}

// ---------------------------------------------------------------------------
// Stitching & VUID Validation
// ---------------------------------------------------------------------------

PrimarySubmitPlan StitchPrimaryStreams(std::span<const WorkerCommandStream* const> streams,
                                       const PrimaryInitialPassState& initial_pass) {
    return StitchPrimaryStreamsImpl(streams, initial_pass, nullptr, nullptr, nullptr);
}

PrimarySubmitPlan StitchPrimaryStreamsWithFixupPool(
    std::span<const WorkerCommandStream* const> streams, PrimaryFixupPool& fixup_pool,
    const PrimaryFixupPool::IsTickFreeFn& is_tick_free, PrimaryFixupBatchToken* out_batch_token,
    const PrimaryInitialPassState& initial_pass) {
    return StitchPrimaryStreamsImpl(streams, initial_pass, &fixup_pool, &is_tick_free,
                                    out_batch_token);
}

bool ValidatePrimarySubmitPlanVuid(std::span<const WorkerCommandStream* const> streams,
                                   const PrimarySubmitPlan& plan,
                                   const PrimaryInitialPassState& initial_pass) noexcept {
    bool suspended = initial_pass.active;
    PrimaryPassSignature suspended_sig = initial_pass.sig;

    for (const vk::CommandBuffer cb : plan.submit_order) {
        if (!cb) {
            return false;
        }
        bool matched = false;
        if (initial_pass.active && initial_pass.suspend_fixup_cb &&
            cb == initial_pass.suspend_fixup_cb) {
            if (!suspended || !suspended_sig.CompatibleForSuspendResume(initial_pass.sig)) {
                return false;
            }
            suspended = false;
            matched = true;
        }
        for (std::size_t k = 0; !matched && k < plan.lazy_fixups.size(); ++k) {
            const PrimaryFixupEntry& fx = plan.lazy_fixups[k];
            if (cb != fx.cb) {
                continue;
            }
            if (fx.is_resume) {
                if (suspended) {
                    return false;
                }
                suspended = true;
                suspended_sig = fx.sig;
            } else {
                if (!suspended || !suspended_sig.CompatibleForSuspendResume(fx.sig)) {
                    return false;
                }
                suspended = false;
            }
            matched = true;
        }
        for (std::size_t i = 0; !matched && i < streams.size(); ++i) {
            const WorkerCommandStream* const s = streams[i];
            if (s == nullptr) {
                continue;
            }
            if (s->has_prologue && s->prologue_cb && cb == s->prologue_cb) {
                if (suspended) {
                    return false;
                }
                matched = true;
            } else if (s->resume_fixup_cb && cb == s->resume_fixup_cb) {
                if (suspended) {
                    return false;
                }
                suspended = true;
                suspended_sig = s->open_sig;
                matched = true;
            } else if (s->main_cb && cb == s->main_cb) {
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
            } else if (s->suspend_fixup_cb && cb == s->suspend_fixup_cb) {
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
    if (hooks.emit_prologue_ops != nullptr && stream.prologue_cb && !stream.prologue_recording &&
        (hooks.has_pending_prologue_ops == nullptr ||
         hooks.has_pending_prologue_ops(stream, hooks.user_data))) {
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
    const bool merge_eligible = sig.RadvFastMergeEligible();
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

bool EnsurePrimaryStreamHostBarrier(WorkerCommandStream& stream) noexcept {
    if (!stream.prologue_cb) {
        return false;
    }
    if (!stream.prologue_recording) {
        const vk::CommandBufferBeginInfo pbegin{
            .flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit,
        };
        if (stream.prologue_cb.begin(pbegin) != vk::Result::eSuccess) {
            return false;
        }
        stream.prologue_recording = true;
    }
    if (!stream.has_prologue) {
        stream.has_prologue = true;
        stream.prologue_hoistable = true;
    }
    const vk::MemoryBarrier2 host_barrier{
        .srcStageMask = vk::PipelineStageFlagBits2::eHost,
        .srcAccessMask = vk::AccessFlagBits2::eHostWrite,
        .dstStageMask = vk::PipelineStageFlagBits2::eAllGraphics,
        .dstAccessMask =
            vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eUniformRead,
    };
    stream.prologue_cb.pipelineBarrier2(
        {.memoryBarrierCount = 1u, .pMemoryBarriers = &host_barrier});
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
    // Wave 6: 0 fixup recordings on GXWorker! Unmerged boundary fixups are recorded lazily on
    // bb:GpuComm via PrimaryFixupPool inside StitchPrimaryStreamsWithFixupPool.
    return true;
}

void SetPrimaryStreamHooks(const PrimaryStreamHooks& hooks) noexcept {
    u64 cur = g_hooks_seq.load(std::memory_order_relaxed);
    while ((cur & 1ull) != 0ull ||
           !g_hooks_seq.compare_exchange_weak(cur, cur + 1ull, std::memory_order_acq_rel,
                                              std::memory_order_relaxed)) {
        cur = g_hooks_seq.load(std::memory_order_relaxed);
    }
    g_hooks = hooks;
    g_hooks_seq.store(cur + 2ull, std::memory_order_release);
}

PrimaryStreamHooks GetPrimaryStreamHooks() noexcept {
    for (;;) {
        const u64 s1 = g_hooks_seq.load(std::memory_order_acquire);
        if ((s1 & 1ull) != 0ull) {
            continue;
        }
        const PrimaryStreamHooks snap = g_hooks;
        const u64 s2 = g_hooks_seq.load(std::memory_order_acquire);
        if (s1 == s2) {
            return snap;
        }
    }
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
    if (hooks.resolve_pass_signature != nullptr &&
        hooks.resolve_pass_signature(regs, target_scale, out_sig, hooks.user_data)) {
        return true;
    }
    if (hooks.lookup_color_attachment != nullptr || hooks.lookup_depth_attachment != nullptr) {
        PrimaryPassSignature built{};
        const bool color_off = regs.color_control.mode == Gcn::ColorControl::OperationMode::Disable;
        u32 max_color = 0;
        u32 min_w = ~0u;
        u32 min_h = ~0u;
        bool hook_ok = true;
        if (!color_off) {
            for (u32 cb = 0; cb < Gcn::NUM_COLOR_BUFFERS; ++cb) {
                if (regs.color_target_mask.GetMask(cb) == 0 || !regs.color_buffers[cb]) {
                    continue;
                }
                if (hooks.lookup_color_attachment == nullptr ||
                    !hooks.lookup_color_attachment(regs.color_buffers[cb], target_scale,
                                                   built.colors[cb], hooks.user_data)) {
                    hook_ok = false;
                    break;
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
        if (hook_ok && (want_z || want_s)) {
            if (hooks.lookup_depth_attachment == nullptr ||
                !hooks.lookup_depth_attachment(regs.depth_buffer, regs.depth_view,
                                               regs.depth_control, target_scale, built.depth,
                                               hooks.user_data)) {
                hook_ok = false;
            } else {
                built.has_depth = true;
                if (built.depth.width > 0 && built.depth.height > 0) {
                    min_w = std::min(min_w, built.depth.width);
                    min_h = std::min(min_h, built.depth.height);
                }
            }
        }
        if (hook_ok && (built.color_count > 0 || built.has_depth) && min_w != ~0u &&
            min_h != ~0u) {
            built.render_area = vk::Rect2D{.offset = {0, 0}, .extent = {min_w, min_h}};
            out_sig = built;
            return true;
        }
        // Clean fallback to g_pass_dir (PublishLivePrimaryPassSignature) when BB_TARGET_VIEW_DIR=0,
        // targets are scaled/redirected, or an attachment is not yet in TargetViewDirectory.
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

    const vk::MemoryBarrier2 post_barrier =
        VkNarrowBarriersEnabled()
            ? MakeNarrowPrePassBarrier()
            : vk::MemoryBarrier2{
                  .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                  .srcAccessMask =
                      vk::AccessFlagBits2::eShaderWrite | vk::AccessFlagBits2::eShaderRead,
                  .dstStageMask = vk::PipelineStageFlagBits2::eAllGraphics |
                                  vk::PipelineStageFlagBits2::eComputeShader |
                                  vk::PipelineStageFlagBits2::eDrawIndirect |
                                  vk::PipelineStageFlagBits2::eVertexInput,
                  .dstAccessMask = vk::AccessFlagBits2::eShaderRead |
                                   vk::AccessFlagBits2::eUniformRead |
                                   vk::AccessFlagBits2::eVertexAttributeRead |
                                   vk::AccessFlagBits2::eIndexRead |
                                   vk::AccessFlagBits2::eIndirectCommandRead |
                                   vk::AccessFlagBits2::eColorAttachmentRead |
                                   vk::AccessFlagBits2::eColorAttachmentWrite |
                                   vk::AccessFlagBits2::eDepthStencilAttachmentRead |
                                   vk::AccessFlagBits2::eDepthStencilAttachmentWrite |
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
    DirectCompute::ComputeDispatchCache::Entry local_entry{};
    if (!comp_ctx.cache->LookupSnapshot(
            comp_ctx.pipeline_key, cs_user_data, comp_ctx.buffer_binding_gen,
            comp_ctx.texture_registry_gen, comp_ctx.texture_sampler_epoch, local_entry)) {
        return false;
    }
    if (!local_entry.valid || local_entry.has_flat_ssbo ||
        local_entry.write_count > DirectCompute::ComputeDispatchCache::kMaxCachedWrites ||
        (local_entry.write_count > 0 &&
         (!comp_ctx.uses_push_descriptors ||
          local_entry.write_count >= comp_ctx.max_push_descriptors))) {
        return false;
    }
    if (local_entry.bound_image_count > 0) {
        if (comp_ctx.image_state_epoch != local_entry.image_state_epoch) {
            return false;
        }
        for (u32 i = 0; i < local_entry.bound_image_count; ++i) {
            if (local_entry.bound_images[i].is_storage_write) {
                return false;
            }
        }
    }
    for (u32 i = 0; i < local_entry.srt_root_count; ++i) {
        const auto& r = local_entry.srt_roots[i];
        if (!BbMem::ChunkEpoch::StampHolds(r.epoch_stamp, r.address, r.bytes)) {
            return false;
        }
    }
    for (u32 i = 0; i < local_entry.bound_buffer_count; ++i) {
        const auto& b = local_entry.bound_buffers[i];
        if (b.is_paged && b.is_written) {
            return false;
        }
        if (!b.is_paged && b.buffer_ptr != nullptr && !b.is_written && b.guest_addr != 0 &&
            b.size != 0 && !BbMem::ChunkEpoch::StampHolds(b.epoch_stamp, b.guest_addr, b.size)) {
            return false;
        }
    }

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
        // Compute dispatches in prologue_cb must execute in stream order rather than hoisting
        // ahead of an earlier merged span's render pass.
        stream.prologue_hoistable = false;
        ++stream.compute_count;
        return true;
    }

    if (!stream.main_cb) {
        return false;
    }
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

    const bool can_suspend_tail = stream.close_sig.RadvFastMergeEligible();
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
// WorkerPrimaryPool (lock-free O(1) retirement + batched VkCommandPool pages)
// ---------------------------------------------------------------------------

void WorkerPrimaryPool::PoolPage::InsertCbIndex(VkCommandBuffer cb, u32 slot) noexcept {
    if (cb == nullptr) {
        return;
    }
    const u32 mask = static_cast<u32>(cb_index.size() - 1u);
    u32 idx = HashCbHandle(cb) & mask;
    for (u32 probe = 0; probe < cb_index.size(); ++probe) {
        if (cb_index[idx].slot_plus_1 == 0u) {
            cb_index[idx].main_cb = cb;
            cb_index[idx].slot_plus_1 = static_cast<u8>(slot + 1u);
            return;
        }
        idx = (idx + 1u) & mask;
    }
}

WorkerCommandStream* WorkerPrimaryPool::PoolPage::LookupByMainCb(VkCommandBuffer cb) noexcept {
    if (cb == nullptr) {
        return nullptr;
    }
    const u32 mask = static_cast<u32>(cb_index.size() - 1u);
    u32 idx = HashCbHandle(cb) & mask;
    for (u32 probe = 0; probe < cb_index.size(); ++probe) {
        const u8 sp1 = cb_index[idx].slot_plus_1;
        if (sp1 == 0u) {
            return nullptr;
        }
        if (cb_index[idx].main_cb == cb) {
            return &streams[static_cast<u32>(sp1 - 1u)];
        }
        idx = (idx + 1u) & mask;
    }
    return nullptr;
}

WorkerPrimaryPool::WorkerPrimaryPool(vk::Device device, u32 queue_family_index) noexcept
    : device_{device},
      queue_family_index_{queue_family_index},
      synthetic_handles_{!bool(device)} {}

WorkerPrimaryPool::~WorkerPrimaryPool() {
    Shutdown();
}

void WorkerPrimaryPool::ResetStreamStateForAcquire(WorkerCommandStream& s) noexcept {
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
    if (s.inline_ctx != nullptr) {
        s.inline_ctx->ClearFast();
    }
}

void WorkerPrimaryPool::ResetCompletedPage(PoolPage& page) noexcept {
    if (page.dirty) {
        if (!synthetic_handles_ && device_ && page.pool) {
            (void)device_.resetCommandPool(page.pool, {});
        }
        pool_reset_count_.fetch_add(1u, std::memory_order_relaxed);
        page.dirty = false;
    }
    page.next_slot = 0;
    page.max_retire_tick.store(0, std::memory_order_relaxed);
}

WorkerPrimaryPool::PoolPage* WorkerPrimaryPool::AllocatePage() noexcept {
    const u32 cap = PrimaryPoolBatchedEnabled() ? kStreamsPerPage : 1u;
    auto page = std::make_unique<PoolPage>();
    page->page_idx = static_cast<u32>(owned_pages_.size());
    page->capacity = cap;

    if (synthetic_handles_) {
        const auto next_cb = [&]() noexcept -> vk::CommandBuffer {
            const std::uintptr_t raw = 0x573500000000ull + ((next_synthetic_id_++) * 0x100ull);
            return vk::CommandBuffer{reinterpret_cast<VkCommandBuffer>(raw)};
        };
        const std::uintptr_t raw_pool = 0x573580000000ull + ((next_synthetic_id_++) * 0x100ull);
        page->pool = vk::CommandPool{std::bit_cast<VkCommandPool>(raw_pool)};
        for (u32 i = 0; i < cap; ++i) {
            WorkerCommandStream& s = page->streams[i];
            s.pool = page->pool;
            s.prologue_cb = next_cb();
            s.resume_fixup_cb = vk::CommandBuffer{};
            s.main_cb = next_cb();
            s.suspend_fixup_cb = vk::CommandBuffer{};
            s.owner_pool = this;
            s.owner_page = page.get();
            s.page_idx = page->page_idx;
            s.slot_in_page = i;
            s.inline_ctx = &page->inline_ctxs[i];
            page->InsertCbIndex(static_cast<VkCommandBuffer>(s.main_cb), i);
        }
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
            .commandBufferCount = cap * 2u,
        };
        auto cbs = device_.allocateCommandBuffers(alloc_ci);
        if (cbs.result != vk::Result::eSuccess || cbs.value.size() != cap * 2u) {
            return nullptr;
        }
        page->owned_pool = std::move(created_pool.value);
        page->pool = *page->owned_pool;
        for (u32 i = 0; i < cap; ++i) {
            WorkerCommandStream& s = page->streams[i];
            s.pool = page->pool;
            s.prologue_cb = cbs.value[i * 2u + 0u];
            s.resume_fixup_cb = vk::CommandBuffer{};
            s.main_cb = cbs.value[i * 2u + 1u];
            s.suspend_fixup_cb = vk::CommandBuffer{};
            s.owner_pool = this;
            s.owner_page = page.get();
            s.page_idx = page->page_idx;
            s.slot_in_page = i;
            s.inline_ctx = &page->inline_ctxs[i];
            page->InsertCbIndex(static_cast<VkCommandBuffer>(s.main_cb), i);
        }
    }

    PoolPage* const raw = page.get();
    owned_pages_.push_back(std::move(page));
    total_allocated_streams_.fetch_add(cap, std::memory_order_release);
    total_allocated_pages_.fetch_add(1u, std::memory_order_release);

    PoolPage* head = head_page_.load(std::memory_order_relaxed);
    do {
        raw->next_page = head;
    } while (!head_page_.compare_exchange_weak(head, raw, std::memory_order_release,
                                               std::memory_order_relaxed));
    return raw;
}

void WorkerPrimaryPool::DrainRetired(const IsTickFreeFn& is_tick_free) noexcept {
    std::size_t write_idx = 0;
    for (std::size_t i = 0; i < in_flight_pages_.size(); ++i) {
        PoolPage* const page = in_flight_pages_[i];
        if (page->leased_mask.load(std::memory_order_acquire) != 0u) {
            in_flight_pages_[write_idx++] = page;
            continue;
        }
        const u64 max_tick = page->max_retire_tick.load(std::memory_order_acquire);
        const bool free_now = max_tick == 0 || !is_tick_free || is_tick_free(max_tick);
        if (free_now) {
            ResetCompletedPage(*page);
            free_pages_.push_back(page);
        } else {
            in_flight_pages_[write_idx++] = page;
        }
    }
    in_flight_pages_.resize(write_idx);
}

WorkerCommandStream* WorkerPrimaryPool::AcquireStream(const IsTickFreeFn& is_tick_free) noexcept {
    if (active_page_ == nullptr || active_page_->next_slot >= active_page_->capacity) {
        if (active_page_ != nullptr) {
            in_flight_pages_.push_back(active_page_);
            active_page_ = nullptr;
        }
        if (free_pages_.empty()) {
            DrainRetired(is_tick_free);
        }
        if (!free_pages_.empty()) {
            active_page_ = free_pages_.back();
            free_pages_.pop_back();
        } else {
            active_page_ = AllocatePage();
            if (active_page_ == nullptr) {
                return nullptr;
            }
        }
    }

    PoolPage* const page = active_page_;
    const u32 slot = page->next_slot++;
    page->dirty = true;
    page->leased_mask.fetch_or(1u << slot, std::memory_order_acq_rel);

    WorkerCommandStream& s = page->streams[slot];
    ResetStreamStateForAcquire(s);

    if (page->next_slot >= page->capacity) {
        in_flight_pages_.push_back(page);
        active_page_ = nullptr;
    }
    return &s;
}

void WorkerPrimaryPool::RecycleStream(WorkerCommandStream* stream, u64 retire_tick) noexcept {
    if (stream == nullptr || stream->owner_pool != this || stream->owner_page == nullptr) {
        return;
    }
    auto* const page = static_cast<PoolPage*>(stream->owner_page);
    const u32 slot = stream->slot_in_page;
    if (slot >= page->capacity) {
        return;
    }
    const u32 bit = 1u << slot;
    if ((page->leased_mask.load(std::memory_order_acquire) & bit) == 0u) {
        return;
    }
    stream->retire_tick = retire_tick;
    u64 prev_max = page->max_retire_tick.load(std::memory_order_relaxed);
    while (retire_tick > prev_max &&
           !page->max_retire_tick.compare_exchange_weak(
               prev_max, retire_tick, std::memory_order_release, std::memory_order_relaxed)) {}
    page->leased_mask.fetch_and(~bit, std::memory_order_acq_rel);
}

bool WorkerPrimaryPool::TryRecycleByMainCb(vk::CommandBuffer main_cb, u64 retire_tick) noexcept {
    WorkerCommandStream* const found = FindStreamByMainCb(main_cb);
    if (found == nullptr) {
        return false;
    }
    RecycleStream(found, retire_tick);
    return true;
}

WorkerCommandStream* WorkerPrimaryPool::FindStreamByMainCb(vk::CommandBuffer main_cb) const noexcept {
    if (!main_cb) {
        return nullptr;
    }
    const VkCommandBuffer raw = static_cast<VkCommandBuffer>(main_cb);
    for (PoolPage* page = head_page_.load(std::memory_order_acquire); page != nullptr;
         page = page->next_page) {
        if (WorkerCommandStream* const hit = page->LookupByMainCb(raw)) {
            return hit;
        }
    }
    return nullptr;
}

void WorkerPrimaryPool::Shutdown() noexcept {
    head_page_.store(nullptr, std::memory_order_release);
    active_page_ = nullptr;
    free_pages_.clear();
    in_flight_pages_.clear();
    owned_pages_.clear();
    total_allocated_streams_.store(0, std::memory_order_release);
    total_allocated_pages_.store(0, std::memory_order_release);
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
