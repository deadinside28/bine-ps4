// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Wave 5 Task 3 + Wave 6 Task 1: Zero-overhead parallel primary WorkerCommandStream sequence
// stitched via Vulkan 1.3 VK_RENDERING_SUSPENDING_BIT / VK_RENDERING_RESUMING_BIT
// (vkd3d-proton d3d12_command_list_sequence + Mesa RADV radv_cmd_buffer.c:11363, 11497
// fast-merge invariants), lazy PrimaryFixupPool, batched epoch VkCommandPool pages, lock-free O(1)
// stream retirement, and TargetViewDirectory / WorkerInlineOps integration for the bine-ps4
// translation layer.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <ranges>
#include <span>
#include <utility>
#include <vector>

#include "common/types.h"
#include "gcn/regs.h"
#include "render/compute_dispatch_cache.h"
#include "render/target_view_directory.h"
#include "render/worker_inline_ops.h"
#include "vulkan/vk_common.h"

namespace Vulkan::GameVkDirect {

class WorkerPrimaryPool;
class PrimaryFixupPool;

/// Opt-in switches (default =0 for safe A/B validation across titles in the translation layer)
/// plus Wave 6 batched command-pool toggle (`BB_PRIMARY_POOL_BATCHED`, default =1 in production).
[[nodiscard]] bool PrimaryWorkerStreamsEnabled() noexcept;
[[nodiscard]] bool PrimaryStreamComputeEnabled() noexcept;
[[nodiscard]] bool PrimaryPoolBatchedEnabled() noexcept;

/// Wave 8 Task 3 opt-in switches (all default =0 in the translation layer).
[[nodiscard]] bool VkReadonlyStoreNoneEnabled() noexcept;
[[nodiscard]] bool VkNarrowBarriersEnabled() noexcept;
[[nodiscard]] bool VkPreserveDccEnabled() noexcept;
[[nodiscard]] bool ReadyStableSampledLayoutEnabled() noexcept;

[[nodiscard]] constexpr vk::ImageLayout ReadOnlyDepthAttachmentLayout(
    bool has_stencil, bool stable_sampled_layout) noexcept {
    // Ready publishes depth samples in DepthStencilReadOnlyOptimal, including depth-only views.
    // The attachment and sampled image can share that layout for read-only depth tests.
    return has_stencil || stable_sampled_layout ? vk::ImageLayout::eDepthStencilReadOnlyOptimal
                                                : vk::ImageLayout::eDepthReadOnlyOptimal;
}

/// Re-reads primary stream and Wave 8 Vulkan barrier/DCC/store-op switches after environment
/// changes in standalone unit tests (calling bb_env_invalidate_cache() first).
void RefreshPrimaryStreamEnvForTest() noexcept;

struct DepthStencilStoreOps {
    vk::AttachmentStoreOp depth = vk::AttachmentStoreOp::eStore;
    vk::AttachmentStoreOp stencil = vk::AttachmentStoreOp::eStore;
};

/// Selects depth and stencil storeOp across all 4 read-only / read-write layout combinations when
/// BB_VK_READONLY_STORE_NONE is enabled.
[[nodiscard]] constexpr DepthStencilStoreOps SelectDepthStencilStoreOps(
    vk::ImageLayout layout, bool readonly_store_none_enabled) noexcept {
    if (!readonly_store_none_enabled) {
        return {};
    }
    switch (layout) {
    case vk::ImageLayout::eDepthStencilReadOnlyOptimal:
    case vk::ImageLayout::eDepthReadOnlyOptimal:
    case vk::ImageLayout::eStencilReadOnlyOptimal:
        return {.depth = vk::AttachmentStoreOp::eNone, .stencil = vk::AttachmentStoreOp::eNone};
    case vk::ImageLayout::eDepthReadOnlyStencilAttachmentOptimal:
        return {.depth = vk::AttachmentStoreOp::eNone, .stencil = vk::AttachmentStoreOp::eStore};
    case vk::ImageLayout::eDepthAttachmentStencilReadOnlyOptimal:
        return {.depth = vk::AttachmentStoreOp::eStore, .stencil = vk::AttachmentStoreOp::eNone};
    default:
        return {.depth = vk::AttachmentStoreOp::eStore, .stencil = vk::AttachmentStoreOp::eStore};
    }
}

[[nodiscard]] constexpr bool IsColorAttachmentWritableInLayout(vk::ImageLayout layout) noexcept {
    return layout == vk::ImageLayout::eColorAttachmentOptimal ||
           layout == vk::ImageLayout::eAttachmentFeedbackLoopOptimalEXT ||
           layout == vk::ImageLayout::eGeneral;
}

[[nodiscard]] constexpr bool IsDepthAspectWritableInLayout(vk::ImageLayout layout) noexcept {
    return layout == vk::ImageLayout::eDepthStencilAttachmentOptimal ||
           layout == vk::ImageLayout::eDepthAttachmentOptimal ||
           layout == vk::ImageLayout::eDepthAttachmentStencilReadOnlyOptimal ||
           layout == vk::ImageLayout::eAttachmentFeedbackLoopOptimalEXT ||
           layout == vk::ImageLayout::eGeneral;
}

[[nodiscard]] constexpr bool IsStencilAspectWritableInLayout(vk::ImageLayout layout) noexcept {
    return layout == vk::ImageLayout::eDepthStencilAttachmentOptimal ||
           layout == vk::ImageLayout::eStencilAttachmentOptimal ||
           layout == vk::ImageLayout::eDepthReadOnlyStencilAttachmentOptimal ||
           layout == vk::ImageLayout::eAttachmentFeedbackLoopOptimalEXT ||
           layout == vk::ImageLayout::eGeneral;
}

/// Selects Dynamic Rendering loadOp, allowing eDontCare strictly only when has_defined_contents is
/// proven false on a non-resuming writable attachment aspect.
[[nodiscard]] constexpr vk::AttachmentLoadOp SelectAttachmentLoadOp(
    bool is_clear, bool is_resuming, bool has_defined_contents, bool aspect_writable_in_layout,
    bool readonly_store_none_enabled) noexcept {
    if (is_clear && !is_resuming) {
        return vk::AttachmentLoadOp::eClear;
    }
    if (readonly_store_none_enabled && !is_resuming && aspect_writable_in_layout &&
        !has_defined_contents) {
        return vk::AttachmentLoadOp::eDontCare;
    }
    return vk::AttachmentLoadOp::eLoad;
}

/// Zero-TLS lock-free attachment contents tracker bridging TextureCache image creation / full-range
/// invalidation to Scheduler::BeginRendering and BuiltRenderingInfo::Build. Any unknown or evicted
/// view returns has_defined_contents == true (fail-safe eLoad).
class AttachmentContentsTracker {
public:
    static constexpr std::size_t kNumSets = 256;
    static constexpr std::size_t kWays = 4;

    void RegisterImageCreated(u64 image_uid, u64 guest_addr, u64 guest_size) noexcept;
    void SetImageDefinedContents(u64 image_uid, u64 guest_addr, u64 guest_size,
                                 bool has_defined_contents) noexcept;
    void BindTargetView(vk::ImageView view, u64 image_uid, u64 guest_addr,
                        u64 guest_size) noexcept;
    void BindTargetViewWithState(vk::ImageView view, u64 image_uid, u64 guest_addr,
                                 u64 guest_size, bool has_defined_contents) noexcept;
    void InvalidateFullRange(u64 addr, u64 size) noexcept;
    void EvictImage(u64 image_uid) noexcept;
    void Clear() noexcept;

    [[nodiscard]] bool HasImageDefinedContents(u64 image_uid) const noexcept;
    [[nodiscard]] bool HasViewDefinedContents(vk::ImageView view) const noexcept;

    /// Atomically queries `has_defined_contents` for `view` and, when `mark_defined_after` is true,
    /// marks the underlying image as holding defined contents for subsequent passes.
    [[nodiscard]] bool ConsumeViewDefinedContents(vk::ImageView view,
                                                  bool mark_defined_after) noexcept;

private:
    struct ImageSlot {
        u64 image_uid = 0;
        u64 guest_addr = 0;
        u64 guest_size = 0;
        u64 stamp = 0;
        bool has_defined_contents = true;
    };

    struct ViewSlot {
        VkImageView view = nullptr;
        u64 image_uid = 0;
        u64 stamp = 0;
    };

    struct alignas(64) ImageSet {
        mutable std::atomic<u8> lock{0};
        std::array<ImageSlot, kWays> ways{};
    };

    struct alignas(64) ViewSet {
        mutable std::atomic<u8> lock{0};
        std::array<ViewSlot, kWays> ways{};
    };

    std::atomic<u64> clock_{1};
    std::array<ImageSet, kNumSets> img_sets_{};
    std::array<ViewSet, kNumSets> view_sets_{};
};

[[nodiscard]] AttachmentContentsTracker& GlobalAttachmentContentsTracker() noexcept;

/// Exact pre-pass / post-compute synchronization barrier replacing eAllCommands -> eAllCommands
/// in EmitDirectPreBarrierAndEnd, PassPrelude, and EmitCachedComputeCommands.
[[nodiscard]] constexpr vk::MemoryBarrier2 MakeNarrowPrePassBarrier() noexcept {
    vk::MemoryBarrier2 b{};
    b.srcStageMask = vk::PipelineStageFlagBits2::eComputeShader |
                     vk::PipelineStageFlagBits2::eTransfer;
    b.srcAccessMask = vk::AccessFlagBits2::eShaderWrite |
                      vk::AccessFlagBits2::eTransferWrite;
    b.dstStageMask = vk::PipelineStageFlagBits2::eDrawIndirect |
                     vk::PipelineStageFlagBits2::eVertexInput |
                     vk::PipelineStageFlagBits2::eVertexShader |
                     vk::PipelineStageFlagBits2::eFragmentShader |
                     vk::PipelineStageFlagBits2::eComputeShader;
    b.dstAccessMask = vk::AccessFlagBits2::eIndirectCommandRead |
                      vk::AccessFlagBits2::eIndexRead |
                      vk::AccessFlagBits2::eVertexAttributeRead |
                      vk::AccessFlagBits2::eShaderRead;
    return b;
}

/// Narrows the swapchain `image_acquired` binary wait semaphore (wait_index == 0, wait_value == 0
/// on Present submissions) to eColorAttachmentOutput | eAllTransfer under BB_VK_NARROW_BARRIERS.
[[nodiscard]] constexpr vk::PipelineStageFlags2 SelectSubmitWaitStageMask(
    bool is_present_submit, u32 wait_index, u64 wait_value,
    bool narrow_barriers_enabled) noexcept {
    if (narrow_barriers_enabled && is_present_submit && wait_index == 0 && wait_value == 0) {
        return vk::PipelineStageFlagBits2::eColorAttachmentOutput |
               vk::PipelineStageFlagBits2::eAllTransfer;
    }
    return vk::PipelineStageFlagBits2::eAllCommands;
}

[[nodiscard]] constexpr bool IsReadOnlyDepthStencilLayout(vk::ImageLayout layout) noexcept {
    return layout == vk::ImageLayout::eDepthStencilReadOnlyOptimal ||
           layout == vk::ImageLayout::eDepthReadOnlyOptimal ||
           layout == vk::ImageLayout::eStencilReadOnlyOptimal;
}

/// Returns strictly eDepthStencilAttachmentRead (no Write bit) for read-only depth/stencil layouts
/// under BB_VK_NARROW_BARRIERS so RADV avoids false WAW HTILE flushes across read-only passes.
[[nodiscard]] constexpr vk::AccessFlags2 SelectDepthAttachmentTransitAccess(
    vk::ImageLayout layout, bool narrow_barriers_enabled) noexcept {
    if (narrow_barriers_enabled && IsReadOnlyDepthStencilLayout(layout)) {
        return vk::AccessFlagBits2::eDepthStencilAttachmentRead;
    }
    return vk::AccessFlagBits2::eDepthStencilAttachmentWrite |
           vk::AccessFlagBits2::eDepthStencilAttachmentRead;
}

/// Returns true only when a compute image binding requires a global memory barrier (storage writes
/// or general layout), skipping global barriers on read-only eShaderReadOnlyOptimal / read-only
/// depth bindings.
[[nodiscard]] constexpr bool ComputeImageBindingNeedsGlobalBarrier(
    vk::ImageLayout expected_layout, bool is_storage_write,
    bool narrow_barriers_enabled) noexcept {
    if (is_storage_write) {
        return true;
    }
    if (narrow_barriers_enabled &&
        (expected_layout == vk::ImageLayout::eShaderReadOnlyOptimal ||
         IsReadOnlyDepthStencilLayout(expected_layout))) {
        return false;
    }
    return expected_layout == vk::ImageLayout::eGeneral;
}

/// Checks whether a read-only sampled image is already in a compute-visible read state without
/// requiring its recorded stage mask to be widened to eAllCommands under BB_VK_NARROW_BARRIERS.
[[nodiscard]] constexpr bool IsComputeSampledReadStateReady(
    vk::ImageLayout current_layout, vk::ImageLayout expected_layout,
    vk::AccessFlags2 current_access, vk::PipelineStageFlags2 current_stage,
    bool subresources_split, bool narrow_barriers_enabled) noexcept {
    if (subresources_split || current_layout != expected_layout ||
        current_access != vk::AccessFlagBits2::eShaderRead) {
        return false;
    }
    if (!narrow_barriers_enabled) {
        return current_stage == vk::PipelineStageFlagBits2::eAllCommands;
    }
    constexpr vk::PipelineStageFlags2 kComputeReadyStages =
        vk::PipelineStageFlagBits2::eComputeShader |
        vk::PipelineStageFlagBits2::eAllCommands;
    return bool(current_stage & kComputeReadyStages);
}

/// Checks whether a presenter frame dump trigger or UAV mod pass requires Frame::image in eGeneral.
[[nodiscard]] bool PresentFrameDumpOrUavActive(bool mod_uav_access = false) noexcept;

[[nodiscard]] constexpr vk::ImageLayout SelectPresentFrameLayout(
    bool preserve_dcc_enabled, bool dump_or_uav_active) noexcept {
    return (preserve_dcc_enabled && !dump_or_uav_active)
               ? vk::ImageLayout::eTransferSrcOptimal
               : vk::ImageLayout::eGeneral;
}

[[nodiscard]] constexpr vk::ImageMemoryBarrier2 MakePresentFrameReadBarrier(
    vk::Image image, const vk::ImageSubresourceRange& range, bool preserve_dcc_enabled,
    bool dump_or_uav_active) noexcept {
    vk::ImageMemoryBarrier2 b{};
    b.srcStageMask = vk::PipelineStageFlagBits2::eColorAttachmentOutput;
    b.srcAccessMask = vk::AccessFlagBits2::eColorAttachmentWrite;
    b.oldLayout = vk::ImageLayout::eColorAttachmentOptimal;
    b.image = image;
    b.subresourceRange = range;
    if (preserve_dcc_enabled && !dump_or_uav_active) {
        b.dstStageMask = vk::PipelineStageFlagBits2::eAllTransfer;
        b.dstAccessMask = vk::AccessFlagBits2::eTransferRead;
        b.newLayout = vk::ImageLayout::eTransferSrcOptimal;
    } else {
        b.newLayout = vk::ImageLayout::eGeneral;
    }
    return b;
}

/// Self-contained GCN -> Vulkan render-target format translation matching GcnToVk::TrySurfaceFormat
/// and GcnToVk::TryDepthFormat so worker threads and standalone tests resolve TargetViewDirectory
/// keys without locking TextureCache.
[[nodiscard]] vk::Format TryGcnColorTargetFormat(Gcn::DataFormat data_format,
                                                 Gcn::NumberFormat num_format) noexcept;
[[nodiscard]] vk::Format TryGcnDepthTargetFormat(
    Gcn::DepthBuffer::ZFormat z_format,
    Gcn::DepthBuffer::StencilFormat stencil_format) noexcept;

/// Attachment metadata matching Task 2 TargetViewDirectory layout so Tasks 1+2+3 wire together
/// without header coupling or merge conflicts.
struct PrimaryAttachmentDesc {
    vk::Image image{};
    vk::ImageView image_view{};
    vk::Format format = vk::Format::eUndefined;
    vk::ImageLayout layout = vk::ImageLayout::eColorAttachmentOptimal;
    u32 width = 0;
    u32 height = 0;
    u32 num_samples = 1;
    u32 base_mip_level = 0;
    u32 layer_count = 1;
    bool is_depth = false;
    bool has_stencil = false;
};

/// Dynamic Rendering attachment signature at the opening or closing edge of a WorkerCommandStream.
struct PrimaryPassSignature {
    std::array<PrimaryAttachmentDesc, 8> colors{};
    u32 color_count = 0;
    PrimaryAttachmentDesc depth{};
    bool has_depth = false;
    vk::Rect2D render_area{};

    [[nodiscard]] bool CompatibleForSuspendResume(const PrimaryPassSignature& other) const noexcept;
    [[nodiscard]] bool RadvFastMergeEligible() const noexcept; // проверяет base_mip_level == 0 у всех RT!
};

/// Queued guest-memory 0x50 DMA_DATA copy/fill candidate for WorkerInlineOpsState classification.
struct PendingPrologueDma {
    Wave5::DmaOpDesc desc{};
    vk::Buffer dst_buffer{};
    vk::DeviceSize dst_offset = 0;
    vk::Buffer src_buffer{};
    vk::DeviceSize src_offset = 0;
};

/// Heap-allocated per-slot inline EOP / DMA state owned by WorkerPrimaryPool::PoolPage (0 bytes in
/// PT_TLS). Reuses internal vector capacities across pool resets.
struct PrimaryStreamInlineContext {
    Wave5::WorkerInlineOpsState ops{};
    std::vector<PendingPrologueDma> pending_dmas{};
    std::vector<std::pair<u64, u64>> active_target_ranges{};
    std::vector<std::pair<u64, u64>> pass_read_ranges{};

    void ClearFast() noexcept {
        ops.cpu_visible_eops.clear();
        ops.pending_wbi_writes.clear();
        ops.tracked_copies.fill(Wave5::TrackedCopyRange{});
        ops.tracked_copy_cursor = 0;
        pending_dmas.clear();
        active_target_ranges.clear();
        pass_read_ranges.clear();
    }

    [[nodiscard]] bool HasPendingPrologueWork() const noexcept {
        return !pending_dmas.empty() || !ops.pending_wbi_writes.empty();
    }
};

/// Role-based primary VkCommandBuffer bundle owned per GameThreadCtx (vkd3d-proton model).
/// Wave 6: WorkerPrimaryPool allocates only `prologue_cb` and `main_cb` per slot (0 fixup CB
/// recordings on GXWorker); `resume_fixup_cb` / `suspend_fixup_cb` remain optional for synthetic
/// unit-test streams, while production fixups are recorded lazily via `PrimaryFixupPool`.
struct WorkerCommandStream {
    vk::CommandPool pool{};
    vk::CommandBuffer prologue_cb{};       // hoisted DMA, барьеры, pre-pass compute
    vk::CommandBuffer resume_fixup_cb{};   // опциональный pre-populated fixup CB (для legacy тестов)
    vk::CommandBuffer main_cb{};           // основной primary CB (BeginRendering(RESUMING | SUSPENDING) ... EndRendering)
    vk::CommandBuffer suspend_fixup_cb{};  // опциональный pre-populated fixup CB (для legacy тестов)
    bool has_prologue = false;
    bool starts_resuming = false;          // main_cb открыт с VK_RENDERING_RESUMING_BIT
    bool ends_suspending = false;          // main_cb закрыт с VK_RENDERING_SUSPENDING_BIT
    PrimaryPassSignature open_sig{};       // вложения в начале main_cb
    PrimaryPassSignature close_sig{};      // вложения в конце main_cb
    u32 draw_count = 0;
    u32 compute_count = 0;
    u64 submit_stamp = 0;
    u64 retire_tick = 0;

    /// Optional hint set by WorkerInlineOpsState / pre-pass compute when `prologue_cb` has zero
    /// RAW/WAW hazard on any attachment written earlier in the same SUSPENDING -> RESUMING chain,
    /// allowing `StitchPrimaryStreams` to hoist `prologue_cb` ahead of the chain's opening fixup
    /// without breaking the hardware render pass. Defaults to false (conservative: closes any open
    /// suspended pass before `cur->prologue_cb`).
    bool prologue_hoistable = false;
    bool prologue_recording = false;
    bool main_rendering_active = false;

    /// O(1) lock-free pool ownership & inline EOP/DMA context (0 mutexes, 0 linear scans).
    WorkerPrimaryPool* owner_pool = nullptr;
    void* owner_page = nullptr;
    u32 page_idx = 0;
    u32 slot_in_page = 0;
    PrimaryStreamInlineContext* inline_ctx = nullptr;
};

/// Optional state of an already-suspended pass before the first WorkerCommandStream in a submit.
struct PrimaryInitialPassState {
    bool active = false;
    PrimaryPassSignature sig{};
    vk::CommandBuffer suspend_fixup_cb{};
};

/// Metadata for a lazily allocated or synthesized fixup CB inside PrimarySubmitPlan so VUID
/// validation verifies both pre-populated and lazy fixup plans identically.
struct PrimaryFixupEntry {
    vk::CommandBuffer cb{};
    bool is_resume = false;
    PrimaryPassSignature sig{};
};

/// Result of stitching a sequence of WorkerCommandStreams for a single vkQueueSubmit2.
struct PrimarySubmitPlan {
    std::vector<vk::CommandBuffer> submit_order{};
    u32 merged_boundaries = 0;
    u32 fixup_cbs_used = 0;
    u32 fixup_cbs_elided = 0;
    std::vector<PrimaryFixupEntry> lazy_fixups{};
};

struct PrimaryFixupPoolPage;

/// Small-buffer-optimized retirement token (40 bytes <= 48-byte UniqueFunction SBO) tracking the
/// PrimaryFixupPool pages touched by one stitched submit batch until `DeferToSubmission` assigns
/// the final queue submission tick.
class PrimaryFixupBatchToken {
public:
    PrimaryFixupBatchToken() noexcept = default;
    ~PrimaryFixupBatchToken() noexcept {
        CompleteWithTick(0);
    }

    PrimaryFixupBatchToken(PrimaryFixupBatchToken&&) noexcept = default;
    PrimaryFixupBatchToken& operator=(PrimaryFixupBatchToken&&) noexcept = default;

    PrimaryFixupBatchToken(const PrimaryFixupBatchToken&) = delete;
    PrimaryFixupBatchToken& operator=(const PrimaryFixupBatchToken&) = delete;

    [[nodiscard]] bool Empty() const noexcept {
        return inline_pages_[0].expired() && inline_pages_[1].expired() && !overflow_pages_;
    }

    void CompleteWithTick(u64 retire_tick) noexcept;

    void operator()(u64 retire_tick) noexcept {
        CompleteWithTick(retire_tick);
    }

private:
    friend class PrimaryFixupPool;
    void AddPage(const std::shared_ptr<PrimaryFixupPoolPage>& page) noexcept;

    std::array<std::weak_ptr<PrimaryFixupPoolPage>, 2> inline_pages_{};
    std::unique_ptr<std::vector<std::weak_ptr<PrimaryFixupPoolPage>>> overflow_pages_{};
};

/// Lock-free single-owner (`bb:GpuComm` / `Rasterizer`) pool of primary fixup command buffers
/// (0 mutexes, 0 bytes in PT_TLS). Allocates `kFixupsPerPage` primary CBs per transient
/// `VkCommandPool` page and resets a retired page in one `vkResetCommandPool` call once its
/// `max_retire_tick` completes on the GPU.
class PrimaryFixupPool {
public:
    static constexpr u32 kFixupsPerPage = 64;
    using IsTickFreeFn = std::function<bool(u64)>;

    explicit PrimaryFixupPool(vk::Device device = {}, u32 queue_family_index = 0) noexcept;
    ~PrimaryFixupPool();

    PrimaryFixupPool(const PrimaryFixupPool&) = delete;
    PrimaryFixupPool& operator=(const PrimaryFixupPool&) = delete;

    [[nodiscard]] vk::CommandBuffer AcquireFixupCb(
        const IsTickFreeFn& is_tick_free,
        PrimaryFixupBatchToken* batch_token = nullptr) noexcept;

    void DrainRetired(const IsTickFreeFn& is_tick_free) noexcept;
    void Shutdown() noexcept;

    [[nodiscard]] std::size_t TotalAllocatedFixupCbs() const noexcept {
        return all_pages_.size() * std::size_t{kFixupsPerPage};
    }
    [[nodiscard]] std::size_t TotalAllocatedPages() const noexcept {
        return all_pages_.size();
    }
    [[nodiscard]] u64 PoolResetCount() const noexcept {
        return pool_reset_count_;
    }
    [[nodiscard]] u64 LazyFixupsRecorded() const noexcept {
        return lazy_fixups_recorded_;
    }
    void NoteLazyFixupRecorded() noexcept {
        ++lazy_fixups_recorded_;
    }

private:
    bool AllocateNewPage() noexcept;

    vk::Device device_{};
    u32 queue_family_index_ = 0;
    bool synthetic_handles_ = false;
    std::uint64_t next_synthetic_id_ = 1;

    std::shared_ptr<PrimaryFixupPoolPage> active_page_{};
    std::vector<std::shared_ptr<PrimaryFixupPoolPage>> free_pages_{};
    std::vector<std::shared_ptr<PrimaryFixupPoolPage>> in_flight_pages_{};
    std::vector<std::shared_ptr<PrimaryFixupPoolPage>> all_pages_{};
    u64 pool_reset_count_ = 0;
    u64 lazy_fixups_recorded_ = 0;
};

/// Pure deterministic stitching algorithm (100% backward-compatible with Wave 5 tests).
[[nodiscard]] PrimarySubmitPlan StitchPrimaryStreams(
    std::span<const WorkerCommandStream* const> streams,
    const PrimaryInitialPassState& initial_pass = {});

template <std::ranges::contiguous_range R>
    requires std::same_as<std::remove_cv_t<std::ranges::range_value_t<R>>, WorkerCommandStream*>
[[nodiscard]] inline PrimarySubmitPlan StitchPrimaryStreams(
    R&& streams, const PrimaryInitialPassState& initial_pass = {}) {
    return StitchPrimaryStreams(
        std::span<const WorkerCommandStream* const>{std::ranges::data(streams),
                                                    std::ranges::size(streams)},
        initial_pass);
}

/// Wave 6 lazy-fixup stitching entry point: allocates and records `RecordResumeFixup` /
/// `RecordSuspendFixup` via `fixup_pool` ONLY for unmerged pass boundaries (`fixup_cbs_used`).
[[nodiscard]] PrimarySubmitPlan StitchPrimaryStreamsWithFixupPool(
    std::span<const WorkerCommandStream* const> streams,
    PrimaryFixupPool& fixup_pool,
    const PrimaryFixupPool::IsTickFreeFn& is_tick_free,
    PrimaryFixupBatchToken* out_batch_token = nullptr,
    const PrimaryInitialPassState& initial_pass = {});

template <std::ranges::contiguous_range R>
    requires std::same_as<std::remove_cv_t<std::ranges::range_value_t<R>>, WorkerCommandStream*>
[[nodiscard]] inline PrimarySubmitPlan StitchPrimaryStreamsWithFixupPool(
    R&& streams, PrimaryFixupPool& fixup_pool,
    const PrimaryFixupPool::IsTickFreeFn& is_tick_free,
    PrimaryFixupBatchToken* out_batch_token = nullptr,
    const PrimaryInitialPassState& initial_pass = {}) {
    return StitchPrimaryStreamsWithFixupPool(
        std::span<const WorkerCommandStream* const>{std::ranges::data(streams),
                                                    std::ranges::size(streams)},
        fixup_pool, is_tick_free, out_batch_token, initial_pass);
}

/// Validates Vulkan 1.3 SUSPENDING / RESUMING VUID invariants over a stitched PrimarySubmitPlan:
/// - No `prologue_cb` executes inside an open SUSPENDING -> RESUMING chain.
/// - Every `main_cb` with `starts_resuming` is immediately preceded by a compatible `SUSPENDING` CB.
/// - No sequence ends with an unclosed `SUSPENDING` pass across `vkQueueSubmit`.
[[nodiscard]] bool ValidatePrimarySubmitPlanVuid(
    std::span<const WorkerCommandStream* const> streams,
    const PrimarySubmitPlan& plan,
    const PrimaryInitialPassState& initial_pass = {}) noexcept;

/// Records an empty BeginRendering(VK_RENDERING_SUSPENDING_BIT, LOAD, STORE) + EndRendering fixup.
bool RecordResumeFixup(vk::CommandBuffer cb, const PrimaryPassSignature& sig,
                       bool begin_and_end_cb = true) noexcept;

/// Records an empty BeginRendering(VK_RENDERING_RESUMING_BIT, LOAD, STORE) + EndRendering fixup.
bool RecordSuspendFixup(vk::CommandBuffer cb, const PrimaryPassSignature& sig,
                        bool begin_and_end_cb = true) noexcept;

/// Opens `stream.main_cb` (OneTimeSubmit) and begins Dynamic Rendering with
/// `VK_RENDERING_RESUMING_BIT | VK_RENDERING_SUSPENDING_BIT` when `sig.RadvFastMergeEligible()`,
/// or without suspend/resume flags when `base_mip_level > 0` (closing normally at pass end).
bool BeginPrimaryStreamRendering(WorkerCommandStream& stream,
                                 const PrimaryPassSignature& sig) noexcept;

/// Ends active rendering on `stream.main_cb` and seals `prologue_cb` if open (0 fixup CB
/// recordings on GXWorker; fixup CBs are recorded lazily at stitch time).
/// Leaves `stream.main_cb` outside a render pass so caller/PublishBuild can emit trailing queries
/// or call `main_cb.end()`.
bool SealPrimaryStreamPassAndFixups(WorkerCommandStream& stream) noexcept;

/// Ensures `stream.prologue_cb` is begun, marked hoistable (unless a non-hoistable prologue op
/// already ran), and records a `HOST_WRITE -> ALL_GRAPHICS_SHADER_READ` memory barrier so host-built
/// `ReadyGpuDrawRow` slots are visible before `stream.main_cb` executes in `plan.submit_order`.
[[nodiscard]] bool EnsurePrimaryStreamHostBarrier(WorkerCommandStream& stream) noexcept;

/// Clean callback hooks connecting Task 2 (`GlobalTargetViewDirectory()` and `WorkerInlineOpsState`)
/// to primary worker stream recording.
struct PrimaryComputeContext {
    const void* pipeline_key = nullptr;
    vk::Pipeline pipeline{};
    vk::PipelineLayout layout{};
    DirectCompute::ComputeDispatchCache* cache = nullptr;
    u64 buffer_binding_gen = 0;
    u64 texture_registry_gen = 0;
    u64 texture_sampler_epoch = 0;
    u64 image_state_epoch = 0;
    bool uses_push_descriptors = true;
    u32 max_push_descriptors = 32;
};

struct PrimaryStreamHooks {
    using ResolvePassSignatureFn = bool (*)(const Gcn::Regs& regs, const float target_scale[2],
                                            PrimaryPassSignature& out_sig,
                                            void* user_data) noexcept;
    using LookupColorAttachmentFn = bool (*)(const Gcn::ColorBuffer& cb,
                                             const float target_scale[2],
                                             PrimaryAttachmentDesc& out_desc,
                                             void* user_data) noexcept;
    using LookupDepthAttachmentFn = bool (*)(const Gcn::DepthBuffer& db, Gcn::DepthView db_view,
                                             Gcn::DepthControl db_ctl, const float target_scale[2],
                                             PrimaryAttachmentDesc& out_desc,
                                             void* user_data) noexcept;
    using EmitPrologueOpsFn = bool (*)(WorkerCommandStream& stream, vk::CommandBuffer prologue_cb,
                                       bool& out_hoistable, void* user_data) noexcept;
    using ResolveComputeContextFn = bool (*)(u64 cs_pgm_addr,
                                             const std::array<u32, 16>& cs_user_data,
                                             PrimaryComputeContext& out_ctx,
                                             void* user_data) noexcept;
    using HasPendingPrologueOpsFn = bool (*)(const WorkerCommandStream& stream,
                                             void* user_data) noexcept;

    ResolvePassSignatureFn resolve_pass_signature = nullptr;
    LookupColorAttachmentFn lookup_color_attachment = nullptr;
    LookupDepthAttachmentFn lookup_depth_attachment = nullptr;
    EmitPrologueOpsFn emit_prologue_ops = nullptr;
    ResolveComputeContextFn resolve_compute_context = nullptr;
    void* user_data = nullptr;
    HasPendingPrologueOpsFn has_pending_prologue_ops = nullptr;
};

void SetPrimaryStreamHooks(const PrimaryStreamHooks& hooks) noexcept;
[[nodiscard]] PrimaryStreamHooks GetPrimaryStreamHooks() noexcept;

/// Non-TLS configuration block owned by `Rasterizer` (or standalone tests) backing the Wave 5/6
/// `GlobalTargetViewDirectory()` and `WorkerInlineOpsState` hooks.
struct PrimaryStreamWave5HookState {
    using AllowDirectLookupFn = bool (*)(void* ctx) noexcept;

    AllowDirectLookupFn allow_direct_lookup = nullptr;
    void* allow_ctx = nullptr;
    const vk::detail::DispatchLoaderDynamic* dld = nullptr;
    bool has_buffer_marker2 = false;
    bool defer_ambiguous_readonly_stencil = false;
    void* rasterizer_ctx = nullptr;
};

inline void QueuePrimaryStreamPrologueDma(WorkerCommandStream& stream,
                                          const PendingPrologueDma& dma) {
    if (stream.inline_ctx != nullptr) {
        stream.inline_ctx->pending_dmas.push_back(dma);
    }
}

[[nodiscard]] inline bool RecordPrimaryStreamInlineEop(
    WorkerCommandStream& stream, const PrimaryStreamWave5HookState& state, vk::Buffer dst_buf,
    vk::DeviceSize dst_off, u64 guest_addr, u64 value, u32 size_bytes,
    bool trigger_int) noexcept {
    if (stream.inline_ctx == nullptr) {
        return false;
    }
    return stream.inline_ctx->ops.RecordInlineEop(stream.main_cb, state.has_buffer_marker2, dst_buf,
                                                  dst_off, guest_addr, value, size_bytes,
                                                  trigger_int, state.dld);
}

inline void FlushPrimaryStreamDeferredEops(WorkerCommandStream& stream,
                                           const PrimaryStreamWave5HookState& state) noexcept {
    if (stream.inline_ctx == nullptr || !stream.main_cb || stream.main_rendering_active ||
        stream.inline_ctx->ops.pending_wbi_writes.empty()) {
        return;
    }
    stream.inline_ctx->ops.FlushPendingWbiWrites(stream.main_cb, state.dld);
}

/// Builds `PrimaryStreamHooks` backed by `Wave5::GlobalTargetViewDirectory()` (with clean fallback
/// to `PublishLivePrimaryPassSignature` when `BB_TARGET_VIEW_DIR=0`, scaled, or missing) and
/// `Wave5::WorkerInlineOpsState` (under `BB_WORKER_INLINE_EOP` and `BB_WORKER_DMA_HOIST`).
[[nodiscard]] inline PrimaryStreamHooks MakeWave5PrimaryStreamHooks(
    PrimaryStreamWave5HookState* state) noexcept {
    PrimaryStreamHooks hooks{};
    hooks.user_data = state;

    hooks.lookup_color_attachment = [](const Gcn::ColorBuffer& cb, const float target_scale[2],
                                       PrimaryAttachmentDesc& out_desc,
                                       void* user_data) noexcept -> bool {
        if (!Wave5::TargetViewDirEnabled()) {
            return false;
        }
        if (target_scale != nullptr && (target_scale[0] != 1.0f || target_scale[1] != 1.0f)) {
            return false;
        }
        const auto* const cfg = static_cast<const PrimaryStreamWave5HookState*>(user_data);
        if (cfg != nullptr && cfg->allow_direct_lookup != nullptr &&
            !cfg->allow_direct_lookup(cfg->allow_ctx)) {
            return false;
        }
        const u64 guest_addr = cb.Address();
        const vk::Format fmt = TryGcnColorTargetFormat(cb.GetDataFmt(), cb.GetNumberFmt());
        const u32 width = cb.Pitch();
        const u32 height = cb.Height();
        if (guest_addr == 0 || fmt == vk::Format::eUndefined || width == 0 || height == 0) {
            return false;
        }
        Wave5::TargetViewEntry entry{};
        if (!Wave5::GlobalTargetViewDirectory().Lookup(guest_addr, fmt, width, height,
                                                       /*is_depth=*/false, entry)) {
            return false;
        }
        const u32 base_slice = cb.BaseSlice();
        const u32 total_slices = cb.NumSlices();
        const u32 expected_layers = total_slices > base_slice ? (total_slices - base_slice) : 1u;
        if (entry.base_array_layer != base_slice ||
            entry.layer_count != std::max<u32>(1u, expected_layers)) {
            return false;
        }
        out_desc.image = entry.image;
        out_desc.image_view = entry.image_view;
        out_desc.format = entry.format;
        out_desc.layout = vk::ImageLayout::eColorAttachmentOptimal;
        out_desc.width = entry.width;
        out_desc.height = entry.height;
        out_desc.num_samples = std::max<u32>(1u, entry.num_samples);
        out_desc.base_mip_level = entry.base_mip_level;
        out_desc.layer_count = std::max<u32>(1u, entry.layer_count);
        out_desc.is_depth = false;
        out_desc.has_stencil = false;
        return true;
    };

    hooks.lookup_depth_attachment = [](const Gcn::DepthBuffer& db, Gcn::DepthView db_view,
                                       Gcn::DepthControl db_ctl, const float target_scale[2],
                                       PrimaryAttachmentDesc& out_desc,
                                       void* user_data) noexcept -> bool {
        if (!Wave5::TargetViewDirEnabled()) {
            return false;
        }
        if (target_scale != nullptr && (target_scale[0] != 1.0f || target_scale[1] != 1.0f)) {
            return false;
        }
        const auto* const cfg = static_cast<const PrimaryStreamWave5HookState*>(user_data);
        if (cfg != nullptr && cfg->allow_direct_lookup != nullptr &&
            !cfg->allow_direct_lookup(cfg->allow_ctx)) {
            return false;
        }
        const u64 guest_addr = db.DepthValid() ? db.DepthAddress() : db.StencilAddress();
        const vk::Format fmt = TryGcnDepthTargetFormat(db.z_info.format, db.stencil_info.format);
        const u32 width = db.Pitch();
        const u32 height = db.Height();
        if (guest_addr == 0 || fmt == vk::Format::eUndefined || width == 0 || height == 0) {
            return false;
        }
        Wave5::TargetViewEntry entry{};
        if (!Wave5::GlobalTargetViewDirectory().Lookup(guest_addr, fmt, width, height,
                                                       /*is_depth=*/true, entry)) {
            return false;
        }
        const u32 base_slice = db_view.slice_start;
        const u32 total_slices = db_view.NumSlices();
        const u32 expected_layers = total_slices > base_slice ? (total_slices - base_slice) : 1u;
        if (entry.base_array_layer != base_slice ||
            entry.layer_count != std::max<u32>(1u, expected_layers)) {
            return false;
        }
        const bool depth_writable = bool(db_ctl.depth_enable) && bool(db_ctl.depth_write_enable);
        if (!depth_writable && bool(db_ctl.stencil_enable) && entry.has_stencil && cfg != nullptr &&
            cfg->defer_ambiguous_readonly_stencil) {
            return false;
        }
        const vk::ImageLayout layout =
            depth_writable ? (entry.has_stencil ? vk::ImageLayout::eDepthStencilAttachmentOptimal
                                                : vk::ImageLayout::eDepthAttachmentOptimal)
                           : ReadOnlyDepthAttachmentLayout(entry.has_stencil,
                                                           ReadyStableSampledLayoutEnabled());
        out_desc.image = entry.image;
        out_desc.image_view = entry.image_view;
        out_desc.format = entry.format;
        out_desc.layout = layout;
        out_desc.width = entry.width;
        out_desc.height = entry.height;
        out_desc.num_samples = std::max<u32>(1u, entry.num_samples);
        out_desc.base_mip_level = entry.base_mip_level;
        out_desc.layer_count = std::max<u32>(1u, entry.layer_count);
        out_desc.is_depth = db.DepthValid();
        out_desc.has_stencil = entry.has_stencil && db.StencilValid();
        return true;
    };

    hooks.has_pending_prologue_ops = [](const WorkerCommandStream& stream,
                                        void*) noexcept -> bool {
        if (stream.inline_ctx == nullptr) {
            return false;
        }
        const bool want_dma =
            Wave5::WorkerDmaHoistEnabled() && !stream.inline_ctx->pending_dmas.empty();
        const bool want_eop = Wave5::WorkerInlineEopEnabled() &&
                              !stream.inline_ctx->ops.pending_wbi_writes.empty();
        return want_dma || want_eop;
    };

    hooks.emit_prologue_ops = [](WorkerCommandStream& stream, vk::CommandBuffer prologue_cb,
                                 bool& out_hoistable, void* user_data) noexcept -> bool {
        out_hoistable = false;
        if (stream.inline_ctx == nullptr || !prologue_cb) {
            return false;
        }
        const auto* const cfg = static_cast<const PrimaryStreamWave5HookState*>(user_data);
        const vk::detail::DispatchLoaderDynamic* dld_ptr =
            (cfg != nullptr) ? cfg->dld : nullptr;
        if (dld_ptr == nullptr) {
            [&dld_ptr](const auto& default_disp) noexcept {
                if constexpr (std::is_same_v<std::decay_t<decltype(default_disp)>,
                                             vk::detail::DispatchLoaderDynamic>) {
                    dld_ptr = &default_disp;
                }
            }(VULKAN_HPP_DEFAULT_DISPATCHER);
        }
        if (dld_ptr == nullptr) {
            return false;
        }
        const vk::detail::DispatchLoaderDynamic& dispatch = *dld_ptr;
        const VkCommandBuffer raw_cb = static_cast<VkCommandBuffer>(prologue_cb);

        PrimaryStreamInlineContext& ctx = *stream.inline_ctx;
        bool emitted_dma = false;
        bool emitted_wbi = false;

        if (Wave5::WorkerDmaHoistEnabled() && !ctx.pending_dmas.empty()) {
            std::size_t keep_idx = 0;
            for (std::size_t i = 0; i < ctx.pending_dmas.size(); ++i) {
                const PendingPrologueDma& dma = ctx.pending_dmas[i];
                const Wave5::DmaPlacement placement =
                    ctx.ops.ClassifyDma(dma.desc, ctx.active_target_ranges, ctx.pass_read_ranges,
                                        /*pass_open=*/true);
                if (placement == Wave5::DmaPlacement::HoistToPrologue && dma.dst_buffer &&
                    (dma.desc.is_fill || dma.src_buffer)) {
                    if (dma.desc.is_fill) {
                        if (dispatch.vkCmdFillBuffer != nullptr) {
                            dispatch.vkCmdFillBuffer(
                                raw_cb, static_cast<VkBuffer>(dma.dst_buffer),
                                static_cast<VkDeviceSize>(dma.dst_offset),
                                static_cast<VkDeviceSize>(dma.desc.num_bytes),
                                dma.desc.fill_value);
                        }
                    } else {
                        const VkBufferCopy copy_region{
                            .srcOffset = static_cast<VkDeviceSize>(dma.src_offset),
                            .dstOffset = static_cast<VkDeviceSize>(dma.dst_offset),
                            .size = static_cast<VkDeviceSize>(dma.desc.num_bytes),
                        };
                        if (dispatch.vkCmdCopyBuffer != nullptr) {
                            dispatch.vkCmdCopyBuffer(raw_cb, static_cast<VkBuffer>(dma.src_buffer),
                                                     static_cast<VkBuffer>(dma.dst_buffer), 1u,
                                                     &copy_region);
                        }
                        ctx.ops.NoteHoistedCopy(dma.desc.dst_addr, dma.desc.num_bytes);
                    }
                    emitted_dma = true;
                } else {
                    ctx.pending_dmas[keep_idx++] = dma;
                }
            }
            ctx.pending_dmas.resize(keep_idx);

            if (emitted_dma && (dispatch.vkCmdPipelineBarrier2 != nullptr ||
                                dispatch.vkCmdPipelineBarrier2KHR != nullptr)) {
                const VkMemoryBarrier2 barrier{
                    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                    .pNext = nullptr,
                    .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                    .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    .dstStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
                                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                    VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                    .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT |
                                     VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT |
                                     VK_ACCESS_2_INDEX_READ_BIT |
                                     VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                                     VK_ACCESS_2_UNIFORM_READ_BIT,
                };
                const VkDependencyInfo dep{
                    .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                    .pNext = nullptr,
                    .dependencyFlags = 0,
                    .memoryBarrierCount = 1u,
                    .pMemoryBarriers = &barrier,
                    .bufferMemoryBarrierCount = 0u,
                    .pBufferMemoryBarriers = nullptr,
                    .imageMemoryBarrierCount = 0u,
                    .pImageMemoryBarriers = nullptr,
                };
                if (dispatch.vkCmdPipelineBarrier2 != nullptr) {
                    dispatch.vkCmdPipelineBarrier2(raw_cb, &dep);
                } else {
                    dispatch.vkCmdPipelineBarrier2KHR(raw_cb, &dep);
                }
            }
        }

        if (Wave5::WorkerInlineEopEnabled() && !ctx.ops.pending_wbi_writes.empty()) {
            ctx.ops.FlushPendingWbiWrites(prologue_cb, cfg != nullptr ? cfg->dld : nullptr);
            emitted_wbi = true;
        }

        const bool any_emitted = emitted_dma || emitted_wbi;
        out_hoistable = emitted_dma && !emitted_wbi;
        return any_emitted;
    };

    return hooks;
}

/// Live pass-signature directory populated on the GPU side and queried lock-free on worker threads
/// as clean fallback when `BB_TARGET_VIEW_DIR=0` or a target is absent from TargetViewDirectory.
void PublishLivePrimaryPassSignature(const Gcn::Regs& regs, const float target_scale[2],
                                     const PrimaryPassSignature& sig) noexcept;
[[nodiscard]] bool ResolvePrimaryPassSignature(const Gcn::Regs& regs, const float target_scale[2],
                                               PrimaryPassSignature& out_sig) noexcept;
void ClearPrimaryPassSignatureDirectory() noexcept;

/// Checks whether a cached compute dispatch has a RAW/WAW hazard with an active render pass.
[[nodiscard]] bool HasComputeHazardWithPass(
    const DirectCompute::ComputeDispatchCache::Entry& entry,
    const PrimaryPassSignature& pass_sig,
    std::span<const std::pair<u64, u64>> pass_rt_guest_ranges = {}) noexcept;

/// Records a cached `DISPATCH_DIRECT` into `stream.prologue_cb` (when no RAW/WAW hazard exists
/// with an open pass) or splits `stream.main_cb` with a `COMPUTE_SHADER` memory barrier when a
/// hazard exists, incrementing `stream.compute_count`. Returns false on cache miss for clean CP
/// fallback.
[[nodiscard]] bool TryRecordStreamComputeDispatch(
    WorkerCommandStream& stream, const PrimaryComputeContext& comp_ctx,
    const std::array<u32, 16>& cs_user_data, u32 dim_x, u32 dim_y, u32 dim_z,
    std::span<const std::pair<u64, u64>> pass_rt_guest_ranges = {}) noexcept;

/// Heap-allocated lock-free pool of `WorkerCommandStream` instances owned per `GameThreadCtx`
/// (0 bytes in TLS, 0 mutexes). Groups `kStreamsPerPage` streams into a single transient
/// `VkCommandPool` page (`BB_PRIMARY_POOL_BATCHED=1`) and resets the entire page in one
/// `vkResetCommandPool` call once all leases return and `max_retire_tick` is free.
class WorkerPrimaryPool {
public:
    static constexpr u32 kStreamsPerPage = 32;
    using IsTickFreeFn = std::function<bool(u64)>;

    /// Real-device constructor (`device` creates 1 transient `VkCommandPool` + `2 * capacity`
    /// primary CBs per page) or headless constructor (`device = {}` synthesizes unique non-null
    /// handles for unit tests without a GPU).
    WorkerPrimaryPool(vk::Device device, u32 queue_family_index) noexcept;
    ~WorkerPrimaryPool();

    WorkerPrimaryPool(const WorkerPrimaryPool&) = delete;
    WorkerPrimaryPool& operator=(const WorkerPrimaryPool&) = delete;

    /// Owner thread: hands out the next slot from the active page with zero `vkResetCommandPool`
    /// calls on the hot path, draining and batch-resetting retired pages only at page boundaries.
    [[nodiscard]] WorkerCommandStream* AcquireStream(const IsTickFreeFn& is_tick_free) noexcept;

    /// Lock-free O(1) cross-thread retirement via `stream->owner_page` and `stream->slot_in_page`.
    void RecycleStream(WorkerCommandStream* stream, u64 retire_tick) noexcept;

    /// Lock-free cross-thread lookup + O(1) recycle via per-page open-addressed hash table so
    /// untouched cold eviction paths (`RecycleSecondary`) remain leak-free without mutexes.
    [[nodiscard]] bool TryRecycleByMainCb(vk::CommandBuffer main_cb, u64 retire_tick) noexcept;

    /// Lock-free cross-thread lookup of `main_cb` -> `WorkerCommandStream*` (or nullptr).
    [[nodiscard]] WorkerCommandStream* FindStreamByMainCb(vk::CommandBuffer main_cb) const noexcept;

    /// Owner thread: inspects full in-flight pages whose `leased_mask == 0` and resets free ones.
    void DrainRetired(const IsTickFreeFn& is_tick_free) noexcept;

    /// Destroys all owned `VkCommandPool` pages (caller must ensure GPU idle, e.g. RecorderShutdown).
    void Shutdown() noexcept;

    [[nodiscard]] std::size_t TotalAllocatedStreams() const noexcept {
        return total_allocated_streams_.load(std::memory_order_acquire);
    }
    [[nodiscard]] std::size_t TotalAllocatedPages() const noexcept {
        return total_allocated_pages_.load(std::memory_order_acquire);
    }
    [[nodiscard]] u64 PoolResetCount() const noexcept {
        return pool_reset_count_.load(std::memory_order_relaxed);
    }

private:
    struct PoolPage {
        struct CbIndexEntry {
            VkCommandBuffer main_cb = nullptr;
            u8 slot_plus_1 = 0;
        };

        vk::UniqueCommandPool owned_pool{};
        vk::CommandPool pool{};
        u32 page_idx = 0;
        u32 capacity = kStreamsPerPage;
        u32 next_slot = 0;
        bool dirty = false;
        std::atomic<u32> leased_mask{0};
        std::atomic<u64> max_retire_tick{0};
        PoolPage* next_page = nullptr;
        std::array<WorkerCommandStream, kStreamsPerPage> streams{};
        std::array<PrimaryStreamInlineContext, kStreamsPerPage> inline_ctxs{};
        std::array<CbIndexEntry, 64> cb_index{};

        void InsertCbIndex(VkCommandBuffer cb, u32 slot) noexcept;
        [[nodiscard]] WorkerCommandStream* LookupByMainCb(VkCommandBuffer cb) noexcept;
    };

    static void ResetStreamStateForAcquire(WorkerCommandStream& s) noexcept;
    [[nodiscard]] PoolPage* AllocatePage() noexcept;
    void ResetCompletedPage(PoolPage& page) noexcept;

    vk::Device device_{};
    u32 queue_family_index_ = 0;
    bool synthetic_handles_ = false;
    std::uint64_t next_synthetic_id_ = 1;

    // Lock-free singly-linked page directory for cross-thread FindStreamByMainCb / TryRecycleByMainCb.
    std::atomic<PoolPage*> head_page_{nullptr};

    // Owner-thread page state (0 mutexes):
    PoolPage* active_page_ = nullptr;
    std::vector<PoolPage*> free_pages_{};
    std::vector<PoolPage*> in_flight_pages_{};
    std::vector<std::unique_ptr<PoolPage>> owned_pages_{};

    std::atomic<std::size_t> total_allocated_streams_{0};
    std::atomic<std::size_t> total_allocated_pages_{0};
    std::atomic<u64> pool_reset_count_{0};
};

/// Telemetry counters for `BB_GAME_VK_DIRECT_REPORT=1`.
struct PrimaryStreamStatsSnapshot {
    u64 submitted_streams = 0;
    u64 merged_boundaries = 0;
    u64 fixups_elided = 0;
    u64 fixups_used = 0;
    u64 compute_dispatches = 0;
};

void NotePrimaryStreamsSubmitted(u32 streams, u32 merged_boundaries, u32 fixups_elided,
                                 u32 fixups_used = 0, u32 compute_dispatches = 0) noexcept;
[[nodiscard]] PrimaryStreamStatsSnapshot TakePrimaryStreamStatsSnapshot(bool reset = false) noexcept;
void PrintPrimaryStreamReportIfAny() noexcept;

} // namespace Vulkan::GameVkDirect
