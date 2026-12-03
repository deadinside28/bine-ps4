// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Wave 5 Task 3: Parallel primary WorkerCommandStream sequence stitched via Vulkan 1.3
// VK_RENDERING_SUSPENDING_BIT / VK_RENDERING_RESUMING_BIT (vkd3d-proton d3d12_command_list_sequence
// + Mesa RADV radv_cmd_buffer.c:11363, 11497 fast-merge invariants) and direct compute in stream
// for the bine-ps4 translation layer.
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <concepts>
#include <ranges>
#include <span>
#include <utility>
#include <vector>

#include "common/types.h"
#include "gcn/regs.h"
#include "render/compute_dispatch_cache.h"
#include "vulkan/vk_common.h"

namespace Vulkan::GameVkDirect {

/// Opt-in switches (default =0 for safe A/B validation across titles in the translation layer).
[[nodiscard]] bool PrimaryWorkerStreamsEnabled() noexcept;
[[nodiscard]] bool PrimaryStreamComputeEnabled() noexcept;

/// Re-reads BB_PRIMARY_WORKER_STREAMS and BB_PRIMARY_STREAM_COMPUTE after environment changes in
/// standalone unit tests (calling bb_env_invalidate_cache() first).
void RefreshPrimaryStreamEnvForTest() noexcept;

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

/// Role-based primary VkCommandBuffer bundle owned per GameThreadCtx (vkd3d-proton model).
struct WorkerCommandStream {
    vk::CommandPool pool{};
    vk::CommandBuffer prologue_cb{};       // hoisted DMA, барьеры, pre-pass compute
    vk::CommandBuffer resume_fixup_cb{};   // пустой BeginRendering(SUSPENDING) + EndRendering (если нужен старт прохода)
    vk::CommandBuffer main_cb{};           // основной primary CB (BeginRendering(RESUMING | SUSPENDING) ... EndRendering)
    vk::CommandBuffer suspend_fixup_cb{};  // пустой BeginRendering(RESUMING) + EndRendering (если нужно закрыть проход)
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
    /// suspended pass via `prev->suspend_fixup_cb` before `cur->prologue_cb`).
    bool prologue_hoistable = false;
    bool prologue_recording = false;
    bool main_rendering_active = false;
};

/// Optional state of an already-suspended pass before the first WorkerCommandStream in a submit.
struct PrimaryInitialPassState {
    bool active = false;
    PrimaryPassSignature sig{};
    vk::CommandBuffer suspend_fixup_cb{};
};

/// Result of stitching a sequence of WorkerCommandStreams for a single vkQueueSubmit2.
struct PrimarySubmitPlan {
    std::vector<vk::CommandBuffer> submit_order{};
    u32 merged_boundaries = 0;
    u32 fixup_cbs_used = 0;
    u32 fixup_cbs_elided = 0;
};

/// Pure deterministic stitching algorithm (100% testable without a GPU).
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

/// Ends active rendering on `stream.main_cb`, seals `prologue_cb` if open, and records
/// `resume_fixup_cb` / `suspend_fixup_cb` as required by `starts_resuming` / `ends_suspending`.
/// Leaves `stream.main_cb` outside a render pass so caller/PublishBuild can emit trailing queries
/// or call `main_cb.end()`.
bool SealPrimaryStreamPassAndFixups(WorkerCommandStream& stream) noexcept;

/// Clean callback hooks so Task 2 (`GlobalTargetViewDirectory()` and `WorkerInlineOpsState`) can
/// be connected in ~10 lines at Wave 5 merge time without cross-branch header dependencies.
struct PrimaryComputeContext {
    const void* pipeline_key = nullptr;
    vk::Pipeline pipeline{};
    vk::PipelineLayout layout{};
    DirectCompute::ComputeDispatchCache* cache = nullptr;
    u64 buffer_binding_gen = 0;
    u64 texture_registry_gen = 0;
    u64 texture_sampler_epoch = 0;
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

    ResolvePassSignatureFn resolve_pass_signature = nullptr;
    LookupColorAttachmentFn lookup_color_attachment = nullptr;
    LookupDepthAttachmentFn lookup_depth_attachment = nullptr;
    EmitPrologueOpsFn emit_prologue_ops = nullptr;
    ResolveComputeContextFn resolve_compute_context = nullptr;
    void* user_data = nullptr;
};

void SetPrimaryStreamHooks(const PrimaryStreamHooks& hooks) noexcept;
[[nodiscard]] PrimaryStreamHooks GetPrimaryStreamHooks() noexcept;

/// Live pass-signature directory populated on the GPU side and queried lock-free on worker threads
/// when external Task 2 hooks are not installed.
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

/// Heap-allocated pool of `WorkerCommandStream` instances owned per `GameThreadCtx` (0 bytes in
/// TLS). Recycles streams via `vkResetCommandPool` on the owner thread once `retire_tick` passes.
class WorkerPrimaryPool {
public:
    using IsTickFreeFn = std::function<bool(u64)>;

    /// Real-device constructor (`device` creates a transient `VkCommandPool` + 4 primary CBs per
    /// stream) or headless constructor (`device = {}` synthesizes unique non-null handles for unit
    /// tests without a GPU).
    WorkerPrimaryPool(vk::Device device, u32 queue_family_index) noexcept;
    ~WorkerPrimaryPool();

    WorkerPrimaryPool(const WorkerPrimaryPool&) = delete;
    WorkerPrimaryPool& operator=(const WorkerPrimaryPool&) = delete;

    /// Owner thread only: drains completed streams whose `retire_tick` is free, resets the chosen
    /// stream's `VkCommandPool` on the owner thread, or allocates a new stream when all are busy.
    [[nodiscard]] WorkerCommandStream* AcquireStream(const IsTickFreeFn& is_tick_free) noexcept;

    /// Thread-safe: returns `stream` to this pool with `retire_tick` (0 = never submitted).
    void RecycleStream(WorkerCommandStream* stream, u64 retire_tick) noexcept;

    /// Thread-safe: looks up a stream owned by this pool via its `main_cb` handle and recycles it.
    /// Allows untouched secondary eviction call sites (`RecycleSecondary`) to recycle primary
    /// streams with zero leaks.
    [[nodiscard]] bool TryRecycleByMainCb(vk::CommandBuffer main_cb, u64 retire_tick) noexcept;

    /// Thread-safe: resolves `main_cb` back to its owning `WorkerCommandStream*` (or nullptr).
    [[nodiscard]] WorkerCommandStream* FindStreamByMainCb(vk::CommandBuffer main_cb) const noexcept;

    /// Owner thread only: drains returned streams and moves free ones to the ready list.
    void DrainRetired(const IsTickFreeFn& is_tick_free) noexcept;

    /// Destroys all owned `VkCommandPool`s (caller must ensure GPU idle, e.g. RecorderShutdown).
    void Shutdown() noexcept;

    [[nodiscard]] std::size_t TotalAllocatedStreams() const noexcept;
    [[nodiscard]] u64 PoolResetCount() const noexcept {
        return pool_reset_count_.load(std::memory_order_relaxed);
    }

private:
    struct Slot {
        vk::UniqueCommandPool owned_pool{};
        WorkerCommandStream stream{};
        u64 pending_retire_tick = 0;
        bool needs_pool_reset = false;
    };

    struct ReturnedEntry {
        Slot* slot = nullptr;
        u64 retire_tick = 0;
    };

    void ResetSlotForAcquire(Slot& slot) noexcept;

    vk::Device device_{};
    u32 queue_family_index_ = 0;
    bool synthetic_handles_ = false;
    std::uint64_t next_synthetic_id_ = 1;

    mutable std::mutex slots_mutex_{};
    std::vector<std::unique_ptr<Slot>> slots_{};

    std::mutex return_mutex_{};
    std::vector<ReturnedEntry> returned_{};

    // Owner-thread lists:
    std::vector<Slot*> free_slots_{};
    std::vector<ReturnedEntry> in_flight_{};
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
