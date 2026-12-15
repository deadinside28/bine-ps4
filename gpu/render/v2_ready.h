// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2: GPU-side "ready" draw state manager (BB_V2_READY). Owns the Set 2
// descriptor set/layout, shared 168-byte push pipeline layout, open-addressed 8-way T#/S# GPU
// hash tables, host miss/miss-epoch handling, and pass-boundary coherence.
#pragma once

#include <array>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "common/types.h"
#include "textures/types.h"
#include "shader/v2/spirv/spirv.h"
#include "vulkan/vk_common.h"

namespace VideoCore {
struct Buffer;
class BufferCache;
}
namespace Vulkan::ShaderV2 {
struct DescriptorBinding;
}
namespace Shader::AbiV2 {
struct ReadyPushData;
struct ReadyCompactPassPush;
}

namespace Vulkan {

class Instance;
class Rasterizer;
class Runtime;
class Scheduler;
class Pipeline;
class GraphicsPipeline;

namespace V2Ready {

enum class RegStatus : u8 {
    Missing = 0,
    Pending,
    PublishedEligible,
    ContextUnavailable,
};

struct ReadyRegisterResult {
    RegStatus status = RegStatus::Missing;
    u16 table_slot = 0xFFFFu;
    u64 required_seq = 0;
    /// The render-target image the T# was tagged with in the registration table, as index + 1
    /// (0: the key has no tagged image). The by-value registry keys the memo's write generation
    /// on it, so a write to another target does not stale this answer.
    u32 image_tag = 0;
    /// The tagged image's write generation at this call; the memo is valid while it is unchanged.
    u64 image_gen = 0;
};

struct ReadyVerifyMiss {
    u64 count = 0;
    u32 kind = 0;
    u32 word0 = 0;
    u32 word1 = 0;
    u32 spec_key = 0;
    u32 word2 = 0;
    u32 word3 = 0;
    u32 push_epoch = 0;
};

struct PendingImageSlot {
    std::array<u32, 8> tsharp{};
    u32 spec_key = 0;
    u64 reg_seq = 0;
};

struct PendingSamplerSlot {
    std::array<u32, 4> ssharp{};
    u32 spec_key = 0;
    u64 reg_seq = 0;
};

void Initialize(const Instance& instance, Scheduler& scheduler, Runtime& runtime,
                VideoCore::BufferCache& buffer_cache);
void Shutdown() noexcept;

[[nodiscard]] bool Available() noexcept;
[[nodiscard]] bool PipelineAllowed(const Pipeline& pipeline,
                                   std::string_view* out_reason = nullptr);
[[nodiscard]] vk::DescriptorSetLayout Layout() noexcept;
[[nodiscard]] vk::DescriptorSetLayout EmptySet0Layout() noexcept;
[[nodiscard]] vk::PipelineLayout PipelineLayout() noexcept;
[[nodiscard]] vk::PipelineLayout NonCompactPipelineLayout() noexcept;
[[nodiscard]] vk::DescriptorSet Set() noexcept;
[[nodiscard]] vk::DeviceAddress ZeroBda() noexcept;
[[nodiscard]] u32 CurrentEpoch() noexcept;
[[nodiscard]] u32 PublishedEpoch() noexcept;
[[nodiscard]] u32 PublishedTableMasks() noexcept;
[[nodiscard]] u64 WarmupEpoch() noexcept;
[[nodiscard]] u64 PublishedSeq() noexcept;
[[nodiscard]] bool IsPublishedSeqCovered(u64 required_seq) noexcept;
[[nodiscard]] u64 InvalidationEpoch() noexcept;
// I1: a written render target stales the by-value registry's memos of the T#s tagged with that
// image, and only those (NoteWrittenTarget bumps the image's write generation, which
// PreRegisterImageSlot returns with the answer).

/// The admission/registration sequence: changes whenever a new T#/S# is queued or a dirty bucket
/// gets its first sequence. A memo recorded at another sequence is not reused.
[[nodiscard]] u64 RegistrationSeq() noexcept;
[[nodiscard]] bool ContextUnavailable() noexcept;
[[nodiscard]] bool HasPendingAdmissions() noexcept;
[[nodiscard]] bool HasPendingWork() noexcept;
/// A render target was written since the last publish: a Ready-image draw needs the image table
/// entry of a target it samples republished before its own commands. Kept out of
/// HasPendingWork() so that the gate does not end an open pass for a republish the draw's
/// BeginDraw can do instead; the BB_V2_READY_B_SKIP_IDLE call site adds it for Ready-image draws.
[[nodiscard]] bool HasWrittenTargets() noexcept;
[[nodiscard]] bool NeedsEpochSync() noexcept;
[[nodiscard]] bool RecordAllowed(u64 ready_inv_epoch, u64 ready_req_seq,
                                 std::string_view* out_reason = nullptr) noexcept;
[[nodiscard]] bool RecordAllowed(const GraphicsPipeline& pipeline, u64 ready_inv_epoch,
                                 u64 ready_req_seq,
                                 std::string_view* out_reason = nullptr) noexcept;

[[nodiscard]] ReadyRegisterResult PreRegisterImageSlot(const std::array<u32, 8>& tsharp,
                                                       u32 spec_key);
[[nodiscard]] ReadyRegisterResult PreRegisterSamplerSlot(const std::array<u32, 4>& ssharp,
                                                         u32 spec_key);
void TakePendingAdmissions(std::vector<PendingImageSlot>& out_images,
                           std::vector<PendingSamplerSlot>& out_samplers);
void StagePublishedSeq(u64 max_reg_seq) noexcept;
void CommitPublishedSeq(u64 max_reg_seq) noexcept;

/// BB_V2_READY_TSHARP_INDEX: the env switch, and whether this device/run can use the pushed
/// index block (the flag is on and the push limit covers the 232-byte layout). Both the module
/// key (StageState bit 14) and the pipeline layout's push range depend on the answer.
[[nodiscard]] bool IndexRequested() noexcept;
[[nodiscard]] bool IndexUsable() noexcept;

/// BB_V2_READY_FLAT_ROOTS: the env switch, and whether this device/run pushes the flat row's BDA
/// (the flag is on, the index block is usable and the push limit covers 240 bytes). Both the
/// module key (StageState bit 18) and the pipeline layout's push range depend on the answer.
[[nodiscard]] bool FlatRootsRequested() noexcept;
[[nodiscard]] bool FlatRootsUsable() noexcept;
void SetFlatRootsUsableForTest(int override_usable) noexcept;

/// Carries both BB_V2_GPU_FLAT_PREP usability and BB_PASS_PARAMS_BDA ABI state so
/// StageState (`u64(GpuFlatPrepUsable()) << 23` in v2_ready_gate.cpp) mixes bit 39 into the
/// module/pipeline key whenever the 12-byte inline push ABI is active.
struct GpuFlatPrepUsableFlag {
    bool usable = false;
    bool pass_params_bda = false;
    bool multi_draw = false;
    bool multi_draw_override = false;

    [[nodiscard]] bool MultiDrawActive() const noexcept {
        if (!usable) {
            return false;
        }
        return multi_draw_override ? multi_draw : GcnV2::Spirv::MultiDrawDefaultActive();
    }

    constexpr operator bool() const noexcept { return usable; }
    explicit constexpr operator int() const noexcept { return usable ? 1 : 0; }
    explicit operator u64() const noexcept {
        if (!usable) {
            return 0ull;
        }
        return 1ull | (pass_params_bda ? (1ull << 16) : 0ull) |
               (MultiDrawActive() ? (1ull << 24) : 0ull);
    }
};

/// BB_V2_GPU_FLAT_PREP: the env switch, and whether this run has the compute prep module (flat
/// roots and the index block are prerequisites; the compact block is 52 bytes, or 12 bytes with
/// BB_PASS_PARAMS_BDA=1). Both the module key (StageState bits 23 & 39) and the row transport
/// depend on the answer.
[[nodiscard]] bool GpuFlatPrepRequested() noexcept;
[[nodiscard]] GpuFlatPrepUsableFlag GpuFlatPrepUsable() noexcept;

/// BB_PASS_PARAMS_BDA (default 1): 12-byte inline push constants + 64-byte PassParamsRing BDA slot.
[[nodiscard]] bool PassParamsBdaRequested() noexcept;
[[nodiscard]] bool PassParamsBdaUsable() noexcept;
[[nodiscard]] bool AllocatePassParamsSlot(const Shader::AbiV2::ReadyCompactPassPush& pass,
                                          u32& out_slot, u64& out_bda) noexcept;
void UpdatePassParamsSlot(u32 slot, const Shader::AbiV2::ReadyCompactPassPush& pass) noexcept;

/// BB_V2_GPU_FLAT_PREP: binds the compute prep's verify control buffer to Set 2 binding 4.
void SetGpuPrepControl(const VideoCore::Buffer* buffer) noexcept;

void RegisterImage(const std::array<u32, 8>& tsharp, u32 spec_key, u32 bindless_index,
                   VideoCore::ImageId image_id = {}, bool written_target = false,
                   bool allow_zero = false, u64 image_uid = 0, bool suppress_rebind_gen = false,
                   u64 view_handle = 0);
void RegisterSampler(const std::array<u32, 4>& ssharp, u32 spec_key, u32 bindless_index,
                     bool allow_zero = false);

/// Uploads dirty GPU table buckets and updates control metadata. Must be called outside an
/// active Vulkan render pass; `inside_pass = true` defers the copy to the next pass boundary.
/// Returns true when the call recorded an upload or published a sequence.
bool FlushDirtyTables(bool inside_pass = false);

/// Marks that at least one Ready pipeline draw was recorded in the current pass.
void MarkBoundThisPass() noexcept;

/// Records whether the active Vulkan physical device is integrated (UMA) so shader compilation
/// and discrete-GPU barrier policies see the device class even before V2Ready::Initialize.
void NoteDeviceIntegrated(bool is_integrated) noexcept;
[[nodiscard]] bool DefaultFlatOnlyAllowed() noexcept;
void SetDefaultFlatOnlyAllowedForTest(int override_allowed) noexcept;
/// BB_V2_READY_DGPU_FLAT_ONLY: true once a discrete GPU observes a real split/mixed guest range
/// (crossing a 64 KiB VRAM mirror boundary) in ResolveExact, triggering automatic fallback to
/// flat_only=0 (page-table arm) for safety across all games.
[[nodiscard]] bool DgpuSplitFlatSeen() noexcept;
[[nodiscard]] u64 DgpuSplitFlatCount() noexcept;
void NoteDgpuSplitFlat() noexcept;
void ResetDgpuSplitFlatForTest() noexcept;

/// Tracks CPU writes to Ready BDA/SSBO rings and builds the host->graphics barrier that also
/// invalidates RDNA 3's non-coherent scalar cache (K$ / eUniformRead).
void NoteHostWrite() noexcept;
[[nodiscard]] bool ShouldEmitPassHostBarrier(bool discrete_gpu) noexcept;
[[nodiscard]] vk::MemoryBarrier2 MakeReadyHostWriteBarrier() noexcept;

/// Tracks CE DumpConstRam writes to guest virtual ranges (for Ready draw fallback).
[[nodiscard]] bool NoteCeDump(VAddr dst_va, u64 size) noexcept;
[[nodiscard]] bool TouchesCeRange(VAddr dst_va, u64 size) noexcept;
void ResetCeForUnitTest() noexcept;
[[nodiscard]] bool StageTouchesCe(u16 root_ptr_mask, std::span<const u32> ud,
                                   std::span<const u32> root_read_bytes = {}) noexcept;
[[nodiscard]] bool NonReadyAdmitWanted() noexcept;
[[nodiscard]] bool CeRingWanted() noexcept;

/// Bumps epoch when guest memory backing the Ready page table is unmapped.
void NotePageTableUnmapped() noexcept;
/// Checks whether `[addr, addr + size)` is inside `[PageTableBase, +PageTableSpan)` and backed
/// by GPU-visible guest sources across its 64 KiB page-table blocks.
[[nodiscard]] bool IsReadyRangeBacked(VAddr addr, u64 size) noexcept;
/// True when at least one page-table block of `[addr, addr + size)` (the granularity is
/// GpuMemory::BlockShift()) is backed: a Ready module (resolved or not) can read those bytes.
/// False: no Ready read can land there. The complement of `IsReadyRangeBacked`, which requires
/// every block of its range.
[[nodiscard]] bool AnyReadyRangeBacked(VAddr addr, u64 size) noexcept;
[[nodiscard]] bool StageRootsBacked(u16 root_ptr_mask, std::span<const u32> ud,
                                    std::span<const u32> root_read_bytes = {}) noexcept;
[[nodiscard]] bool StageInlineBuffersBacked(
    std::span<const ShaderV2::DescriptorBinding> descriptors, std::span<const u32> ud) noexcept;

void NoteImageDeleted(VideoCore::ImageId image_id, bool idle_gc = false);
/// Stamps `image_tag` (`image_id.index + 1`) as sampled by a Ready/D1 draw in the current second
/// so TextureCache LRU GC never evicts live D1-sampled textures.
void NoteImageTagUsed(u32 image_tag) noexcept;
/// True when `image_id` was sampled via V2Ready/D1 within the last `max_age_sec` seconds.
[[nodiscard]] bool IsImageUsedWithinSeconds(VideoCore::ImageId image_id, u64 now_sec,
                                            u64 max_age_sec) noexcept;
void MarkProgramUnready(u64 program_hash);
[[nodiscard]] bool IsProgramUnready(u64 program_hash);

/// Records a render-target or depth-target image written by the current draw/pass.
void NoteWrittenTarget(VideoCore::ImageId image_id, u64 image_uid = 0) noexcept;
/// True when `image_tag` (`image_id.index + 1`) has been bound as a written render/depth target.
[[nodiscard]] bool IsImageTagEverWrittenTarget(u32 image_tag) noexcept;
/// Records that `image_tag` (`image_id.index + 1`) has an active SceneTargets reduced proxy.
void NoteImageTagSceneProxy(u32 image_tag) noexcept;
/// Clears all tracked SceneTargets proxy tags (called when SceneTargets destroys proxies on resize).
void ClearImageTagSceneProxies() noexcept;
/// True when `image_tag` (`image_id.index + 1`) has been marked as a SceneTargets proxy image.
[[nodiscard]] bool IsImageTagSceneProxy(u32 image_tag) noexcept;

/// Records CPU/GPU modifications to an image in TextureCache.
void NoteImageModified(VideoCore::ImageId image_id) noexcept;

/// BB_V2_READY_DEFER_ACTIVE_TARGETS (default 1): keeps written render-target ids queued while
/// their BindingState().is_target bit is still set so PublishReadyResources skips no-op
/// re-publications until the target is no longer active.
[[nodiscard]] bool DeferActiveTargetsEnabled() noexcept;
[[nodiscard]] bool IsMirrorSettledOrGpuModified(VAddr va, u64 size, u64 ready_tick) noexcept;
[[nodiscard]] bool ResolveDccBarrierFixEnabled(const char* dcc_fix_env, bool dcc_rt_on) noexcept;
[[nodiscard]] bool DccBarrierFixEnabled() noexcept;
[[nodiscard]] bool ResolveBarrierFixEnabled(const char* barrier_fix_env,
                                            bool dcc_barrier_fix_on) noexcept;
[[nodiscard]] bool BarrierFixEnabled() noexcept;
[[nodiscard]] bool PartialTexFixEnabled() noexcept;
[[nodiscard]] u64 ImageRebindGeneration() noexcept;
void BumpImageRebindGeneration() noexcept;

/// Collects previously registered image slots whose backing image was marked written or modified.
/// When `is_active_target` is supplied and DeferActiveTargetsEnabled() is true, written targets
/// that are still active (`is_active_target(ctx, image_index, image_uid)`) remain queued for a later pass.
void CollectModifiedRegisteredImages(
    std::vector<PendingImageSlot>& out_slots,
    bool (*is_active_target)(void* ctx, u32 image_index, u64 image_uid) noexcept = nullptr,
    void* ctx = nullptr);
[[nodiscard]] bool IsImageRegistered(VideoCore::ImageId image_id) noexcept;

/// Coarse pass-boundary coherence before Scheduler::BeginRendering. Returns true if a coarse
/// memory barrier was emitted or tables were updated.
bool PreparePass(Rasterizer& rasterizer, bool republish_active_targets = false);
void OnFrameBoundary(Rasterizer& rasterizer);

/// BB_V2_READY_B_COUNTERS: where PreparePass was called and what it found.
enum class PrepareSite : u32 { BeginDraw = 0, Gate, Frame, Count };
/// Bits of PendingWorkMask(): the work pending when the site called PreparePass, including
/// sources that site did not act on (e.g. written targets at the gate). For the SKIP_IDLE
/// BeginDraw site the pending condition also contains HasWrittenTargets() for Ready-image draws.
enum PendingWorkBits : u32 {
    PendingDirtyFlush = 1u << 0,
    PendingAdmissions = 1u << 1,
    PendingModifiedImages = 1u << 2,
    PendingRuntimeWrites = 1u << 3,
    PendingPageTable = 1u << 4,
    PendingWrittenTargets = 1u << 5, ///< a written render target must be republished
};
/// Reasons recorded with a call: the three conditions of the call sites, as bits.
enum PrepareCallReason : u32 {
    CallNotRendering = 1u << 0,
    CallWillBegin = 1u << 1,
    CallPending = 1u << 2,
    CallEpoch = 1u << 3,
};
[[nodiscard]] u32 PendingWorkMask() noexcept;
void NotePrepareCall(PrepareSite site, u32 reasons, u32 pending_masks, bool ended_pass) noexcept;
/// BB_V2_READY_B_COUNTERS is on (call sites avoid the counter work otherwise).
[[nodiscard]] bool PrepareCountersEnabled() noexcept;
/// Prints the counters of the window since the last call (BB_SECTIONS; per frame stats window).
void PrintPrepareCounters();
/// BB_V2_READY_B_PASS_TRACE: the EndRendering calls between two Ready draws, by caller.
void NotePassEnd(void* caller) noexcept;
void PrintPassTrace();
/// BB_V2_READY_B_STEP_GATE: whether PublishReadyResources has admissions or a modified/written
/// image to republish, and whether FlushDirtyTables has dirty buckets or an epoch change.
[[nodiscard]] bool HasPublishWork() noexcept;
[[nodiscard]] bool HasTableFlushWork() noexcept;

void SetSceneMipBias(float bias) noexcept;
void SetSceneMipBiasActive(bool active) noexcept;
[[nodiscard]] bool SceneMipBiasActive() noexcept;

/// BB_V2_READY_TRACE_IMG / BB_V2_READY_TRACE_SMP: diagnostic only (default off). Lists of T#/S#
/// word0 values (hex, comma separated) whose registration and record paths are printed. The
/// first verify miss of a key also dumps the live table entries with that word0.
void TraceImageKey(const char* where, u64 pgm_hash, u32 sw_stage, u32 plan_slot,
                   const std::array<u32, 8>& tsharp, u32 spec_key, int status = -1) noexcept;
void TraceSamplerKey(const char* where, u64 pgm_hash, u32 sw_stage, u32 plan_slot,
                     const std::array<u32, 4>& ssharp, u32 spec_key, int status = -1) noexcept;
[[nodiscard]] bool TraceImageWanted() noexcept;
[[nodiscard]] bool TraceSamplerWanted() noexcept;

[[nodiscard]] ReadyVerifyMiss HarvestVerifyMisses();
[[nodiscard]] bool TestGrowTableForUnitTest(bool images, u32 insert_count, u32& out_sets,
                                            bool& out_unavailable);
using BackingCheckFn = bool (*)(VAddr addr, u64 size);
void SetBackingCheckForUnitTest(BackingCheckFn fn) noexcept;
void BumpInvalidationEpochForUnitTest() noexcept;
void InitializeForUnitTest() noexcept;

/// Telemetry counters for BB_V2_READY_LOG / shutdown reports.
void NoteReadySelection(bool ready, std::string_view reason = {}) noexcept;
void NoteReadyDraw(bool ready) noexcept;
void NoteRecordFallback() noexcept;
void NoteMissHandled() noexcept;
void PrintSummary(bool final = false);
void RecordPushes(Scheduler& scheduler, const Shader::AbiV2::ReadyPushData& push);
/// BB_V2_GPU_FLAT_PREP: the 48-byte pass block once (or when it changes) and the 4-byte row id
/// per draw; descriptor set binds keep the same command-buffer memo as RecordPushes.
void RecordCompactPushes(Scheduler& scheduler,
                         const Shader::AbiV2::ReadyCompactPassPush& pass, u32 draw_id);

} // namespace V2Ready

} // namespace Vulkan
